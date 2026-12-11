"""Hardware profile for the fused RMSNorm+INT8 quant arms (Gate 1 sub-floor).

Method: capture a 4-call CUDA graph per arm; measure per-call device time with
events over a clean synchronous burst; then enqueue a long asynchronous replay
block and sample mx-smi (HBM throughput, GPU usage) while the queue drains, so
the sampling does not stall the device. Torch profiler kernel table per arm.
Evidence only.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback

import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def smi_sample():
    out = {}
    try:
        txt = subprocess.run(["mx-smi", "--show-hbm-bandwidth"], capture_output=True,
                             text=True, timeout=30).stdout
        lines = txt.splitlines()
        g0 = None
        for i, ln in enumerate(lines):
            if re.match(r"^\s*GPU#0\b", ln):
                g0 = i
                break
        if g0 is not None:
            for ln in lines[g0:g0 + 6]:
                m = re.search(r"throughput\s*:\s*([0-9.]+)\s*(\S+)", ln)
                if m:
                    out["hbm_raw"] = f"{m.group(1)} {m.group(2)}"
                    val, unit = float(m.group(1)), m.group(2).lower()
                    if unit.startswith("g"):
                        out["hbm_gbs"] = val
                    elif unit.startswith("m"):
                        out["hbm_gbs"] = val / 1000.0
                    elif unit.startswith("k"):
                        out["hbm_gbs"] = val / 1e6
        txt = subprocess.run(["mx-smi", "-i", "0", "--show-usage"],
                             capture_output=True, text=True, timeout=30).stdout
        for ln in txt.splitlines():
            m = re.match(r"\s*GPU\s*:\s*([0-9.]+)\s*%", ln)
            if m:
                out["gpu_util_pct"] = float(m.group(1))
            m = re.match(r"\s*VPUE\s*:\s*([0-9.]+)\s*%", ln)
            if m:
                out["vpue_pct"] = float(m.group(1))
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def capture(fn, k):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(k):
            fn()
    torch.cuda.synchronize()
    return g


def main():
    torch.cuda.set_device(0)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outdir = os.path.join(here, "runs/run_dev_gate0/hwprofile2")
    os.makedirs(outdir, exist_ok=True)
    C = load("cases", os.path.join(here, "src/cases.py"))
    cand = load("cand", os.path.join(here, "src/candidate.py"))

    import sgl_kernel
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    eps = C.EPS_MODEL
    N = C.N
    M = 16384
    torch.manual_seed(21)
    x = (torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 1.7)
    w = (1.0 + 0.02 * torch.randn((N,), device="cuda", dtype=torch.bfloat16))

    def sep_arm():
        y = sgl_kernel.rmsnorm(x, w, eps)
        return per_token_quant_int8(y)

    arms = {
        "sep": sep_arm,
        "merged": lambda: cand.run_merged(x, w, eps),
        "empty": lambda: cand.run_empty(x, w, eps),
        "triton": lambda: cand.run_triton(x, w, eps),
    }
    traffic_bpe = {"sep": 7.0, "merged": 8.0, "empty": 5.0, "triton": 5.0}
    doc = {"M": M, "N": N, "traffic_bytes_per_elem": traffic_bpe, "arms": {}}
    from torch.profiler import ProfilerActivity, profile

    for name, fn in arms.items():
        for _ in range(8):
            fn()
        torch.cuda.synchronize()
        k = 4
        g = capture(fn, k)
        # clean per-call timing
        ev = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        ev.record()
        for _ in range(40):
            g.replay()
        ev2.record()
        torch.cuda.synchronize()
        per_call_us = ev.elapsed_time(ev2) / (40 * k) * 1000.0
        # sustained replay in a worker thread while sampling mx-smi
        import threading
        stop = threading.Event()

        def worker():
            while not stop.is_set():
                g.replay()
                time.sleep(0.003)

        th = threading.Thread(target=worker)
        th.start()
        samples = []
        t0 = time.time()
        while time.time() - t0 < 1.8:
            samples.append(smi_sample())
        stop.set()
        th.join()
        torch.cuda.synchronize()
        calls = 0
        total_ms = per_call_us / 1000.0
        achieved = (traffic_bpe[name] * M * N + M * 4) / (per_call_us * 1e-6) / 1e9
        hbm = [s["hbm_gbs"] for s in samples if "hbm_gbs" in s]
        util = [s["gpu_util_pct"] for s in samples if "gpu_util_pct" in s]
        if not hbm:
            print("sample raw debug:", samples[:3], flush=True)
        del g
        torch.cuda.empty_cache()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
        torch.cuda.synchronize()
        tr = os.path.join(outdir, f"trace_{name}.json")
        prof.export_chrome_trace(tr)
        keys = []
        for e in prof.key_averages():
            if e.count and ("rms" in e.key.lower() or "quant" in e.key.lower()
                            or "norm" in e.key.lower() or "fill" in e.key.lower()):
                keys.append({"key": e.key[:140], "cuda_us": e.device_time_total,
                             "count": e.count})
        doc["arms"][name] = {
            "graph_calls_per_replay": k, "clean_per_call_us": per_call_us,
            "achieved_gbs": achieved,
            "smi_samples": len(samples),
            "hbm_gbs_median": statistics.median(hbm) if hbm else None,
            "hbm_gbs_max": max(hbm) if hbm else None,
            "gpu_util_pct_median": statistics.median(util) if util else None,
            "gpu_util_pct_max": max(util) if util else None,
            "sample_first": samples[0] if samples else None,
            "kernel_table": keys, "profiler_trace": tr,
        }
        print(name, "clean_us", round(per_call_us, 2),
              "achieved_gbs", round(achieved, 1),
              "hbm", doc["arms"][name]["hbm_gbs_median"],
              "util", doc["arms"][name]["gpu_util_pct_median"],
              "samples", len(samples), flush=True)
        for kk in keys:
            print("   ", kk["key"][:100], "us", round(kk["cuda_us"], 2), flush=True)

    # Triton static metadata (same module object, no import path issue).
    try:
        q, y, s = cand._alloc(x)
        kern = cand._fused_single_kernel[(M,)](
            x, y, q, s, w, eps, N=N, RC=2, RB=2048, B2=1024,
            num_warps=4, num_stages=1)
        md = getattr(kern, "metadata", None)
        threads = getattr(md, "num_warps", -1) * 64
        doc["triton_meta"] = {"n_regs": kern.n_regs, "n_spills": kern.n_spills,
                              "shared": getattr(md, "shared", None),
                              "warps": getattr(md, "num_warps", None),
                              "threads": threads}
        print("triton_meta", doc["triton_meta"], flush=True)
    except Exception as e:  # noqa: BLE001
        doc["triton_meta"] = {"error": repr(e)}
        print("triton_meta error", repr(e), flush=True)

    with open(os.path.join(outdir, "hwprofile2.json"), "w") as f:
        json.dump(doc, f, indent=2)
    print("HWPROFILE OK")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
