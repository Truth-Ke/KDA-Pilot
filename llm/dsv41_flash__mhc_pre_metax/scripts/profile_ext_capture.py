#!/usr/bin/env python3
"""Capture torch-profiler traces of the bitwise INT8 epilogue kernel.

Deliverable (A): the task-workspace epilogue is below the 70% roofline util
floor, so profile it with kernel launch metadata (registers/thread, dynamic
shared memory, blocks/SM, warps/SM, est. achieved occupancy) at a decode size
(M=60) and a prefill size (M=4096).  Traces are written as Chrome JSON so the
llm-torch-profiler-analysis analyzer can consume them and so the raw launch
args can be cited in docs/hardware_utilization.md.

Writes <out>/epilogue_M{M}.json + <out>/summary.json on the GPU host.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys

import torch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clock_mhz(device_index: int = 0):
    for exe in ("mx-smi", "/usr/bin/mx-smi"):
        try:
            out = __import__("subprocess").run(
                [exe, "--show-clock"], capture_output=True, text=True, timeout=15
            ).stdout
        except Exception:
            continue
        for line in out.splitlines():
            if f"GPU {device_index}" in line or f"GPU{device_index}" in line:
                for tok in line.replace("|", " ").split():
                    try:
                        v = int(tok)
                    except ValueError:
                        continue
                    if 300 <= v <= 3000:
                        return v
        import re
        m = re.search(r"(\d{3,4})\s*MHz", out)
        if m:
            return int(m.group(1))
        break
    return None


def build_inputs(M, device):
    H, HC, K = 5120, 4, 20480
    g = torch.Generator(device=device).manual_seed(9000 + M)
    residual = torch.randn(M, HC, H, generator=g, device=device).to(
        torch.bfloat16).contiguous()
    fn = (torch.randn(24, K, generator=g, device=device) * 0.02).float().contiguous()
    hc_scale = torch.ones(3, dtype=torch.float32, device=device)
    hc_base = torch.zeros(24, dtype=torch.float32, device=device)
    nw = ((torch.randn(H, generator=g, device=device) * 0.02 + 1.0)
          .to(torch.bfloat16).contiguous())
    pre_in = (torch.rand(M, HC, generator=g, device=device) * 0.8 + 0.1
              ).float().contiguous()
    pre_out = torch.empty_like(pre_in)
    return residual, fn, hc_scale, hc_base, nw, pre_in, pre_out


def event_args(doc, kernel_name):
    """Return the launch metadata args of the first matching kernel event."""
    for e in doc["traceEvents"]:
        if e.get("cat") == "kernel" and kernel_name in str(e.get("name", "")):
            return dict(e.get("args", {}))
    return {}


def summarize(path):
    doc = json.load(open(path))
    per = {}
    meta = {}
    for e in doc["traceEvents"]:
        if e.get("cat") != "kernel":
            continue
        name = e["name"]
        per.setdefault(name, []).append(float(e["dur"]))
        if name not in meta:
            meta[name] = {k: v for k, v in e.get("args", {}).items()
                          if not isinstance(v, (list, dict))}
    kernels = {}
    for k, v in per.items():
        kernels[k] = {
            "count": len(v),
            "median_us": statistics.median(v),
            "min_us": min(v),
            "max_us": max(v),
            "launch_args": meta.get(k, {}),
        }
    return {"kernels": kernels,
            "device_us_per_call": sum(v["median_us"] for v in kernels.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="src/mhc_pre_ext.py")
    ap.add_argument("--shapes", default="4,60,4096")
    ap.add_argument("--mode", default="pack_int8")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", default="runs/prof_ext")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    ext = load_module("mhc_ext_mod", os.path.join(root, args.candidate))
    if not ext.available():
        raise SystemExit(f"missing {ext._LIB_PATH}")

    os.makedirs(args.out, exist_ok=True)
    clock_before = clock_mhz(0)
    summary = {"mode": args.mode, "iters": args.iters,
               "clock_before_mhz": clock_before, "shapes": {}}

    for M in [int(s) for s in args.shapes.split(",") if s.strip()]:
        residual, fn, hc_scale, hc_base, nw, pre_in, pre_out = build_inputs(
            M, device)

        def call():
            return ext.mhc_pre_candidate_ext(
                residual=residual, fn=fn, hc_scale=hc_scale, hc_base=hc_base,
                rms_eps=1e-6, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6,
                hc_post_mult_value=2.0, sinkhorn_repeat=20,
                norm_weight=nw, norm_eps=1e-6,
                pre_mix_in=pre_in, pre_mix_out=pre_out,
                quant_mode=args.mode,
            )

        for _ in range(5):
            call()
        torch.cuda.synchronize()
        path = os.path.join(args.out, f"epilogue_M{M}.json")
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            for _ in range(args.iters):
                call()
        torch.cuda.synchronize()
        prof.export_chrome_trace(path)
        rec = summarize(path)
        rec["epilogue_args"] = event_args(
            json.load(open(path)), "mhc_pre_epilogue")
        rec["trace"] = path
        summary["shapes"][str(M)] = rec
        print(json.dumps({str(M): rec}, indent=1, default=str), flush=True)
        del residual, fn, nw, pre_in, pre_out
        torch.cuda.empty_cache()

    summary["clock_after_mhz"] = clock_mhz(0)
    out_path = os.path.join(args.out, "summary.json")
    json.dump(summary, open(out_path, "w"), indent=2, default=str)
    print("WROTE", out_path)


if __name__ == "__main__":
    raise SystemExit(main())
