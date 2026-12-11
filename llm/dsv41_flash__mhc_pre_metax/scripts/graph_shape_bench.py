#!/usr/bin/env python3
"""Per-shape kernel timing: deployed mcoplib mhc_pre vs plain-mode Triton.

Arms (all in one process, same device, same inputs):

* ``deployed_delayed`` — production contract (pre_mix_in/out, post_mult=2.0)
* ``deployed_plain``   — same callable, plain contract (no pre_mix)
* ``candidate``        — ``src/candidate.py`` plain contract
* ``floor_copy``       — one minimal Triton kernel moving the compulsory
                         traffic (read 4 residual streams, write y) at the
                         candidate's grid; a measured traffic/launch floor
* ``empty``            — empty Triton kernel (one and two launches)

For every shape: eager window timing, CUDA-Graph capture + replay timing
(the serving path), and a bitwise graph-vs-eager output check.  Writes one
JSON document with all raw windows; the unit of ``torch.cuda.Event.elapsed_time``
is calibrated on this host and recorded, never assumed.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import time

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Minimal traffic/launch floor kernels
# ---------------------------------------------------------------------------
@triton.jit
def _copy_floor_kernel(res_ptr, out_ptr, H: tl.constexpr, BLK: tl.constexpr):
    m = tl.program_id(0)
    base = m * (4 * H)
    i = tl.arange(0, BLK)
    acc = tl.zeros((BLK,), dtype=tl.float32)
    for off in tl.static_range(0, H, BLK):
        idx = off + i
        acc += tl.load(res_ptr + base + idx).to(tl.float32)
        acc += tl.load(res_ptr + base + H + idx).to(tl.float32)
        acc += tl.load(res_ptr + base + 2 * H + idx).to(tl.float32)
        acc += tl.load(res_ptr + base + 3 * H + idx).to(tl.float32)
    tl.store(out_ptr + m * H + i, (acc * 0.25).to(tl.bfloat16))


@triton.jit
def _empty_kernel(ptr):
    tl.store(ptr + tl.program_id(0), 0.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clock_mhz(device_index: int = 0):
    for exe in ("mx-smi", "/usr/bin/mx-smi"):
        try:
            out = subprocess.run(
                [exe, "--show-clock"], capture_output=True, text=True, timeout=15
            ).stdout
        except Exception:
            continue
        m = re.search(
            rf"GPU#{device_index}\b.*?XCORE\s*:\s*(\d+)\s*MHz", out, re.S
        )
        if m:
            return float(m.group(1))
    return None


def calibrate_event_unit(device: torch.device) -> float:
    """ms per elapsed_time unit, measured against the wall clock.

    Uses a long, synchronised matmul burst so the GPU is the bound, then
    compares the wall time in ms with the event sum.
    """
    a = torch.randn(2048, 2048, dtype=torch.bfloat16, device=device)
    b = torch.randn(2048, 2048, dtype=torch.bfloat16, device=device)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    reps = 20
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    s.record()
    for _ in range(reps):
        a @ b
    e.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1e3
    units = s.elapsed_time(e)
    scale = wall_ms / units if units else 1.0
    print(
        f"event unit calibration: wall={wall_ms:.3f} ms, "
        f"events={units:.3f} units -> {scale:.4f} ms/unit"
    )
    return scale


def timed_window(fn, reps: int):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    fn()  # warm the exact call shape/path
    torch.cuda.synchronize()
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


def median(xs):
    return statistics.median(xs)


def tensor_stats(ref, got):
    if ref is None or got is None:
        return None
    if ref.shape != got.shape:
        return {"shape_mismatch": [list(ref.shape), list(got.shape)]}
    a = ref.float()
    b = got.float()
    diff = (a - b).abs()
    denom = a.abs().clamp_min(1e-30)
    return {
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "max_rel": float((diff / denom).max().item()),
        "bit_equal": bool(torch.equal(ref, got)),
        "allclose_1e-5": bool(torch.allclose(a, b, atol=1e-5, rtol=1e-5)),
        "allclose_1e-2": bool(torch.allclose(a, b, atol=1e-2, rtol=1e-2)),
    }


def capture_graph(fn):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def time_arm(fn, reps_probe=10, windows=7, target_ms=2.0):
    """Eager + graph timing for one callable. Returns dict."""
    # eager
    fn()
    torch.cuda.synchronize()
    probe = timed_window(fn, 5) / 5.0
    burst = max(1, int(round(target_ms / max(probe, 1e-9))))
    burst = min(max(burst, 5), 4000)
    eager_windows = [timed_window(fn, burst) / burst for _ in range(windows)]

    # eager reference outputs (cloned outside capture); kernels that return
    # nothing (launch-floor probes) yield no reference tensor.
    def _clone(out):
        if isinstance(out, torch.Tensor):
            return out.detach().clone()
        if isinstance(out, tuple):
            ts = tuple(t.detach().clone() for t in out if torch.is_tensor(t))
            return ts if ts else None
        return None

    out_eager = _clone(fn())

    # graph capture + replay
    g, out_graph = capture_graph(fn)
    g.replay()
    torch.cuda.synchronize()
    replay_probe = timed_window(g.replay, 5) / 5.0
    rburst = max(1, int(round(target_ms / max(replay_probe, 1e-9))))
    rburst = min(max(rburst, 5), 4000)
    graph_windows = [timed_window(g.replay, rburst) / rburst for _ in range(windows)]
    g.replay()
    torch.cuda.synchronize()
    # Compare while the graph (and its private pool) is alive; the eager clones
    # are ordinary allocations and stay valid after the graph is destroyed.
    graph_equals_eager = None
    max_abs = None
    if out_eager is not None:
        outs_g = out_graph if isinstance(out_graph, tuple) else (out_graph,)
        outs_e = out_eager if isinstance(out_eager, tuple) else (out_eager,)
        pairs = [
            (a, b)
            for a, b in zip(outs_g, outs_e)
            if torch.is_tensor(a) and torch.is_tensor(b)
        ]
        if pairs:
            graph_equals_eager = all(bool(torch.equal(a, b)) for a, b in pairs)
            max_abs = max(
                float((a.float() - b.float()).abs().max().item()) for a, b in pairs
            )
    del g, out_graph
    gc.collect()
    return {
        "eager_us": median(eager_windows) * 1000.0,
        "eager_windows_us": [x * 1000.0 for x in eager_windows],
        "graph_us": median(graph_windows) * 1000.0,
        "graph_windows_us": [x * 1000.0 for x in graph_windows],
        "graph_equals_eager": graph_equals_eager,
        "graph_vs_eager_max_abs": max_abs,
        "burst": burst,
        "replay_burst": rburst,
        "outputs": out_eager,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="src/candidate.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--shapes",
        default="1,2,3,4,5,6,7,8,10,12,14,15,16,20,24,28,32,40,48,56,60,"
        "64,96,128,176,256,384,512,768,1024,2048,4096,8192,16384",
    )
    ap.add_argument("--arms", default="deployed_delayed,deployed_plain,candidate")
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args()

    torch.cuda.set_device(torch.device(args.device))
    device = torch.device(args.device)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.dirname(os.path.abspath(args.candidate)))

    cand_mod = load_module("candidate_mod", args.candidate)
    from eval import deployed as D

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    shapes = [int(s) for s in args.shapes.split(",") if s.strip()]
    dev_index = 0
    p = torch.cuda.get_device_properties(0)

    unit = calibrate_event_unit(device)
    print(f"event unit calibration: {unit:.6f} ms per elapsed unit")

    H = 5120
    HC = 4
    K = HC * H
    rms_eps = 1e-6
    pre_eps = 1e-6
    sink_eps = 1e-6
    post_mult = 2.0
    repeat = 20
    norm_eps = 1e-6

    results = {}
    clock_before = clock_mhz(dev_index)

    for M in shapes:
        print(f"== M={M} ==", flush=True)
        g = torch.Generator(device=device).manual_seed(1000 + M)
        residual = torch.randn(M, HC, H, generator=g, device=device).to(
            torch.bfloat16
        ).contiguous()
        fn = (torch.randn(24, K, generator=g, device=device) * 0.02).to(
            torch.float32
        ).contiguous()
        hc_scale = torch.ones(3, dtype=torch.float32, device=device)
        hc_base = torch.zeros(24, dtype=torch.float32, device=device)
        nw = (
            (torch.randn(H, generator=g, device=device) * 0.02 + 1.0)
            .to(torch.bfloat16)
            .contiguous()
        )
        pre_in = (
            torch.rand(M, HC, generator=g, device=device) * 0.8 + 0.1
        ).float().contiguous()
        pre_out = torch.empty_like(pre_in)

        calls = {}

        if "deployed_delayed" in arms and D.available():
            calls["deployed_delayed"] = lambda: D.mhc_pre_delayed(
                residual, fn, hc_scale, hc_base, rms_eps, pre_eps, sink_eps,
                post_mult, repeat, norm_weight=nw, norm_eps=norm_eps,
                pre_mix_in=pre_in, pre_mix_out=pre_out,
            )
        if "deployed_plain" in arms and D.available():
            calls["deployed_plain"] = lambda: D.mhc_pre_plain(
                residual, fn, hc_scale, hc_base, rms_eps, pre_eps, sink_eps,
                post_mult, repeat, norm_weight=nw, norm_eps=norm_eps,
            )
        if "candidate" in arms:
            calls["candidate"] = lambda: cand_mod.run(
                residual, fn, hc_scale, hc_base, rms_eps, pre_eps, sink_eps,
                post_mult, repeat, norm_weight=nw, norm_eps=norm_eps,
            )

        out_flat = torch.empty(M, H, dtype=torch.bfloat16, device=device)
        floor_copy = lambda: _copy_floor_kernel[(M,)](
            residual, out_flat, H=H, BLK=512, num_warps=4
        )
        empty_p = torch.empty(1, device=device)
        empty1 = lambda: _empty_kernel[(1,)](empty_p, num_warps=1)
        empty2 = lambda: (
            _empty_kernel[(1,)](empty_p, num_warps=1),
            _empty_kernel[(1,)](empty_p, num_warps=1),
        )
        calls["floor_copy"] = floor_copy
        calls["empty1"] = empty1
        calls["empty2"] = empty2

        rec = {"M": M}
        for name, fn_call in calls.items():
            try:
                r = time_arm(fn_call)
                outs = r.pop("outputs")
                rec[name] = r
                if name in ("candidate", "deployed_plain"):
                    rec.setdefault("_outputs", {})[name] = outs
                if name == "deployed_delayed":
                    rec.setdefault("_outputs", {})[name] = outs
            except Exception as exc:  # record, never hide
                rec[name] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  {name}: ERROR {exc}", flush=True)
        # eager numeric comparisons (same inputs, one call each)
        outs = rec.pop("_outputs", {})
        if "candidate" in outs and "deployed_plain" in outs:
            c = outs["candidate"][-1]
            d = outs["deployed_plain"][-1]
            rec["numeric_candidate_vs_deployed_plain_y"] = tensor_stats(d, c)
        if "deployed_delayed" in outs and "deployed_plain" in outs:
            dly = outs["deployed_delayed"][-1]
            dpl = outs["deployed_plain"][-1]
            rec["numeric_deployed_delayed_vs_plain_y"] = tensor_stats(dpl, dly)
        results[str(M)] = rec

        for k in ("candidate", "deployed_plain", "deployed_delayed"):
            if k in rec and "graph_us" in rec[k]:
                print(
                    f"  {k:>16} eager={rec[k]['eager_us']:9.2f}us "
                    f"graph={rec[k]['graph_us']:9.2f}us "
                    f"bitwise_graph_eq_eager={rec[k]['graph_equals_eager']}",
                    flush=True,
                )
        if "floor_copy" in rec and "graph_us" in rec["floor_copy"]:
            print(
                f"  {'floor_copy':>16} graph={rec['floor_copy']['graph_us']:9.2f}us",
                flush=True,
            )
        del residual, fn, pre_in, pre_out, out_flat
        gc.collect()
        torch.cuda.empty_cache()

    clock_after = clock_mhz(dev_index)
    doc = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": {
            "visibility": f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
            "pci_bus_id": str(getattr(p, "pci_bus_id", "")),
            "name": p.name,
            "multi_processor_count": p.multi_processor_count,
        },
        "env": {
            k: os.environ.get(k)
            for k in (
                "MX_ENABLE_FUSE_MHC_PRE",
                "SGLANG_OPT_DEEPGEMM_HC_PRENORM",
                "SGLANG_OPT_MHC_PRE_CANDIDATE",
                "MACA_PATH",
            )
        },
        "event_unit_ms_per_unit": unit,
        "clock_before_mhz": clock_before,
        "clock_after_mhz": clock_after,
        "post_mult_value": post_mult,
        "candidate": {
            "file": args.candidate,
            "backend": getattr(cand_mod, "BACKEND", None),
            "launches": getattr(cand_mod, "LAUNCHES", None),
        },
        "deployed": D.describe(),
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2, default=str)
    print("WROTE", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
