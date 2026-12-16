#!/usr/bin/env python3
"""Per-kernel device-time attribution on MetaX (the NCU replacement).

Runs a baseline callable and a candidate callable under torch.profiler with
CUDA activity and prints each kernel's device time and call count, so you can
tell "which kernel ran and how long it took" without NCU -- which MACA does not
have.

It answers exactly one question: did the candidate kernel actually run, and how
much device time did each side spend? It does NOT measure wall time; Python
dispatch, wrapper and sync cost are invisible here. Report both.

    python profile_kernel.py --baseline a.py:fn_b --candidate b.py:fn_c \
        --shape 1024,4096 --iters 50

The callables are imported and called as fn(x, weight, eps, out) with 2-D bf16
tensors by default. For a different contract, use the inline profiler recipe
in SKILL.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile


def load(path_spec: str):
    path, _, attr = path_spec.partition(":")
    p = Path(path).resolve()
    if not p.exists():
        raise SystemExit(f"no such file: {p}")
    sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location(f"_prof_{p.stem}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, attr)
    return fn


def rows(prof) -> list[tuple[str, int, float]]:
    out = []
    for e in prof.key_averages():
        if e.self_device_time_total > 0:
            out.append((e.key, e.count, e.self_device_time_total))
    return sorted(out, key=lambda r: -r[2])


def collect(fn, inputs, iters: int) -> list[tuple[str, int, float]]:
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn(*inputs)
        torch.cuda.synchronize()
    return rows(prof)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="path.py:fn")
    ap.add_argument("--candidate", required=True, help="path.py:fn")
    ap.add_argument("--shape", default="1024,4096", help="M,N")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--eps", type=float, default=1e-6)
    args = ap.parse_args()
    if args.iters <= 0:
        ap.error("--iters must be positive")

    m, n = (int(v) for v in args.shape.split(","))
    dtype = getattr(torch, args.dtype)
    x = torch.randn(m, n, device="cuda", dtype=dtype)
    w = torch.randn(n, device="cuda", dtype=dtype)
    ob = torch.empty_like(x)
    oc = torch.empty_like(x)

    fb = load(args.baseline)
    fc = load(args.candidate)

    for _ in range(args.warmup):
        fb(x, w, args.eps, ob)
        fc(x, w, args.eps, oc)
    torch.cuda.synchronize()

    baseline = collect(fb, (x, w, args.eps, ob), args.iters)
    candidate = collect(fc, (x, w, args.eps, oc), args.iters)
    for label, kernels in (("baseline", baseline), ("candidate", candidate)):
        print(f"\n{label} ({args.iters} operator calls)")
        print(f"{'kernel':<56}{'calls':>7}{'self_dev_us':>13}{'avg_us':>9}")
        for key, count, total in kernels:
            print(f"{key[:56]:<56}{count:>7}{total:>13.1f}{total / count:>9.2f}")
        if not kernels:
            print(f"no CUDA kernels recorded for {label}")

    if not baseline or not candidate:
        return 1

    baseline_us = sum(total for _, _, total in baseline) / args.iters
    candidate_us = sum(total for _, _, total in candidate) / args.iters
    print(f"\nsummed device time: baseline {baseline_us:.2f} us/call, "
          f"candidate {candidate_us:.2f} us/call")
    print(f"baseline/candidate summed device-time ratio: {baseline_us / candidate_us:.3f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
