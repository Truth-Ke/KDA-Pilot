#!/usr/bin/env python3
"""Dispatch arbiter: how much of the decode win is the kernel, how much is dispatch?

The candidate launches through a cached ``CompiledKernel.run``; the deployed
baseline goes through SGLang's Python wrapper, a custom op, and an AOT binary.
A single candidate-vs-baseline number cannot say which of those differences
produced the win. This script holds the *kernel* fixed and varies only the
dispatch path:

    jit     -- _fused_add_rmsnorm_kernel[grid](...)   (Triton's normal binder)
    cached  -- CompiledKernel.run(...)                (what the candidate ships)
    deploy  -- deployed flashinfer/sgl_kernel path

All three run on the same tensors, interleaved, with the same inner count, and
report both CUDA-event and wall time. No adapter, no entry guard: this is the
bare launch cost, which is what "dispatch-bound" means.

Read it as: cached/deploy is the shipped decode claim; jit/deploy is what the
same kernel would score without the direct-launch work; cached/jit isolates the
dispatch optimization itself.

    bash tests/run_remote.sh arbiter      # inside the container, pinned GPU
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import triton

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from baseline.deployed_fused_add_rmsnorm import fused_add_rmsnorm_baseline  # noqa: E402
from solution.fused_add_rmsnorm_mctriton import (  # noqa: E402
    _fused_add_rmsnorm_kernel,
    _num_warps_for,
    _raw_stream,
    _select_use_raw,
)

SHAPES = [(1, 4096), (8, 4096), (1024, 4096), (8192, 4096)]


def make_case(m: int, n: int, device: torch.device):
    x = torch.randn(m, n, device=device, dtype=torch.bfloat16)
    r = torch.randn(m, n, device=device, dtype=torch.bfloat16)
    w = torch.randn(n, device=device, dtype=torch.bfloat16)
    return x, r, w


def build_cached(x, r, w, eps):
    """Compile once and return the direct-launch entry, as the candidate does."""
    m, n = x.shape
    block = triton.next_power_of_2(n)
    kernel = _fused_add_rmsnorm_kernel[(m,)](
        x, r, w, n, n, n, eps,
        BLOCK=block, EVEN=(block == n), num_warps=_num_warps_for(m),
    )
    return kernel, block


def time_one(fn, inner: int, trials: int):
    events, walls = [], []
    for _ in range(trials):
        start = time.perf_counter()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(inner):
            fn()
        e1.record()
        e1.synchronize()
        walls.append((time.perf_counter() - start) / inner * 1e6)
        events.append(e0.elapsed_time(e1) / inner * 1e3)
    return statistics.median(events), statistics.median(walls)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--inner-decode", type=int, default=256)
    ap.add_argument("--inner-prefill", type=int, default=16)
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    print(f"device={device} {torch.cuda.get_device_name(device)} triton={triton.__version__}")
    print(f"{'M':>6} {'path':>7} {'event_us':>9} {'wall_us':>9} {'vs deploy ev':>12} {'vs deploy wall':>14}")
    rows = []
    for m, n in SHAPES:
        x, r, w = make_case(m, n, device)
        kernel, block = build_cached(x, r, w, args.eps)
        if not _select_use_raw(kernel) or _raw_stream is None:
            print(f"{m:>6} cached direct launch unavailable on this build; shape skipped")
            continue
        stream = _raw_stream(device.index)

        def run_jit():
            _fused_add_rmsnorm_kernel[(m,)](
                x, r, w, n, n, n, args.eps,
                BLOCK=block, EVEN=(block == n), num_warps=_num_warps_for(m),
            )

        def run_cached():
            kernel.run(
                m, 1, 1, stream, kernel.function, kernel.packed_metadata,
                None, None, None,
                x, r, w, n, n, n, float(args.eps), block, block == n,
            )

        def run_deploy():
            fused_add_rmsnorm_baseline(x, r, w, args.eps)

        inner = args.inner_decode if m <= 32 else args.inner_prefill
        for _ in range(20):          # warm all three paths
            run_jit(); run_cached(); run_deploy()
        torch.cuda.synchronize()

        measured = {}
        for name, fn in (("jit", run_jit), ("cached", run_cached), ("deploy", run_deploy)):
            measured[name] = time_one(fn, inner, args.trials)
        base_ev, base_wall = measured["deploy"]
        for name in ("jit", "cached", "deploy"):
            ev, wall = measured[name]
            print(f"{m:>6} {name:>7} {ev:>9.2f} {wall:>9.2f} "
                  f"{base_ev / ev:>12.3f} {base_wall / wall:>14.3f}")
        rows.append((m, measured))

    print("\ninterpretation:")
    for m, measured in rows:
        (jit_ev, jit_wall), (cached_ev, cached_wall), (deploy_ev, deploy_wall) = (
            measured["jit"], measured["cached"], measured["deploy"])
        print(f"  M={m:<5} kernel-only (jit vs deploy): ev {deploy_ev/jit_ev:.3f}x  "
              f"dispatch gain (cached vs jit): ev {jit_ev/cached_ev:.3f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
