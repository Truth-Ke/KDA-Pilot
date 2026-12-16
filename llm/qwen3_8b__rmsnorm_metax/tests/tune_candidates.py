"""Task-local tuning probe for the mcTriton RMSNorm candidate (GPU 7 only).

Measures, with the same event/wall methodology as bench/benchmark.py:
  * the deployed flashinfer baseline call,
  * the current candidate wrapper and its bare cached-`run` floor,
  * a same-signature "null" kernel (pure dispatch floor),
  * kernel variants: runtime-arg vs constexpr-specialized, num_warps 1/2/4/8/16,
    and a multi-row-per-program variant for small/mid M.

Not part of the acceptance path; it exists to choose the shipped kernel.
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

import torch

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from baseline.deployed_rmsnorm import rmsnorm_baseline  # noqa: E402
from solution.rmsnorm_mctriton import rmsnorm_candidate  # noqa: E402

DEV = "cuda:0"
N = 4096
RAW = torch._C._cuda_getCurrentRawStream


def bench_call(fn, inner, trials=5):
    torch.cuda.synchronize()
    ev, wl = [], []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        w0 = time.perf_counter()
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        e.synchronize()
        w1 = time.perf_counter()
        ev.append(s.elapsed_time(e) * 1000.0 / inner)
        wl.append((w1 - w0) * 1e6 / inner)
    return statistics.median(ev), statistics.median(wl)


# ---------------------------------------------------------------- kernels
@triton.jit
def _null_kernel(X, W, Y, eps, N, SX, SY, BLOCK: tl.constexpr):
    pass


@triton.jit
def _k_generic(X, W, Y, SX, SY, N, eps, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(X + row * SX + cols).to(tl.float32)
    else:
        x = tl.load(X + row * SX + cols, mask=cols < N, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    if EVEN:
        w = tl.load(W + cols).to(tl.float32)
    else:
        w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = x * rstd * w
    if EVEN:
        tl.store(Y + row * SY + cols, y.to(Y.dtype.element_ty))
    else:
        tl.store(Y + row * SY + cols, y.to(Y.dtype.element_ty), mask=cols < N)


@triton.jit
def _k_const(X, W, Y, EPS: tl.constexpr, N: tl.constexpr, SX: tl.constexpr,
            SY: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * SX + cols).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + EPS)
    w = tl.load(W + cols).to(tl.float32)
    y = x * rstd * w
    tl.store(Y + row * SY + cols, y.to(Y.dtype.element_ty))


@triton.jit
def _k_rows(X, W, Y, M, EPS: tl.constexpr, N: tl.constexpr, R: tl.constexpr,
            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK)
    mask = rows[:, None] < M
    x = tl.load(X + rows[:, None] * N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + EPS)
    w = tl.load(W + cols).to(tl.float32)
    y = x * rstd[:, None] * w[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], y.to(Y.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------- launchers
class Launcher:
    """Capture a CompiledKernel once, then call run() with bound args."""

    def __init__(self, build, args_fn):
        self.args_fn = args_fn
        self.build = build
        self.kernel = None

    def __call__(self, *tensors):
        if self.kernel is None:
            with torch.cuda.device(0):
                self.kernel = self.build(*tensors)
        k = self.kernel
        k.run(*self.args_fn(k, *tensors))


def make_generic(nw, x, w, y, strided=False):
    kernel = _k_generic[(x.shape[0],)](x, w, y, x.stride(0), y.stride(0), N, 1e-6,
                                      BLOCK=N, EVEN=True, num_warps=nw)
    return kernel


def make_const(nw, x, w, y):
    kernel = _k_const[(x.shape[0],)](x, w, y, 1e-6, N, x.stride(0), y.stride(0),
                                     BLOCK=N, num_warps=nw)
    return kernel


def make_rows(r, nw, x, w, y):
    grid = ((x.shape[0] + r - 1) // r,)
    kernel = _k_rows[grid](x, w, y, x.shape[0], 1e-6, N, r, BLOCK=N, num_warps=nw)
    return kernel


def run_args_generic(k, x, w, y):
    return (x.shape[0], 1, 1, RAW(0), k.function, k.packed_metadata, None, None, None,
            x, w, y, x.stride(0), y.stride(0), N, 1e-6, N, True)


def run_args_const(k, x, w, y):
    return (x.shape[0], 1, 1, RAW(0), k.function, k.packed_metadata, None, None, None,
            x, w, y, 1e-6, N, x.stride(0), y.stride(0), N)


def run_args_rows(k, x, w, y):
    grid = ((x.shape[0] + 3) // 3,)
    return (grid[0], 1, 1, RAW(0), k.function, k.packed_metadata, None, None, None,
            x, w, y, x.shape[0], 1e-6, N, 3, N)


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    print("triton:", triton.__version__, "torch:", torch.__version__)

    gen = torch.Generator(device=DEV).manual_seed(11)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)

    cases = [1, 7, 8, 46, 181, 721, 1291, 4501, 8192]
    inner_of = {1: 2000, 7: 2000, 8: 2000, 46: 1000, 181: 500, 721: 200,
                1291: 100, 4501: 30, 8192: 20}

    hdr = (f"{'M':>5} {'variant':>26} {'event_us':>9} {'wall_us':>9}")
    print("\n" + hdr)
    print("-" * len(hdr))
    summaries = {}
    for M in cases:
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        y = torch.empty_like(x)
        inner = inner_of[M]

        ev, wl = bench_call(lambda: rmsnorm_baseline(x, w, 1e-6, y), inner)
        print(f"{M:5d} {'deployed flashinfer':>26} {ev:9.3f} {wl:9.3f}")
        ev, wl = bench_call(lambda: rmsnorm_candidate(x, w, 1e-6, y), inner)
        print(f"{M:5d} {'current wrapper':>26} {ev:9.3f} {wl:9.3f}")

        # bare cached-run floor of the current kernel
        with torch.cuda.device(0):
            cur = _k_generic[(M,)](x, w, y, x.stride(0), y.stride(0), N, 1e-6,
                                   BLOCK=N, EVEN=True, num_warps=8)
        cur_args = (M, 1, 1, RAW(0), cur.function, cur.packed_metadata, None, None, None,
                    x, w, y, x.stride(0), y.stride(0), N, 1e-6, N, True)
        ev, wl = bench_call(lambda: cur.run(*cur_args), inner)
        print(f"{M:5d} {'current bare run()':>26} {ev:9.3f} {wl:9.3f}")

        with torch.cuda.device(0):
            nul = _null_kernel[(M,)](x, w, y, 1e-6, N, x.stride(0), y.stride(0),
                                     BLOCK=N, num_warps=8)
        nul_args = (M, 1, 1, RAW(0), nul.function, nul.packed_metadata, None, None, None,
                    x, w, y, 1e-6, N, x.stride(0), y.stride(0), N)
        ev, wl = bench_call(lambda: nul.run(*nul_args), inner)
        print(f"{M:5d} {'null kernel same sig':>26} {ev:9.3f} {wl:9.3f}")

        for nw in (1, 2, 4, 8, 16):
            with torch.cuda.device(0):
                k = make_generic(nw, x, w, y)
            ev, wl = bench_call(lambda: k.run(*run_args_generic(k, x, w, y)), inner)
            print(f"{M:5d} {'generic nw=%d' % nw:>26} {ev:9.3f} {wl:9.3f}")
            summaries[(M, f"gen{nw}")] = (ev, wl)

        for nw in (1, 2, 4, 8, 16):
            with torch.cuda.device(0):
                k = make_const(nw, x, w, y)
            ev, wl = bench_call(lambda: k.run(*run_args_const(k, x, w, y)), inner)
            print(f"{M:5d} {'const nw=%d' % nw:>26} {ev:9.3f} {wl:9.3f}")
            summaries[(M, f"const{nw}")] = (ev, wl)

        for r in (2, 4):
            with torch.cuda.device(0):
                k = make_rows(r, 8, x, w, y)
            grid = ((M + r - 1) // r,)
            args = (grid[0], 1, 1, RAW(0), k.function, k.packed_metadata, None, None, None,
                    x, w, y, M, 1e-6, N, r, N)
            ev, wl = bench_call(lambda: k.run(*args), inner)
            print(f"{M:5d} {'rows=%d nw=8' % r:>26} {ev:9.3f} {wl:9.3f}")
            summaries[(M, f"rows{r}")] = (ev, wl)
        print()

    # correctness spot-check of the const kernel vs baseline
    for M in (1, 7, 46, 1291):
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        y = torch.full_like(x, float("nan"))
        with torch.cuda.device(0):
            k = make_const(8, x, w, y)
        k.run(*run_args_const(k, x, w, y))
        ref = torch.empty_like(x)
        rmsnorm_baseline(x, w, 1e-6, ref)
        torch.cuda.synchronize()
        d = (y.float() - ref.float()).abs().max().item()
        print(f"const-kernel check M={M:5d} max_abs_vs_baseline={d:.3e} nan={bool(torch.isnan(y).any())}")

    print("\nsummary (event/wall medians of medians):")
    for nw in (1, 2, 4, 8):
        evs = [summaries[(M, f"gen{nw}")][0] for M in cases]
        print(f"  gen{nw}: " + " ".join(f"{M}:{e:.2f}" for M, e in zip(cases, evs)))


if __name__ == "__main__":
    main()
