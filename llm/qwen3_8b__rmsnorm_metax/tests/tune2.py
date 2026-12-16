"""Second tuning round: large-M kernel shape and per-call Python cost.

Questions:
  1. Is the large-M candidate bandwidth-bound or block-dispatch-bound?
     (copy kernel = traffic ceiling; null kernel = dispatch floor)
  2. Do persistent / multi-row-per-program kernels beat one-row-per-program?
  3. How much Python does the current wrapper add over the bare launcher, and
     which operations dominate? (guides the shipped fast path)

GPU 7 only; diagnostic, not acceptance.
"""
from __future__ import annotations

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
SMS = torch.cuda.get_device_properties(0).multi_processor_count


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


@triton.jit
def _copy(X, Y, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = row * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.load(X + offs))


@triton.jit
def _null(X, W, Y, M, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    pass


@triton.jit
def _k1(X, W, Y, M, EPS: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + cols).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / N)
    rstd = 1.0 / tl.sqrt(var + EPS)
    w = tl.load(W + cols).to(tl.float32)
    tl.store(Y + row * N + cols, (x * rstd * w).to(Y.dtype.element_ty))


@triton.jit
def _k_persist(X, W, Y, M, EPS: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    w = tl.load(W + cols).to(tl.float32)
    for row in range(pid, M, nprog):
        x = tl.load(X + row * N + cols).to(tl.float32)
        var = tl.sum(x * x, axis=0) * (1.0 / N)
        rstd = 1.0 / tl.sqrt(var + EPS)
        tl.store(Y + row * N + cols, (x * rstd * w).to(Y.dtype.element_ty))


@triton.jit
def _k_chunk(X, W, Y, M, EPS: tl.constexpr, N: tl.constexpr, R: tl.constexpr,
             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    w = tl.load(W + cols).to(tl.float32)
    base = pid * R
    for i in range(R):
        row = base + i
        if row < M:
            x = tl.load(X + row * N + cols).to(tl.float32)
            var = tl.sum(x * x, axis=0) * (1.0 / N)
            rstd = 1.0 / tl.sqrt(var + EPS)
            tl.store(Y + row * N + cols, (x * rstd * w).to(Y.dtype.element_ty))


@triton.jit
def _k_rows2(X, W, Y, M, EPS: tl.constexpr, N: tl.constexpr, R: tl.constexpr,
             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK)
    mask = rows[:, None] < M
    x = tl.load(X + rows[:, None] * N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) * (1.0 / N)
    rstd = 1.0 / tl.sqrt(var + EPS)
    w = tl.load(W + cols).to(tl.float32)
    y = x * rstd[:, None] * w[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], y.to(Y.dtype.element_ty), mask=mask)


def launch_args(k, grid, *runtime):
    return (grid, 1, 1, RAW(0), k.function, k.packed_metadata, None, None, None, *runtime)


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    print(f"triton {triton.__version__}  torch {torch.__version__}  SMs={SMS}")
    gen = torch.Generator(device=DEV).manual_seed(21)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)

    cases = [721, 1291, 4501, 8192]
    inner_of = {721: 200, 1291: 100, 4501: 30, 8192: 20}

    for M in cases:
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        y = torch.empty_like(x)
        inner = inner_of[M]
        nbytes = M * N * 2 * 2
        print(f"\n===== M={M}  traffic={nbytes/2**20:.1f} MiB =====")

        with torch.cuda.device(0):
            c = _copy[(M,)](x, y, BLOCK=N, num_warps=4)
        ev, wl = bench_call(lambda: c.run(*launch_args(c, M, x, y, N)), inner)
        print(f"  copy nw=4              {ev:8.2f} {wl:8.2f}  {nbytes/ev/1e3:7.0f} GB/s")

        for nw in (2, 4):
            with torch.cuda.device(0):
                k = _k1[(M,)](x, w, y, M, 1e-6, N, BLOCK=N, num_warps=nw)
            ev, wl = bench_call(lambda: k.run(*launch_args(k, M, x, w, y, M, 1e-6, N, N)), inner)
            print(f"  row/prog nw={nw}         {ev:8.2f} {wl:8.2f}  {nbytes/ev/1e3:7.0f} GB/s")

        for nw in (2, 4):
            with torch.cuda.device(0):
                nul = _null[(M,)](x, w, y, M, 1e-6, N, BLOCK=N, num_warps=nw)
            ev, wl = bench_call(lambda: nul.run(*launch_args(nul, M, x, w, y, M, 1e-6, N, N)), inner)
            print(f"  null  nw={nw} grid={M:<5d} {ev:8.2f} {wl:8.2f}")

        for nw in (2, 4, 8):
            for mult in (2, 4, 8, 16):
                nprog = min(M, SMS * mult)
                with torch.cuda.device(0):
                    k = _k_persist[(nprog,)](x, w, y, M, 1e-6, N, BLOCK=N, num_warps=nw)
                ev, wl = bench_call(
                    lambda: k.run(*launch_args(k, nprog, x, w, y, M, 1e-6, N, N)), inner)
                print(f"  persist nw={nw} nprog={nprog:<5d} {ev:8.2f} {wl:8.2f}  "
                      f"{nbytes/ev/1e3:7.0f} GB/s")

        for nw in (2, 4):
            for r in (2, 4, 8):
                grid = (M + r - 1) // r
                with torch.cuda.device(0):
                    k = _k_chunk[(grid,)](x, w, y, M, 1e-6, N, r, BLOCK=N, num_warps=nw)
                ev, wl = bench_call(
                    lambda: k.run(*launch_args(k, grid, x, w, y, M, 1e-6, N, r, N)), inner)
                print(f"  chunk nw={nw} R={r}          {ev:8.2f} {wl:8.2f}  "
                      f"{nbytes/ev/1e3:7.0f} GB/s")

        for nw in (4,):
            for r in (2, 4):
                grid = (M + r - 1) // r
                with torch.cuda.device(0):
                    k = _k_rows2[(grid,)](x, w, y, M, 1e-6, N, r, BLOCK=N, num_warps=nw)
                ev, wl = bench_call(
                    lambda: k.run(*launch_args(k, grid, x, w, y, M, 1e-6, N, r, N)), inner)
                print(f"  rows2 nw={nw} R={r}          {ev:8.2f} {wl:8.2f}  "
                      f"{nbytes/ev/1e3:7.0f} GB/s")

    # ---------------- Python per-call cost at M=1
    print("\n===== per-call Python cost (M=1) =====")
    x = torch.randn(1, N, device=DEV, dtype=torch.bfloat16, generator=gen)
    y = torch.empty_like(x)
    inner = 20000

    with torch.cuda.device(0):
        k = _k1[(1,)](x, w, y, 1, 1e-6, N, BLOCK=N, num_warps=4)
    args = launch_args(k, 1, x, w, y, 1, 1e-6, N, N)

    ev, wl = bench_call(lambda: k.run(*args), inner)
    print(f"  bare run(*args)                 {ev:8.3f} {wl:8.3f}")

    ev, wl = bench_call(lambda: rmsnorm_candidate(x, w, 1e-6, y), inner)
    print(f"  current rmsnorm_candidate       {ev:8.3f} {wl:8.3f}")

    # replicate the harness call path: adapter.call_candidate + supported()
    sys.path.insert(0, str(TASK_ROOT / "bench"))
    import adapter  # noqa: E402

    wl_case = {"tensors": {"arg.0": {"shape": [1, N], "dtype": "torch.bfloat16"},
                           "arg.1": {"shape": [N], "dtype": "torch.bfloat16"}},
               "args": [None, None, 1e-6], "result": {"shape": [1, N], "dtype": "torch.bfloat16"}}
    case = adapter.make_case(wl_case, device=torch.device(DEV), seed=3)
    inputs, outputs = case["inputs"], case["candidate_outputs"]
    ev, wl = bench_call(lambda: adapter.call_candidate(wl_case, inputs, outputs), inner)
    print(f"  adapter.call_candidate          {ev:8.3f} {wl:8.3f}")
    ev, wl = bench_call(lambda: adapter.call_baseline(wl_case, inputs, outputs), inner)
    print(f"  adapter.call_baseline           {ev:8.3f} {wl:8.3f}")

    # atomized costs
    def timeit(fn, n=200000):
        w0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - w0) * 1e6 / n

    print(f"  x.data_ptr()                    {timeit(lambda: x.data_ptr()):8.3f} us")
    print(f"  x.stride(0)                     {timeit(lambda: x.stride(0)):8.3f} us")
    print(f"  x.dtype is bf16                 {timeit(lambda: x.dtype is torch.bfloat16):8.3f} us")
    print(f"  x.is_contiguous()               {timeit(lambda: x.is_contiguous()):8.3f} us")
    print(f"  x.shape                         {timeit(lambda: x.shape):8.3f} us")
    print(f"  x.device.index                  {timeit(lambda: x.device.index):8.3f} us")
    print(f"  tuple+dict get (7 keys)         {timeit(lambda: _d.get((1, N, N, N, 0, 0, 0))):8.3f} us"
          if False else "  (dict microbench skipped)")
    print(f"  x.shape[1]                      {timeit(lambda: x.shape[1]):8.3f} us")
    print(f"  torch.cuda.current_stream()     {timeit(lambda: torch.cuda.current_stream()):8.3f} us")
    print(f"  RAW(0)                          {timeit(lambda: RAW(0)):8.3f} us")


_d = {}

if __name__ == "__main__":
    main()
