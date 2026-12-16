"""Fourth probe: alignment-agnostic vs aligned codegen, and wrapper cost.

The deployed flashinfer kernel hard-faults on a 16-byte-misaligned input (its
vec_t<8> load assumes alignment), so alignment is a real precondition, not a
theoretical one. Question: is a Triton build compiled for alignment 1 fast
enough that the shipped fast path can skip per-call alignment probes?

Also measures torch._C._get_tensor_metadata and two lean wrapper prototypes.

GPU 7 only; diagnostic.
"""
from __future__ import annotations

import statistics
import time
from pathlib import Path
import sys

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
_CACHE = {}


def bench_call(fn, inner, trials=7):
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
def _k(X, W, Y, EPS: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + cols).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / N)
    rstd = 1.0 / tl.sqrt(var + EPS)
    w = tl.load(W + cols).to(tl.float32)
    tl.store(Y + row * N + cols, (x * rstd * w).to(Y.dtype.element_ty))


def args_of(k, grid, x, w, y):
    return (grid, 1, 1, RAW(0), k.function, k.packed_metadata, None, None, None,
            x, w, y, 1e-6, N, N)


def oracle(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    gen = torch.Generator(device=DEV).manual_seed(41)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)

    print("=== aligned vs alignment-agnostic build ===")
    for M, inner in ((1, 5000), (721, 300), (8192, 25)):
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        y = torch.empty_like(x)
        big = torch.randn(M * N + 16, device=DEV, dtype=torch.bfloat16, generator=gen)
        x_off = big[1 : 1 + M * N].view(M, N)
        y_off = torch.empty(M * N + 16, device=DEV, dtype=torch.bfloat16)[1 : 1 + M * N].view(M, N)

        with torch.cuda.device(0):
            ka = _k[(M,)](x, w, y, 1e-6, N, BLOCK=N, num_warps=4)
            ku = _k[(M,)](x_off, w, y_off, 1e-6, N, BLOCK=N, num_warps=4)
        print(f"M={M}: x_align={x.data_ptr()%16} x_off_align={x_off.data_ptr()%16} "
              f"y_off_align={y_off.data_ptr()%16}")

        for tag, k, xx, yy in (("aligned build / aligned bufs", ka, x, y),
                               ("agnostic build / offset bufs", ku, x_off, y_off)):
            yy.fill_(float("nan"))
            k.run(*args_of(k, M, xx, w, yy))
            torch.cuda.synchronize()
            ref = oracle(xx, w, 1e-6)
            d = (yy.float() - ref.float()).abs().max().item()
            print(f"   {tag}: max_abs_vs_oracle={d:.3e} nan={bool(torch.isnan(yy).any())}")

        ev, wl = bench_call(lambda: ka.run(*args_of(ka, M, x, w, y)), inner)
        print(f"   aligned  build: event={ev:8.3f} wall={wl:8.3f}")
        ev, wl = bench_call(lambda: ku.run(*args_of(ku, M, x_off, w, y_off)), inner)
        print(f"   agnostic build: event={ev:8.3f} wall={wl:8.3f}")
        try:
            ev, wl = bench_call(lambda: ku.run(*args_of(ku, M, x, w, y)), inner)
            print(f"   agnostic build on ALIGNED bufs: event={ev:8.3f} wall={wl:8.3f}")
        except Exception as exc:
            print("   agnostic-on-aligned failed:", exc)

    print("\n=== metadata + wrapper prototypes ===")
    x = torch.randn(8, N, device=DEV, dtype=torch.bfloat16, generator=gen)
    y = torch.empty_like(x)
    M = x.shape[0]
    with torch.cuda.device(0):
        k = _k[(M,)](x, w, y, 1e-6, N, BLOCK=N, num_warps=4)
    a = args_of(k, M, x, w, y)

    md = torch._C._get_tensor_metadata(x)
    print("metadata:", md)
    for f in ("shape", "stride", "dtype", "device", "storage_offset"):
        print("  ", f, getattr(md, f, "<missing>"))

    def t(fn, n=100000):
        w0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - w0) * 1e6 / n

    print("costs: shape=%.3f stride=%.3f dtype=%.3f data_ptr=%.3f dev_idx=%.3f meta=%.3f"
          % (t(lambda: x.shape), t(lambda: x.stride()), t(lambda: x.dtype),
             t(lambda: x.data_ptr()), t(lambda: x.device.index),
             t(lambda: torch._C._get_tensor_metadata(x))))

    class E:
        pass
    e = E(); e.run, e.function, e.packed_metadata = k.run, k.function, k.packed_metadata
    _CACHE[(x.shape, x.stride(), x.dtype)] = e

    def full_key():
        entry = _CACHE.get((x.shape, x.stride(), x.dtype))
        if entry is not None:
            entry.run(M, 1, 1, RAW(0), entry.function, entry.packed_metadata,
                      None, None, None, x, w, y, 1e-6, N, N)

    def full_key3():
        if (x.shape, x.stride(), x.dtype) in _CACHE and \
           y.shape == x.shape and y.stride() == x.stride() and y.dtype is x.dtype and \
           w.shape[0] == x.shape[1] and w.dtype is x.dtype:
            k.run(*a)

    for name, fn in (("bare run", lambda: k.run(*a)),
                     ("proto key-only x", full_key),
                     ("proto key + guards", full_key3),
                     ("current wrapper", lambda: rmsnorm_candidate(x, w, 1e-6, y))):
        ev, wl = bench_call(fn, 20000)
        print(f"  {name:20s} event={ev:7.3f} wall={wl:7.3f}")


if __name__ == "__main__":
    main()
