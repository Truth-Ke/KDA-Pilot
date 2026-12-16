"""Third probe: alignment specialization and minimal-wrapper cost.

WARNING: this script deliberately runs the deployed flashinfer kernel on a
16-byte-misaligned input to demonstrate the fault. It poisons the CUDA context
of its own process (MX `Memory violation(0x4)`); the post-fault traceback is
the evidence. Superseded by tests/probe4.py for timing. Log:
`docs/probe3_alignment_fault.log`.

1. Does Triton's pointer-alignment specialization change codegen, and how much
   does the aligned vs unaligned compilation cost at M=1 / 721 / 8192?
   If the unaligned build is nearly as fast, the shipped fast path can skip
   per-call alignment probes safely.
2. What does torch._C._get_tensor_metadata return and cost?
3. Prototype lean wrapper cost vs the current one.

GPU 7 only; diagnostic.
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


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    gen = torch.Generator(device=DEV).manual_seed(31)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)

    print("=== alignment specialization ===")
    for M, inner in ((1, 5000), (721, 300), (8192, 25)):
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        y = torch.empty_like(x)
        big = torch.randn(M * N + 16, device=DEV, dtype=torch.bfloat16, generator=gen)
        x_off = big[1 : 1 + M * N].view(M, N)
        y_off = big[8 : 8 + M * N].view(M, N)

        with torch.cuda.device(0):
            ka = _k[(M,)](x, w, y, 1e-6, N, BLOCK=N, num_warps=4)
            ku = _k[(M,)](x_off, w, y_off, 1e-6, N, BLOCK=N, num_warps=4)
        ptr_a = x.data_ptr() % 16
        ptr_u = x_off.data_ptr() % 16
        keys = list(ka.asm.keys())
        print(f"M={M}: x_align={ptr_a} x_off_align={ptr_u} asm_keys={keys}")
        for tag, kern in (("aligned", ka), ("unaligned", ku)):
            for key in keys:
                text = kern.asm[key]
                if isinstance(text, str) and "ld.global" in text:
                    print(f"   {tag} {key}: v8={text.count('v8')} "
                          f"ld={text.count('ld.global')} st={text.count('st.global')}")

        # Correctness of the unaligned build on unaligned buffers.
        y_off.fill_(float("nan"))
        ku.run(*args_of(ku, M, x_off, w, y_off))
        ref = torch.empty_like(x)
        rmsnorm_baseline(x_off, w, 1e-6, ref)
        torch.cuda.synchronize()
        d = (y_off.float() - ref.float()).abs().max().item()
        print(f"   unaligned-build max_abs_vs_baseline={d:.3e}")

        ev, wl = bench_call(lambda: ka.run(*args_of(ka, M, x, w, y)), inner)
        print(f"   aligned   build run: event={ev:8.3f} wall={wl:8.3f}")
        ev, wl = bench_call(lambda: ka.run(*args_of(ka, M, x_off, w, y_off)), inner)
        print(f"   aligned build on UNALIGNED buffers: event={ev:8.3f} wall={wl:8.3f}")
        ev, wl = bench_call(lambda: ku.run(*args_of(ku, M, x_off, w, y_off)), inner)
        print(f"   unaligned build run: event={ev:8.3f} wall={wl:8.3f}")

    print("\n=== torch._C._get_tensor_metadata ===")
    x = torch.randn(4, N, device=DEV, dtype=torch.bfloat16)
    try:
        md = torch._C._get_tensor_metadata(x)
        print("metadata:", md, type(md))
        for f in ("shape", "stride", "dtype", "device", "storage_offset"):
            print(" ", f, getattr(md, f, "<missing>"))
    except Exception as exc:
        print("failed:", exc)

    def t(fn, n=100000):
        w0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - w0) * 1e6 / n

    print("costs: shape=%.3f stride=%.3f dtype=%.3f data_ptr=%.3f device.index=%.3f"
          % (t(lambda: x.shape), t(lambda: x.stride()), t(lambda: x.dtype),
             t(lambda: x.data_ptr()), t(lambda: x.device.index)))
    if hasattr(torch._C, "_get_tensor_metadata"):
        print("cost _get_tensor_metadata=%.3f" % t(lambda: torch._C._get_tensor_metadata(x)))

    print("\n=== wrapper prototypes (M=%d) ===" % x.shape[0])
    M = x.shape[0]
    y = torch.empty_like(x)
    with torch.cuda.device(0):
        k = _k[(M,)](x, w, y, 1e-6, N, BLOCK=N, num_warps=4)
    a = args_of(k, M, x, w, y)

    def bare():
        k.run(*a)

    def proto_key_only():
        # key by (shape, stride, dtype) only -- no alignment/pointer calls
        entry = _cache.get((x.shape, x.stride(), x.dtype))
        if entry is not None:
            entry.run(M, 1, 1, RAW(0), entry.function, entry.packed_metadata,
                      None, None, None, x, w, y, 1e-6, N, N)

    class E:
        pass

    e = E(); e.run, e.function, e.packed_metadata = k.run, k.function, k.packed_metadata
    _cache = {(x.shape, x.stride(), x.dtype): e}

    def proto_last():
        # single-entry cache keyed on tensor identity
        if (x is _last[0]) and (y is _last[1]) and (w is _last[2]):
            k.run(*a)

    _last = (x, y, w)

    for name, fn in (("bare run", bare), ("proto key_only", proto_key_only),
                     ("proto identity", proto_last), ("current wrapper", rmsnorm_candidate)):
        ev, wl = bench_call(fn, 20000)
        print(f"  {name:18s} event={ev:7.3f} wall={wl:7.3f}")


_cache = {}


if __name__ == "__main__":
    main()
