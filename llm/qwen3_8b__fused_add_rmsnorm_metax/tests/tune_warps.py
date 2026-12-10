"""Task-local num_warps sweep for the fused-add mcTriton kernel on C500.

The fused-add kernel moves ~2x the bytes of plain RMSNorm, so the plain-task
tuning (num_warps=8) is a hypothesis, not a fact. Sweep warps x M with cached
CompiledKernel.run launches and event timing; print a table. Tuning runs are
separate from the formal benchmark (which excludes JIT).

    CUDA_VISIBLE_DEVICES=6 MACA_VISIBLE_DEVICES=6 /opt/conda/bin/python tests/tune_warps.py
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

DEV = "cuda:0"
N = 4096
EPS = 1e-6


@triton.jit
def _k(X, R, W, stride_x, stride_r, N, eps, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if EVEN:
        xv = tl.load(X + row * stride_x + cols).to(tl.float32)
        rv = tl.load(R + row * stride_r + cols).to(tl.float32)
    else:
        m = cols < N
        xv = tl.load(X + row * stride_x + cols, mask=m, other=0.0).to(tl.float32)
        rv = tl.load(R + row * stride_r + cols, mask=m, other=0.0).to(tl.float32)
    s = xv + rv
    if EVEN:
        tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty))
    else:
        tl.store(R + row * stride_r + cols, s.to(R.dtype.element_ty), mask=cols < N)
    var = tl.sum(s * s, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    if EVEN:
        wv = tl.load(W + cols).to(tl.float32)
    else:
        wv = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = s * rstd * wv
    if EVEN:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty))
    else:
        tl.store(X + row * stride_x + cols, y.to(X.dtype.element_ty), mask=cols < N)


def main():
    torch.cuda.set_device(DEV)
    torch.set_grad_enabled(False)
    raw = torch._C._cuda_getCurrentRawStream
    gen = torch.Generator(device=DEV).manual_seed(11)
    w = torch.randn(N, device=DEV, dtype=torch.bfloat16, generator=gen)
    Ms = [1, 8, 46, 181, 721, 1291, 2251, 4501, 8192]
    warps = [2, 4, 8, 16]
    print(f"{'M':>6} " + " ".join(f"w={nw:<2d} ev_us" for nw in warps) + "   best")
    results = {}
    for M in Ms:
        x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        r = torch.randn(M, N, device=DEV, dtype=torch.bfloat16, generator=gen)
        row = {}
        for nw in warps:
            with torch.cuda.device(0):
                c = _k[(M,)](x, r, w, N, N, N, EPS, BLOCK=4096, EVEN=True, num_warps=nw)
            torch.cuda.synchronize()
            inner = 300 if M <= 181 else (60 if M <= 2251 else 20)
            # warmup
            for _ in range(20):
                c.run(M, 1, 1, raw(0), c.function, c.packed_metadata, None, None, None,
                      x, r, w, N, N, N, EPS, 4096, True)
            torch.cuda.synchronize()
            st, en = torch.cuda.Event(True), torch.cuda.Event(True)
            st.record()
            for _ in range(inner):
                c.run(M, 1, 1, raw(0), c.function, c.packed_metadata, None, None, None,
                      x, r, w, N, N, N, EPS, 4096, True)
            en.record()
            en.synchronize()
            row[nw] = st.elapsed_time(en) * 1000 / inner
        best = min(row, key=row.get)
        results[M] = row
        print(f"{M:>6} " + " ".join(f"{row[nw]:10.3f}" for nw in warps) + f"   w={best}")
    print("\nNOTE: event time at small M includes launch gaps (dispatch-bound);")
    print("the formal benchmark judges wall latency with fresh per-call states.")


if __name__ == "__main__":
    main()
