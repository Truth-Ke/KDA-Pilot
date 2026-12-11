"""Fused RMSNorm + dynamic per-token INT8 quant for MetaX C550.

Contract (frozen reference semantics, declared):
    rinv   = rsqrt(mean(x^2) + eps)              fp32, reduction order = this kernel
    y32    = (x32 * rinv) * w32                  fp32
    y      = round_bf16_rne(y32)
    absmax = max_i |y[r, i]|, floored at 1e-10
    scale  = absmax / 127.0                      IEEE fp32 division (div_rn)
    q      = clamp(round_half_away(y / scale), -128, 127)

`run(x, w, eps)` returns (q int8 [M,N], scale fp32 [M,1], y bf16 [M,N]).
The bf16 y is part of the operator: the model's attention consumes it
(indexer/compressor read `x` while dense projections read (q, scale)).

Dispatch (frozen after dev sweeps, see docs/results.md):
    N == 5120 and M >= 2048      -> rows3d [RM=8, 2x2048]+[1024], 16 warps
    N == 5120 and 256 <= M < 2048-> rows3d [RM=4, 2x2048]+[1024], 8 warps
    N == 5120 and M < 256        -> single row [2x2048]+[1024], 4 warps
    other                         -> generic chunked fallback (exact)
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


# ------------------------------------------------------------------ arithmetic
@triton.jit
def _round_half_away(q):
    """Exact roundf on fp32 q (ties away from zero), returning int32."""
    a = tl.abs(q)
    r = (a + 0.5).to(tl.int32)
    r = tl.where(a < 0.5, 0, r)
    r = tl.where(q < 0, -r, r)
    return tl.minimum(tl.maximum(r, -128), 127)


@triton.jit
def _quant_scale(x, scale):
    """Markstein-corrected x/scale (== IEEE div_rn), then exact roundf."""
    r = 1.0 / scale
    y = x.to(tl.float32)
    q0 = y * r
    q = tl.fma(tl.fma(-scale, q0, y), r, q0)
    return _round_half_away(q)


@triton.jit
def _fused_rows_kernel(x_ptr, y_ptr, q_ptr, s_ptr, w_ptr, M, eps,
                       N: tl.constexpr, RM: tl.constexpr, RC: tl.constexpr,
                       RB: tl.constexpr, B2: tl.constexpr):
    """[RM, RC*RB] + [RM, B2] tile per program; one x read, two reductions."""
    rows = tl.program_id(0) * RM + tl.arange(0, RM)
    rmask = rows < M
    offs = rows[:, None, None] * N \
        + tl.arange(0, RC)[None, :, None] * RB \
        + tl.arange(0, RB)[None, None, :]
    x1 = tl.load(x_ptr + offs, mask=rmask[:, None, None], other=0.0)
    x1f = x1.to(tl.float32)
    ss = tl.sum(tl.sum(x1f * x1f, axis=2), axis=1)  # [RM] fp32
    c2 = RC * RB + tl.arange(0, B2)
    offs2 = rows[:, None] * N + c2[None, :]
    x2 = tl.load(x_ptr + offs2, mask=rmask[:, None], other=0.0)
    x2f = x2.to(tl.float32)
    ss += tl.sum(x2f * x2f, axis=1)
    rinv = tl.rsqrt(ss / N + eps)  # [RM]

    w1 = tl.load(w_ptr + tl.arange(0, RC)[None, :, None] * RB
                 + tl.arange(0, RB)[None, None, :]).to(tl.float32)
    y1 = ((x1f * rinv[:, None, None]) * w1).to(tl.bfloat16)
    b1 = (y1.to(tl.int16, bitcast=True) & 0x7FFF).to(tl.int32)
    amax = tl.max(tl.max(b1, axis=2), axis=1) << 16
    w2 = tl.load(w_ptr + c2).to(tl.float32)
    y2 = ((x2f * rinv[:, None]) * w2[None, :]).to(tl.bfloat16)
    b2v = (y2.to(tl.int16, bitcast=True) & 0x7FFF).to(tl.int32)
    amax = tl.maximum(amax, tl.max(b2v, axis=1) << 16)
    absmax = amax.to(tl.float32, bitcast=True)
    scale = libdevice.div_rn(tl.maximum(absmax, 1e-10), 127.0)

    tl.store(s_ptr + rows, scale, mask=rmask)
    tl.store(y_ptr + offs, y1, mask=rmask[:, None, None])
    tl.store(q_ptr + offs, _quant_scale(y1, scale[:, None, None]).to(tl.int8),
             mask=rmask[:, None, None])
    tl.store(y_ptr + offs2, y2, mask=rmask[:, None])
    tl.store(q_ptr + offs2, _quant_scale(y2, scale[:, None]).to(tl.int8),
             mask=rmask[:, None])


@triton.jit
def _fused_single_kernel(x_ptr, y_ptr, q_ptr, s_ptr, w_ptr, eps,
                         N: tl.constexpr, RC: tl.constexpr,
                         RB: tl.constexpr, B2: tl.constexpr):
    """One row per program: [RC, RB] + [B2] tile, no mask on the main tile."""
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, RC)[:, None] * RB + tl.arange(0, RB)[None, :]
    x1 = tl.load(x_ptr + base + offs)
    x1f = x1.to(tl.float32)
    ss = tl.sum(tl.sum(x1f * x1f, axis=1), axis=0)
    c2 = RC * RB + tl.arange(0, B2)
    x2 = tl.load(x_ptr + base + c2)
    x2f = x2.to(tl.float32)
    ss += tl.sum(x2f * x2f, axis=0)
    rinv = tl.rsqrt(ss / N + eps)

    w1 = tl.load(w_ptr + tl.arange(0, RC)[:, None] * RB
                 + tl.arange(0, RB)[None, :]).to(tl.float32)
    y1 = ((x1f * rinv) * w1).to(tl.bfloat16)
    b1 = (y1.to(tl.int16, bitcast=True) & 0x7FFF).to(tl.int32)
    amax = tl.max(b1) << 16
    w2 = tl.load(w_ptr + c2).to(tl.float32)
    y2 = ((x2f * rinv) * w2).to(tl.bfloat16)
    b2v = (y2.to(tl.int16, bitcast=True) & 0x7FFF).to(tl.int32)
    amax = tl.maximum(amax, tl.max(b2v) << 16)
    absmax = amax.to(tl.float32, bitcast=True)
    scale = libdevice.div_rn(tl.maximum(absmax, 1e-10), 127.0)

    tl.store(s_ptr + row, scale)
    tl.store(y_ptr + base + offs, y1)
    tl.store(q_ptr + base + offs, _quant_scale(y1, scale).to(tl.int8))
    tl.store(y_ptr + base + c2, y2)
    tl.store(q_ptr + base + c2, _quant_scale(y2, scale).to(tl.int8))


@triton.jit
def _fused_generic_kernel(x_ptr, y_ptr, q_ptr, s_ptr, w_ptr, M, N, eps,
                          BLOCK: tl.constexpr):
    """Chunked exact fallback for any N (dev; not on the serving path)."""
    row = tl.program_id(0)
    base = row * N
    ss = 0.0
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    rinv = tl.rsqrt(ss / N + eps)
    amax = tl.zeros((BLOCK,), tl.int32)
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = ((x * rinv) * w).to(tl.bfloat16)
        b = (y.to(tl.int16, bitcast=True) & 0x7FFF).to(tl.int32)
        amax = tl.maximum(amax, b)
    absmax = (tl.max(amax) << 16).to(tl.float32, bitcast=True)
    scale = libdevice.div_rn(tl.maximum(absmax, 1e-10), 127.0)
    tl.store(s_ptr + row, scale)
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = ((x * rinv) * w).to(tl.bfloat16)
        tl.store(y_ptr + base + cols, y, mask=mask)
        tl.store(q_ptr + base + cols, _quant_scale(y, scale).to(tl.int8),
                 mask=mask)


# ------------------------------------------------------------------ dispatch
DEFAULT_VARIANT = "auto"


def _alloc(x):
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    s = torch.empty((x.numel() // x.shape[-1], 1), device=x.device,
                    dtype=torch.float32)
    return q, y, s


def run_variant(x: torch.Tensor, w: torch.Tensor, eps: float, variant: str):
    """Dev entry: explicit variant string. Returns (q, scale, y)."""
    assert x.dim() == 2 and x.is_contiguous()
    m, n = x.shape
    q, y, s = _alloc(x)
    if variant == "generic":
        _fused_generic_kernel[(m,)](x, y, q, s, w, m, n, eps, BLOCK=1024,
                                    num_warps=8, num_stages=1)
        return q, s, y
    if variant.startswith("single:"):
        rc, rb, b2, nw = (int(v) for v in variant.split(":")[1:])
        _fused_single_kernel[(m,)](x, y, q, s, w, eps, N=n, RC=rc, RB=rb,
                                   B2=b2, num_warps=nw, num_stages=1)
        return q, s, y
    if variant.startswith("rows:"):
        rm, rc, rb, b2, nw = (int(v) for v in variant.split(":")[1:])
        _fused_rows_kernel[(triton.cdiv(m, rm),)](x, y, q, s, w, m, eps, N=n,
                                                  RM=rm, RC=rc, RB=rb, B2=b2,
                                                  num_warps=nw, num_stages=1)
        return q, s, y
    raise ValueError(variant)


def _dispatch(m: int, n: int):
    if n == 5120:
        # Dev sweeps 2026-12-10: single-row [2x2048]+[1024] with 4 warps is the
        # fastest Triton variant at every tested M; multirow spills private
        # memory (9-24 KB/thread > 4 KB limit).
        return "single:2:2048:1024:4"
    return "generic"


def run_triton(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20):
    """Exact Triton candidate: (q int8, scale fp32 [M,1], y bf16)."""
    assert x.dim() == 2 and x.is_contiguous()
    return run_variant(x, w, eps, _dispatch(x.shape[0], x.shape[1]))


# --------------------------------------------------------- deployed variants
def run_merged(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20):
    """The merged cr1-v1 path as wired: vendor wrapper, two zeros_like fills."""
    import sgl_kernel
    q, y, s = sgl_kernel.rms_norm_dynamic_per_token_quant_custom(
        x.contiguous(), w, eps, torch.int8)
    return q, s, y


def run_empty(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20):
    """Same vendor op, SGLang-side torch.empty outputs (no zero-fill).

    Full-coverage check (scripts/dev_bench1.py poison test): the op overwrites
    every element of out/out_bf16/scales, so empty buffers are safe.
    """
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    s = torch.empty((x.numel() // x.shape[-1], 1), device=x.device,
                    dtype=torch.float32)
    torch.ops.sgl_kernel.rms_norm_dynamic_per_token_quant_custom.default(
        q, y, x, w, s, eps, None, None)
    return q, s, y


ARMS = {
    "merged": run_merged,   # cr1-v1 path as wired (candidate_000)
    "empty": run_empty,     # legal single-instance variant (candidate_001)
    "triton": run_triton,   # exact Triton kernel (candidate_002)
}


def run(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20):
    """Best legal single-instance variant (vendor op, empty outputs)."""
    return run_empty(x, w, eps)


def describe() -> dict:
    return {
        "candidate_000": {
            "name": "merged-as-wired",
            "callable": "sgl_kernel.rms_norm_dynamic_per_token_quant_custom",
            "kernel": "vllm::rms_norm_dynamic_per_token_quant_custom_kernel",
            "kernel_launches_per_call": 3,
            "note": "vendor wrapper uses torch.zeros_like for both outputs",
        },
        "candidate_001": {
            "name": "vendor-op-empty-outputs",
            "kernel_launches_per_call": 1,
            "note": "same vendor kernel; SGLang-side torch.empty allocations",
        },
        "candidate_002": {
            "name": "triton-exact-fused",
            "kernel": "_fused_single_kernel",
            "kernel_launches_per_call": 1,
            "note": "exact div_rn + round-half-away; slower than the vendor op",
        },
    }


def grid_for(n: int, m: int) -> int:
    """Candidate launch grid (programs) for the util launch-floor reference."""
    v = _dispatch(m, n)
    if v.startswith("rows:"):
        return triton.cdiv(m, int(v.split(":")[1]))
    return m
