#!/usr/bin/env python3
"""Candidate-only int8 score kernel (mcTriton, xcore1004 / C550).

GAP-IDX-01: score only the published candidate columns, replacing the
deployed full-width `int8_mqa_logits` consume pass on the four ratio-1
consumer layers.

WIP — written during the W2a parked window; not yet run on a GPU. Validate on
the assigned single card after the coordinator's "W2a closed" (Gate 1
correctness + A/B).

Contract (see docs/gap0.md §2):
    q_int8    [rows, 32, 128] int8    contiguous, deployed q (per-row/head scale
                                      already folded into w_eff)
    w_eff     [rows, 32]      fp32    deployed head weights
    k_payload [columns, 128]  int8    flat-K payload (single-request: start=0)
    k_scale   [columns]       fp32    per-position K scale
    blocks    [rows, n]       int32   published blocks, -1 padded
    lens      [rows]          int32   compress_lens per row
    lc        int                     request-level visible length (gate value)
    out       [rows, 8n]      fp32    candidate/block order, -inf invalid

Valid iff block >= 0, pos = block*8 + m%8 < lens[row], pos < lc.
Per valid cell: int8 dot (int32, K=128); exact integer ReLU; fp32 weighted
head sum; TF32-rounded cross-quad reduce (QUAD_TF32=True); KV scale AFTER the
reduction. See docs/gap0.md §2.1/§2.3 for the wheel evidence.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

try:  # package import (bench harness) and flat import (task-local scripts)
    from .contract import (
        candidate_fallback_reason,
        validate_devices,
        validate_inputs,
        validate_request_length,
    )
except ImportError:  # pragma: no cover - flat import path
    from contract import (
        candidate_fallback_reason,
        validate_devices,
        validate_inputs,
        validate_request_length,
    )

_DTYPE_NAMES = {
    torch.int8: "int8",
    torch.int32: "int32",
    torch.float32: "float32",
}


def _dtype_name(tensor: torch.Tensor) -> str:
    name = _DTYPE_NAMES.get(tensor.dtype)
    if name is not None:
        return name
    return str(tensor.dtype).replace("torch.", "")


@triton.jit
def _tf32_round(x):
    """Round an fp32 value to TF32 (10-bit mantissa, RNE on the magnitude)."""
    b = x.to(tl.int32, bitcast=True)
    sign = b & -2147483648          # 0x80000000
    mag = b & 2147483647            # 0x7FFFFFFF
    mag = (mag + 4095 + ((mag >> 13) & 1)) & -8192   # 0xFFF + lsb, mask 0xFFFFE000
    return (sign | mag).to(tl.float32, bitcast=True)


@triton.jit
def _candidate_kernel(
    Q, W, KP, KS, BLOCKS, LENS, OUT,
    width, n_blocks, lc, kcols,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    BN: tl.constexpr, QUAD_TF32: tl.constexpr,
):
    row = tl.program_id(0)
    m = tl.program_id(1) * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    h = tl.arange(0, H)

    mmask = m < width
    block = tl.load(BLOCKS + row * n_blocks + (m // BLOCK), mask=mmask, other=-1)
    pos = block * BLOCK + (m % BLOCK)
    length = tl.load(LENS + row)
    valid = mmask & (block >= 0) & (pos < length) & (pos < lc) & (pos < kcols)

    q = tl.load(Q + row * H * D + h[:, None] * D + d[None, :])
    k = tl.load(KP + pos[:, None] * D + d[None, :],
                mask=valid[:, None], other=0)
    acc = tl.dot(q, tl.trans(k), out_dtype=tl.int32)      # [H, BN] int32
    relu = tl.maximum(acc, 0).to(tl.float32)
    w = tl.load(W + row * H + h)
    weighted = relu * w[:, None]                           # fp32 FMA
    if QUAD_TF32:
        # Deployed epilogue: fp32 sum inside each of 4 head quads, then a
        # TF32-rounded cross-quad sum (mqa_quad_reduce_tf32).
        quads = tl.reshape(weighted, (4, H // 4, BN))
        partial = tl.sum(quads, axis=1)                    # [4, BN] fp32
        total = tl.sum(_tf32_round(partial), axis=0)       # [BN] fp32
    else:
        total = tl.sum(weighted, axis=0)                   # plain fp32 sum
    scale = tl.load(KS + pos, mask=valid, other=0.0)
    score = total * scale                                  # KV scale after reduce
    score = tl.where(valid, score, float("-inf"))
    tl.store(OUT + row * width + m, score, mask=mmask)


def _prepare_candidate_call(
    q: torch.Tensor,
    w: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    blocks: torch.Tensor,
    lens: torch.Tensor,
    lc: int,
    out: torch.Tensor | None,
    block_size: int,
) -> tuple[int, int, int, torch.Tensor]:
    """Validate one operand set; return (rows, n, width, out).

    Validation is deliberately separate from the kernel launch so that the
    benchmark can bind a launcher once and never re-validate inside its timed
    loop. Any contract violation raises ``ValueError``.
    """
    if blocks.dim() != 2:
        raise ValueError(f"blocks must be 2-D, got shape {tuple(blocks.shape)}")
    rows, n = blocks.shape
    width = n * block_size

    if out is None:
        out_shape = (rows, width)
        out_dtype = "float32"
        out_contiguous = True
    else:
        if out.dim() != 2:
            raise ValueError(f"out must be 2-D, got shape {tuple(out.shape)}")
        out_shape = tuple(out.shape)
        out_dtype = _dtype_name(out)
        out_contiguous = out.is_contiguous()

    contiguous = out_contiguous and all(
        tensor.is_contiguous()
        for tensor in (q, w, k_payload, k_scale, blocks, lens)
    )
    validate_inputs(
        q_shape=tuple(q.shape),
        q_dtype=_dtype_name(q),
        w_shape=tuple(w.shape),
        w_dtype=_dtype_name(w),
        k_shape=tuple(k_payload.shape),
        k_dtype=_dtype_name(k_payload),
        k_scale_shape=tuple(k_scale.shape),
        k_scale_dtype=_dtype_name(k_scale),
        blocks_shape=tuple(blocks.shape),
        blocks_dtype=_dtype_name(blocks),
        lens_shape=tuple(lens.shape),
        lens_dtype=_dtype_name(lens),
        out_shape=out_shape,
        out_dtype=out_dtype,
        contiguous=contiguous,
        request_count=1,
    )
    if out is None:
        out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    validate_devices(
        str(q.device),
        {
            "w": str(w.device),
            "k_payload": str(k_payload.device),
            "k_scale": str(k_scale.device),
            "blocks": str(blocks.device),
            "lens": str(lens.device),
            "out": str(out.device),
        },
    )
    validate_request_length(lc, k_payload.shape[0])
    reason = candidate_fallback_reason(lc, block_size, n, 1)
    if reason is not None:
        raise ValueError(f"candidate path not eligible: {reason}")
    return rows, n, width, out


def candidate_scores_int8(
    q: torch.Tensor,
    w: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    blocks: torch.Tensor,
    lens: torch.Tensor,
    lc: int,
    out: torch.Tensor | None = None,
    *,
    block_size: int = 8,
    bn: int = 64,
    quad_tf32: bool = True,
    num_warps: int = 4,
) -> torch.Tensor:
    """Score only the published candidate columns; returns fp32 [rows, 8n].

    The caller must have applied the eligibility guard; this wrapper rejects an
    ineligible ``lc`` or a malformed operand set with ``ValueError`` so the
    integration can fall back to the deployed path.
    """
    rows, n, width, out = _prepare_candidate_call(
        q, w, k_payload, k_scale, blocks, lens, lc, out, block_size
    )
    if rows == 0 or width == 0:
        return out
    _candidate_kernel[(rows, triton.cdiv(width, bn))](
        q, w, k_payload, k_scale, blocks, lens, out,
        width, n, lc, k_payload.shape[0],
        H=32, D=128, BLOCK=block_size, BN=bn, QUAD_TF32=quad_tf32,
        num_warps=num_warps,
    )
    return out


def make_candidate_launcher(
    q: torch.Tensor,
    w: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    blocks: torch.Tensor,
    lens: torch.Tensor,
    lc: int,
    out: torch.Tensor,
    *,
    block_size: int = 8,
    bn: int = 64,
    quad_tf32: bool = True,
    num_warps: int = 4,
):
    """Validate once and return a zero-argument launch closure.

    This is the benchmark entry point: the timed loop calls the closure, so no
    dtype/shape/device/eligibility validation runs per launch.
    """
    if out is None:
        raise ValueError("make_candidate_launcher needs an explicit out buffer")
    rows, n, width, out = _prepare_candidate_call(
        q, w, k_payload, k_scale, blocks, lens, lc, out, block_size
    )
    if rows == 0 or width == 0:
        return lambda: None
    grid = (rows, triton.cdiv(width, bn))
    kcols = k_payload.shape[0]

    def launch() -> None:
        _candidate_kernel[grid](
            q, w, k_payload, k_scale, blocks, lens, out,
            width, n, lc, kcols,
            H=32, D=128, BLOCK=block_size, BN=bn, QUAD_TF32=quad_tf32,
            num_warps=num_warps,
        )

    return launch
