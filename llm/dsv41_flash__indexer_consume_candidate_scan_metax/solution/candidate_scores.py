#!/usr/bin/env python3
"""Candidate-only int8 score kernel (mcTriton, xcore1004 / C550).

GAP-IDX-01: score only the published candidate columns, replacing the
deployed full-width `int8_mqa_logits` consume pass on the four ratio-1
consumer layers.

Correctness validated on the coordinator's C500 test host (NON-DEPLOY,
2026-12-14): the pinned resident-fold contract passes the frozen envelope on
two eligible rows. Performance is below baseline (BS-9); the C550 deployment
wheel, `E_baseline_oracle`, and the Gate 1 A/B remain pending.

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
Per valid cell: int8 dot (int32, K=128); exact integer ReLU; then the
**pinned C500 resident epilogue** (2026-12-14 route pin,
`route=resident_kv256 block_kv=256`): per lane quad q (0..3) the two fp32
FMA chains p0 over heads (q*4+0, q*4+2, 16+q*4+0, 16+q*4+2) and p1 over
(q*4+1, q*4+3, 16+q*4+1, 16+q*4+3), each converted to TF32 by truncation and
folded with fp32 accumulation. The KV scale is applied AFTER the fold.

The earlier contiguous-quad / RNE model was the pre-pin assumption and did
not match the installed wheel; see `bench/epilogue_contracts.py`.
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
def _tf32_trunc(x):
    """Convert an fp32 value to TF32 by truncating the low 13 mantissa bits.

    The pinned C500 resident/merged bodies truncate the MMA B operand; the
    previous RNE helper did not match the installed wheel.
    """
    b = x.to(tl.int32, bitcast=True)
    sign = b & -2147483648          # 0x80000000
    mag = b & 2147483647            # 0x7FFFFFFF
    mag = mag & -8192               # 0xFFFFE000
    return (sign | mag).to(tl.float32, bitcast=True)


@triton.jit
def _candidate_kernel(
    Q, W, KP, KS, BLOCKS, LENS, OUT,
    width, n_blocks, lc, kcols,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    BN: tl.constexpr, FOLD_EPI: tl.constexpr,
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
    # [BN, H] orientation: the int8 dot is exact, so transposing changes no
    # value, and it lets the head extractor below use reshape/split only.
    acc = tl.dot(k, tl.trans(q), out_dtype=tl.int32)      # [BN, H] int32
    relu = tl.maximum(acc, 0).to(tl.float32)
    if FOLD_EPI:
        # Split the last axis into the 32 [BN] head vectors in
        # head = fragment*16 + quad*4 + i order; no per-head reduction.
        x = tl.reshape(relu, (BN, 2, 4, 2, 2))   # (n, q, i_hi, i_lo)
        lo0, lo1 = tl.split(x)                   # i_lo = 0 / 1
        i0, i2 = tl.split(lo0)                   # i = 0 / 2
        i1, i3 = tl.split(lo1)                   # i = 1 / 3

        a = tl.reshape(i0, (BN, 2, 2, 2))        # (n, q_hi, q_lo)
        a0, a1 = tl.split(a)                     # q_lo = 0 / 1
        i0q0, i0q2 = tl.split(a0)                # (n,)
        i0q1, i0q3 = tl.split(a1)
        i0q0n0, i0q0n1 = tl.split(i0q0)
        i0q1n0, i0q1n1 = tl.split(i0q1)
        i0q2n0, i0q2n1 = tl.split(i0q2)
        i0q3n0, i0q3n1 = tl.split(i0q3)

        a = tl.reshape(i1, (BN, 2, 2, 2))
        a0, a1 = tl.split(a)
        i1q0, i1q2 = tl.split(a0)
        i1q1, i1q3 = tl.split(a1)
        i1q0n0, i1q0n1 = tl.split(i1q0)
        i1q1n0, i1q1n1 = tl.split(i1q1)
        i1q2n0, i1q2n1 = tl.split(i1q2)
        i1q3n0, i1q3n1 = tl.split(i1q3)

        a = tl.reshape(i2, (BN, 2, 2, 2))
        a0, a1 = tl.split(a)
        i2q0, i2q2 = tl.split(a0)
        i2q1, i2q3 = tl.split(a1)
        i2q0n0, i2q0n1 = tl.split(i2q0)
        i2q1n0, i2q1n1 = tl.split(i2q1)
        i2q2n0, i2q2n1 = tl.split(i2q2)
        i2q3n0, i2q3n1 = tl.split(i2q3)

        a = tl.reshape(i3, (BN, 2, 2, 2))
        a0, a1 = tl.split(a)
        i3q0, i3q2 = tl.split(a0)
        i3q1, i3q3 = tl.split(a1)
        i3q0n0, i3q0n1 = tl.split(i3q0)
        i3q1n0, i3q1n1 = tl.split(i3q1)
        i3q2n0, i3q2n1 = tl.split(i3q2)
        i3q3n0, i3q3n1 = tl.split(i3q3)

        zero = tl.zeros((BN,), tl.float32)
        total = zero

        p0 = tl.fma(i0q0n0, tl.load(W + row * H + 0), zero)
        p0 = tl.fma(i2q0n0, tl.load(W + row * H + 2), p0)
        p0 = tl.fma(i0q0n1, tl.load(W + row * H + 16), p0)
        p0 = tl.fma(i2q0n1, tl.load(W + row * H + 18), p0)
        p1 = tl.fma(i1q0n0, tl.load(W + row * H + 1), zero)
        p1 = tl.fma(i3q0n0, tl.load(W + row * H + 3), p1)
        p1 = tl.fma(i1q0n1, tl.load(W + row * H + 17), p1)
        p1 = tl.fma(i3q0n1, tl.load(W + row * H + 19), p1)
        total = total + _tf32_trunc(p0)
        total = total + _tf32_trunc(p1)

        p0 = tl.fma(i0q1n0, tl.load(W + row * H + 4), zero)
        p0 = tl.fma(i2q1n0, tl.load(W + row * H + 6), p0)
        p0 = tl.fma(i0q1n1, tl.load(W + row * H + 20), p0)
        p0 = tl.fma(i2q1n1, tl.load(W + row * H + 22), p0)
        p1 = tl.fma(i1q1n0, tl.load(W + row * H + 5), zero)
        p1 = tl.fma(i3q1n0, tl.load(W + row * H + 7), p1)
        p1 = tl.fma(i1q1n1, tl.load(W + row * H + 21), p1)
        p1 = tl.fma(i3q1n1, tl.load(W + row * H + 23), p1)
        total = total + _tf32_trunc(p0)
        total = total + _tf32_trunc(p1)

        p0 = tl.fma(i0q2n0, tl.load(W + row * H + 8), zero)
        p0 = tl.fma(i2q2n0, tl.load(W + row * H + 10), p0)
        p0 = tl.fma(i0q2n1, tl.load(W + row * H + 24), p0)
        p0 = tl.fma(i2q2n1, tl.load(W + row * H + 26), p0)
        p1 = tl.fma(i1q2n0, tl.load(W + row * H + 9), zero)
        p1 = tl.fma(i3q2n0, tl.load(W + row * H + 11), p1)
        p1 = tl.fma(i1q2n1, tl.load(W + row * H + 25), p1)
        p1 = tl.fma(i3q2n1, tl.load(W + row * H + 27), p1)
        total = total + _tf32_trunc(p0)
        total = total + _tf32_trunc(p1)

        p0 = tl.fma(i0q3n0, tl.load(W + row * H + 12), zero)
        p0 = tl.fma(i2q3n0, tl.load(W + row * H + 14), p0)
        p0 = tl.fma(i0q3n1, tl.load(W + row * H + 28), p0)
        p0 = tl.fma(i2q3n1, tl.load(W + row * H + 30), p0)
        p1 = tl.fma(i1q3n0, tl.load(W + row * H + 13), zero)
        p1 = tl.fma(i3q3n0, tl.load(W + row * H + 15), p1)
        p1 = tl.fma(i1q3n1, tl.load(W + row * H + 29), p1)
        p1 = tl.fma(i3q3n1, tl.load(W + row * H + 31), p1)
        total = total + _tf32_trunc(p0)
        total = total + _tf32_trunc(p1)
    else:
        w = tl.load(W + row * H + h)
        weighted = relu * w[None, :]
        total = tl.sum(weighted, axis=1)                   # plain fp32 sum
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
    fold_epilogue: bool = True,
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
        H=32, D=128, BLOCK=block_size, BN=bn, FOLD_EPI=fold_epilogue,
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
    fold_epilogue: bool = True,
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
            H=32, D=128, BLOCK=block_size, BN=bn, FOLD_EPI=fold_epilogue,
            num_warps=num_warps,
        )

    return launch
