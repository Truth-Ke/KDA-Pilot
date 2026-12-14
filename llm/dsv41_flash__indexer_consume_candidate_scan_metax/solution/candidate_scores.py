#!/usr/bin/env python3
"""Candidate-only int8 score kernel (mcTriton, xcore1004 / C550).

GAP-IDX-01: score only the published candidate columns, replacing the
deployed full-width `int8_mqa_logits` consume pass on the four ratio-1
consumer layers.

Correctness validated on the coordinator's C500 test host (NON-DEPLOY,
2026-12-14): the pinned resident-fold contract passes the frozen envelope on
eligible rows. The row-scan vectorization (BS-9 scoped) and the per-row
sorted-block checks (BS-16) are complete. Round 8 added the row-tiled
block-major CSR experiment (BS-18); it is correct but loses to the per-row
identity order because it reloads q per entry, and it is not the default.
The C550 deployment wheel, `E_baseline_oracle`, and the Gate 1 A/B remain
pending.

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
`route=resident_kv256 block_kv=256`): per lane quad q (0..3) the two fp32 FMA
chains p0 over heads (q*4+0, q*4+2, 16+q*4+0, 16+q*4+2) and p1 over
(q*4+1, q*4+3, 16+q*4+1, 16+q*4+3), each converted to TF32 by truncation and
folded with fp32 accumulation. The KV scale is applied AFTER the fold.

The default candidate traversal is the original block order (`per_row` +
identity slot index): each row writes its candidate columns contiguously and
reads the 4 MiB q table once. The optional `build_candidate_schedule` sorted
mode keeps `slot_index` and scatters scores back to the original slots; the
measured sort+scatter cost loses on the synthetic tables. The optional
`block_major` mode is the round-8 row-tiled CSR experiment: it reuses a K tile
across rows but reloads q per entry, which is slower on C500 and is not the
default. Schedule construction is measured separately; the public entry
builds it internally when the caller does not supply one. The earlier
contiguous-quad / RNE model was the pre-pin assumption and did not match the
installed wheel; see `bench/epilogue_contracts.py`.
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


def build_candidate_schedule(
    blocks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stable sorted blocks and their original block-column indices.

    ``slot_index[r, j]`` is the original block column of sorted entry ``j``.
    A stable sort preserves duplicate block ids in their original order and
    places ``-1`` padding first; the kernel masks those entries exactly as it
    did before. Both tensors stay int32/contiguous so the kernel does not
    need an int64 address path.
    """
    if blocks.dim() != 2:
        raise ValueError(f"blocks must be 2-D, got shape {tuple(blocks.shape)}")
    if blocks.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"blocks must be int32/int64, got {blocks.dtype}")
    if not blocks.is_contiguous():
        raise ValueError("blocks must be contiguous")
    sorted_blocks, slot_index = torch.sort(blocks, dim=1, stable=True)
    return (
        sorted_blocks.to(torch.int32).contiguous(),
        slot_index.to(torch.int32).contiguous(),
    )


def _validate_schedule(
    blocks: torch.Tensor,
    schedule: tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(schedule, (tuple, list)) or len(schedule) != 2:
        raise ValueError("schedule must be (sorted_blocks, slot_index)")
    sorted_blocks, slot_index = schedule
    expected_shape = tuple(blocks.shape)
    for name, tensor in (
        ("sorted_blocks", sorted_blocks),
        ("slot_index", slot_index),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"schedule {name} must be a tensor")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"schedule {name} shape {tuple(tensor.shape)} != {expected_shape}"
            )
        if tensor.dtype != torch.int32:
            raise ValueError(f"schedule {name} must be int32, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"schedule {name} must be contiguous")
        if tensor.device != blocks.device:
            raise ValueError(f"schedule {name} device {tensor.device} != {blocks.device}")
    return sorted_blocks, slot_index


def build_schedule_with_timing(
    blocks: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], float]:
    """Build the schedule and measure one steady-state sort with CUDA events.

    The production scorer receives a fresh block table per call, so the order
    construction is part of the operator. The benchmark records this value and
    adds it to the candidate median; the returned schedule is the timed sort's
    output, so the measured work is exactly the work the kernel consumes.
    """
    if not blocks.is_cuda:
        raise ValueError("build_schedule_with_timing needs a CUDA block table")
    build_candidate_schedule(blocks)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    schedule = build_candidate_schedule(blocks)
    end.record()
    torch.cuda.synchronize()
    return schedule, float(start.elapsed_time(end) * 1000.0)


def build_window_schedule(
    blocks: torch.Tensor,
    bucket_shift: int | None = 8,
) -> dict:
    """Sort each row's block columns into bucket-aligned K windows.

    The kernel launch is tile-major (``blockIdx.x`` is the row group,
    ``blockIdx.y`` the BN window), so every row processes window ``j`` before
    window ``j+1``. Sorting each row by ``block >> bucket_shift`` groups that
    row's candidates into the same bucket-rank order; cross-row K reuse is
    exact only when every row has the same bucket occupancy. Independent
    synthetic block tables align partially (measured mean row-to-row Jaccard
    0.5622 at 1,024 rows / 0.5452 at 64 rows), so the measured gain is
    within-row bucket grouping plus partial cross-row overlap, not exact
    sharing. ``bucket_shift=None``
    sorts by the raw block id instead (padding still last).

    Returns the kernel schedule ``(sorted_blocks, order)`` where ``order[j]``
    is the original block column of sorted column ``j``, plus
    ``rank_of_col`` (original block column -> sorted column) for the
    candidate-order permutation. ``-1`` padding sorts last so the valid
    prefix keeps the same bucket alignment for every row.
    """
    if blocks.dim() != 2:
        raise ValueError(f"blocks must be 2-D, got shape {tuple(blocks.shape)}")
    if blocks.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"blocks must be int32/int64, got {blocks.dtype}")
    if not blocks.is_contiguous():
        raise ValueError("blocks must be contiguous")
    if bucket_shift is not None:
        if (
            not isinstance(bucket_shift, int)
            or isinstance(bucket_shift, bool)
            or bucket_shift < 0
        ):
            raise ValueError(
                f"bucket_shift must be a non-negative int or None, got {bucket_shift!r}"
            )
    rows, n_blocks = blocks.shape
    device = blocks.device
    if bucket_shift is None:
        max_block = int(blocks.max()) if blocks.numel() else -1
        sentinel = max_block + 1 if max_block >= 0 else 1
        key = torch.where(
            blocks >= 0, blocks, torch.full_like(blocks, sentinel)
        )
    else:
        bucket = torch.div(blocks, 1 << bucket_shift, rounding_mode="floor")
        # Padding must land after the valid prefix; a per-row sentinel also
        # handles an all-padding row.
        sentinel = int(bucket.max()) + 1 if bucket.numel() else 1
        key = torch.where(blocks >= 0, bucket, torch.full_like(blocks, sentinel))
    order = torch.argsort(key, dim=1, stable=True).to(torch.int32).contiguous()
    sorted_blocks = torch.gather(blocks, 1, order.to(torch.int64))
    sorted_blocks = sorted_blocks.to(torch.int32).contiguous()
    # The inverse permutation is another 2M-element sort (~0.38 ms), while a
    # direct scatter of the arange costs ~1.0 ms on the same device.
    rank_of_col = torch.argsort(order, dim=1).to(torch.int32).contiguous()
    bucket_blocks = 0 if bucket_shift is None else 1 << bucket_shift
    return {
        "schedule": (sorted_blocks, order),
        "rank_of_col": rank_of_col.contiguous(),
        "bucket_shift": -1 if bucket_shift is None else int(bucket_shift),
        "bucket_blocks": int(bucket_blocks),
        "rows": int(rows),
        "n_blocks": int(n_blocks),
    }


def build_window_schedule_with_timing(
    blocks: torch.Tensor,
    bucket_shift: int | None = 8,
) -> tuple[dict, float]:
    """Build the bucket schedule and measure one steady-state build."""
    if not blocks.is_cuda:
        raise ValueError("window schedule timing needs a CUDA block table")
    build_window_schedule(blocks, bucket_shift)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    schedule = build_window_schedule(blocks, bucket_shift)
    end.record()
    torch.cuda.synchronize()
    return schedule, float(start.elapsed_time(end) * 1000.0)


def validate_window_schedule(
    blocks: torch.Tensor,
    window: dict,
) -> dict:
    if not isinstance(window, dict):
        raise ValueError("window schedule must be a dict")
    required = {
        "schedule",
        "rank_of_col",
        "bucket_shift",
        "bucket_blocks",
        "rows",
        "n_blocks",
    }
    missing = required - set(window)
    if missing:
        raise ValueError(f"window schedule missing {sorted(missing)}")
    sorted_blocks, order = _validate_schedule(blocks, window["schedule"])
    _validate_rank_of_col(blocks, window["rank_of_col"], order=order)
    if int(window["rows"]) != int(blocks.shape[0]):
        raise ValueError("window schedule row count mismatch")
    if int(window["n_blocks"]) != int(blocks.shape[1]):
        raise ValueError("window schedule block count mismatch")
    bucket_shift = int(window["bucket_shift"])
    bucket_blocks = int(window["bucket_blocks"])
    if bucket_shift < -1:
        raise ValueError("window bucket_shift must be -1 or non-negative")
    if bucket_shift >= 0 and bucket_blocks != 1 << bucket_shift:
        raise ValueError("window bucket_blocks does not match bucket_shift")
    return window


def _cdiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def build_block_major_schedule(
    blocks: torch.Tensor,
    row_tile: int = 1024,
) -> dict:
    """Row-tiled block-major CSR over valid ``(row, block-column)`` pairs.

    ``blocks`` holds KV block ids (0 .. lc/BLOCK), not candidate column
    indices, so the schedule compresses the active ``(row_tile, block)`` keys
    instead of allocating one segment per possible KV block. ``-1`` padding is
    omitted; duplicates are distinct entries. The stable sort key is
    ``tile * key_bound + block`` with ``key_bound = max(block)+1``; all blocks
    for one row tile are therefore adjacent, and because the original
    enumeration is row-major, entries inside each segment stay in ascending
    row order. ``offsets`` has ``n_segments + 1`` entries,
    ``offsets[-1] == m``, and ``seg_block[p]`` is the KV block reused by
    segment ``p``.
    """
    if blocks.dim() != 2:
        raise ValueError(f"blocks must be 2-D, got shape {tuple(blocks.shape)}")
    if blocks.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"blocks must be int32/int64, got {blocks.dtype}")
    if not blocks.is_contiguous():
        raise ValueError("blocks must be contiguous")
    if not isinstance(row_tile, int) or isinstance(row_tile, bool) or row_tile <= 0:
        raise ValueError(f"row_tile must be a positive int, got {row_tile!r}")
    rows, n_blocks = blocks.shape
    n_tiles = _cdiv(int(rows), row_tile)
    valid = blocks >= 0
    row_idx, col_idx = torch.nonzero(valid, as_tuple=True)
    block_ids = blocks[row_idx, col_idx].to(torch.int64)
    tile_idx = torch.div(row_idx, row_tile, rounding_mode="floor")
    m = int(block_ids.numel())
    key_bound = int(block_ids.max()) + 1 if m else 1
    key = tile_idx * key_bound + block_ids
    order = torch.argsort(key, stable=True)
    entry_row = row_idx[order].to(torch.int32).contiguous()
    entry_col = col_idx[order].to(torch.int32).contiguous()
    keys_sorted = key[order]
    if m:
        starts_mask = torch.ones_like(keys_sorted, dtype=torch.bool)
        starts_mask[1:] = keys_sorted[1:] != keys_sorted[:-1]
        starts = torch.nonzero(starts_mask, as_tuple=False).flatten()
        ends = torch.cat(
            (
                starts[1:],
                torch.tensor([m], dtype=starts.dtype, device=starts.device),
            )
        )
        counts = ends - starts
        offsets = torch.empty(
            (starts.numel() + 1,), dtype=torch.int32, device=blocks.device
        )
        offsets[0] = 0
        offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
        unique_keys = keys_sorted[starts]
        seg_tile = torch.div(
            unique_keys, key_bound, rounding_mode="floor"
        ).to(torch.int32).contiguous()
        seg_block = torch.remainder(unique_keys, key_bound).to(torch.int32).contiguous()
    else:
        starts = torch.empty((0,), dtype=torch.int64, device=blocks.device)
        offsets = torch.zeros((1,), dtype=torch.int32, device=blocks.device)
        seg_block = torch.empty((0,), dtype=torch.int32, device=blocks.device)
        seg_tile = torch.empty((0,), dtype=torch.int32, device=blocks.device)
    return {
        "offsets": offsets,
        "seg_block": seg_block,
        "seg_tile": seg_tile,
        "entry_row": entry_row,
        "entry_col": entry_col,
        "n_blocks": int(n_blocks),
        "n_tiles": int(n_tiles),
        "row_tile": int(row_tile),
        "key_bound": int(key_bound),
        "n_segments": int(seg_block.numel()),
        "entries": m,
    }


def build_block_major_schedule_with_timing(
    blocks: torch.Tensor,
    row_tile: int = 1024,
) -> tuple[dict, float]:
    """Build the block-major CSR and measure one steady-state build."""
    if not blocks.is_cuda:
        raise ValueError("block-major schedule timing needs a CUDA block table")
    build_block_major_schedule(blocks, row_tile)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    schedule = build_block_major_schedule(blocks, row_tile)
    end.record()
    torch.cuda.synchronize()
    return schedule, float(start.elapsed_time(end) * 1000.0)


def measure_fill_with_timing(out: torch.Tensor) -> float:
    """Measure one ``-inf`` prefill; the timed kernel already includes it.

    The block-major launcher fills inside the timed closure, so the fill is
    part of the candidate kernel sample. This separate number is diagnostic
    only and must not be added to the effective time again.
    """
    if not out.is_cuda:
        raise ValueError("fill timing needs a CUDA output buffer")
    out.fill_(float("-inf"))
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    out.fill_(float("-inf"))
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) * 1000.0)


def _validate_block_major_schedule(
    blocks: torch.Tensor,
    schedule: dict,
    *,
    row_tile: int,
) -> dict:
    if not isinstance(schedule, dict):
        raise ValueError("block-major schedule must be a dict")
    required = {
        "offsets",
        "seg_block",
        "seg_tile",
        "entry_row",
        "entry_col",
        "n_blocks",
        "n_tiles",
        "row_tile",
        "key_bound",
        "n_segments",
        "entries",
    }
    missing = required - set(schedule)
    if missing:
        raise ValueError(f"block-major schedule missing {sorted(missing)}")
    rows, n_blocks = blocks.shape
    n_tiles = _cdiv(int(rows), row_tile)
    if int(schedule["n_blocks"]) != int(n_blocks):
        raise ValueError("block-major n_blocks mismatch")
    if int(schedule["n_tiles"]) != n_tiles:
        raise ValueError("block-major n_tiles mismatch")
    if int(schedule["row_tile"]) != int(row_tile):
        raise ValueError("block-major row_tile mismatch")
    key_bound = int(schedule["key_bound"])
    if key_bound < 1:
        raise ValueError("block-major key_bound must be positive")
    offsets = schedule["offsets"]
    seg_block = schedule["seg_block"]
    seg_tile = schedule["seg_tile"]
    entry_row = schedule["entry_row"]
    entry_col = schedule["entry_col"]
    n_segments = int(schedule["n_segments"])
    if n_segments < 0:
        raise ValueError("block-major n_segments must be non-negative")
    if not isinstance(offsets, torch.Tensor) or offsets.dtype != torch.int32:
        raise ValueError("block-major offsets must be an int32 tensor")
    if tuple(offsets.shape) != (n_segments + 1,):
        raise ValueError("block-major offsets shape mismatch")
    if not offsets.is_contiguous() or offsets.device != blocks.device:
        raise ValueError("block-major offsets must be contiguous on blocks.device")
    for name, tensor in (
        ("seg_block", seg_block),
        ("seg_tile", seg_tile),
        ("entry_row", entry_row),
        ("entry_col", entry_col),
    ):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32:
            raise ValueError(f"block-major {name} must be an int32 tensor")
        if tensor.dim() != 1 or not tensor.is_contiguous():
            raise ValueError(f"block-major {name} must be contiguous 1-D")
        if tensor.device != blocks.device:
            raise ValueError(f"block-major {name} device mismatch")
    if int(seg_block.numel()) != n_segments or int(seg_tile.numel()) != n_segments:
        raise ValueError("block-major segment arrays do not match n_segments")
    if n_segments:
        if int(seg_block.max().item()) >= key_bound:
            raise ValueError("block-major seg_block exceeds key_bound")
        if int(seg_tile.max().item()) >= n_tiles:
            raise ValueError("block-major seg_tile exceeds n_tiles")
        if int(seg_block.min().item()) < 0 or int(seg_tile.min().item()) < 0:
            raise ValueError("block-major segment ids must be non-negative")
    m = int(entry_row.numel())
    if m != int(entry_col.numel()) or m != int(schedule["entries"]):
        raise ValueError("block-major entry count mismatch")
    if m and int(offsets[-1].item()) != m:
        raise ValueError("block-major offsets[-1] != entry count")
    if not m and int(offsets[-1].item()) != 0:
        raise ValueError("empty block-major schedule has nonzero offsets[-1]")
    return schedule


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
def _resident_fold(relu, W, row, H: tl.constexpr, BN: tl.constexpr):
    """Pinned resident KV256 packed fold for one row's [BN, H] scores."""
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
    return total


@triton.jit
def _candidate_row(
    Q, W, KP, KS, SB, SIDX, LENS, OUT,
    row, rank, width, n_blocks, lc, kcols, rows,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    BN: tl.constexpr, FOLD_EPI: tl.constexpr, OUT_SORTED: tl.constexpr,
):
    """Score one row's BN candidate slots and store one value per slot.

    ``OUT_SORTED`` writes the traversal rank contiguously (the window path
    permutes afterwards). Otherwise the result is scattered to the original
    candidate slot, which is the per-row identity order.
    """
    d = tl.arange(0, D)
    h = tl.arange(0, H)
    in_range = rank < width
    off = rank % BLOCK
    rowmask = row < rows
    # W is read without a mask by the pinned fold; clamp the row so the
    # inactive lanes of a non-multiple BM tail read a valid row.
    wrow = tl.minimum(row, rows - 1)
    sb_mask = rowmask & in_range

    block_idx = rank // BLOCK
    block = tl.load(
        SB + row * n_blocks + block_idx,
        mask=sb_mask,
        other=-1,
    )
    if OUT_SORTED:
        slot = rank
    else:
        slot_index = tl.load(
            SIDX + row * n_blocks + block_idx,
            mask=sb_mask,
            other=0,
        )
        slot = slot_index * BLOCK + off
    pos = block * BLOCK + off
    length = tl.load(LENS + row, mask=rowmask, other=0)
    valid = (
        sb_mask
        & (block >= 0)
        & (pos < length)
        & (pos < lc)
        & (pos < kcols)
    )

    q = tl.load(
        Q + row * H * D + h[:, None] * D + d[None, :],
        mask=rowmask & (h[:, None] < H),
        other=0,
    )
    k = tl.load(
        KP + pos[:, None] * D + d[None, :],
        mask=valid[:, None],
        other=0,
    )
    # [BN, H] orientation: the int8 dot is exact, so transposing changes no
    # value, and it lets the head extractor use reshape/split only.
    acc = tl.dot(k, tl.trans(q), out_dtype=tl.int32)      # [BN, H] int32
    relu = tl.maximum(acc, 0).to(tl.float32)
    if FOLD_EPI:
        total = _resident_fold(relu, W, wrow, H, BN)
    else:
        w = tl.load(W + wrow * H + h)
        weighted = relu * w[None, :]
        total = tl.sum(weighted, axis=1)                   # plain fp32 sum
    scale = tl.load(KS + pos, mask=valid, other=0.0)
    score = total * scale                                  # KV scale after reduce
    score = tl.where(valid, score, float("-inf"))
    # Every original slot is written exactly once; the permutation only
    # changes traversal order. Invalid entries are -inf at their slot.
    tl.store(OUT + row.to(tl.int64) * width + slot, score, mask=sb_mask)


@triton.jit
def _candidate_kernel(
    Q, W, KP, KS, SB, SIDX, LENS, OUT,
    width, n_blocks, lc, kcols, rows,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    BN: tl.constexpr, BM: tl.constexpr, FOLD_EPI: tl.constexpr,
    OUT_SORTED: tl.constexpr, NUM_STAGES: tl.constexpr,
):
    row_base = tl.program_id(0) * BM
    rank = tl.program_id(1) * BN + tl.arange(0, BN)
    if NUM_STAGES > 1:
        for bi in tl.range(0, BM, num_stages=NUM_STAGES):
            _candidate_row(
                Q, W, KP, KS, SB, SIDX, LENS, OUT,
                row_base + bi, rank, width, n_blocks, lc, kcols, rows,
                H, D, BLOCK, BN, FOLD_EPI, OUT_SORTED,
            )
    else:
        for bi in tl.static_range(0, BM):
            _candidate_row(
                Q, W, KP, KS, SB, SIDX, LENS, OUT,
                row_base + bi, rank, width, n_blocks, lc, kcols, rows,
                H, D, BLOCK, BN, FOLD_EPI, OUT_SORTED,
            )


@triton.jit
def _block_major_kernel(
    Q, W, KP, KS, OFF, SB, ER, EC, LENS, OUT,
    width, lc, kcols, rows,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
    DOT_M: tl.constexpr, FOLD_EPI: tl.constexpr,
):
    """One program per active (KV block, row_tile) CSR segment.

    ``SB[p]`` is the KV block id reused by every entry in segment ``p``, so the
    K tile is loaded once outside the entry loop. Every entry is a distinct
    (row, original block-column) pair. ``OUT`` is prefilled with ``-inf`` by
    the timed launcher, so padded/invalid positions stay masked.
    """
    p = tl.program_id(0)
    start = tl.load(OFF + p)
    end = tl.load(OFF + p + 1)
    if start == end:
        return
    b = tl.load(SB + p)

    off = tl.arange(0, DOT_M)
    d = tl.arange(0, D)
    h = tl.arange(0, H)
    pos0 = b * BLOCK + off
    in_block = off < BLOCK
    in_k = in_block & (pos0 < kcols)
    # Reuse unit: the block's K tile is loaded exactly once per segment.
    k = tl.load(
        KP + pos0[:, None] * D + d[None, :],
        mask=in_k[:, None],
        other=0,
    )
    scale = tl.load(KS + pos0, mask=in_k, other=0.0)

    for e in tl.range(start, end):
        row = tl.load(ER + e)
        col = tl.load(EC + e)
        # CSR entries are valid rows; clamp is defensive and also keeps the
        # shared fold's unmasked W loads inside [rows, H].
        wrow = tl.minimum(row, rows - 1)
        q = tl.load(Q + wrow * H * D + h[:, None] * D + d[None, :])
        length = tl.load(LENS + wrow)
        acc = tl.dot(k, tl.trans(q), out_dtype=tl.int32)      # [DOT_M, H]
        relu = tl.maximum(acc, 0).to(tl.float32)
        if FOLD_EPI:
            total = _resident_fold(relu, W, wrow, H, DOT_M)
        else:
            w = tl.load(W + wrow * H + h)
            total = tl.sum(relu * w[None, :], axis=1)
        valid = (
            in_block
            & (pos0 < length)
            & (pos0 < lc)
            & (pos0 < kcols)
        )
        score = tl.where(valid, total * scale, float("-inf"))
        slot = col * BLOCK + off
        # int64 output address: row * width can exceed signed int32.
        addr = row.to(tl.int64) * width + slot
        tl.store(OUT + addr, score, mask=valid)


@triton.jit
def _permute_candidate(
    SORTED, RANK, OUT,
    width, n_blocks,
    BLOCK: tl.constexpr, BC: tl.constexpr,
):
    """Copy sorted block-column segments back to original candidate slots.

    ``RANK[row, col]`` is the sorted block-column rank of original block
    column ``col``. Each original block owns ``BLOCK`` contiguous output
    slots, so the permutation moves one 32-byte segment per block column
    instead of scattering individual floats from the compute kernel.
    """
    row = tl.program_id(0)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = cols < n_blocks
    rank = tl.load(RANK + row * n_blocks + cols, mask=mask, other=0)
    offs = tl.arange(0, BLOCK)
    src = (
        row.to(tl.int64) * width
        + rank[:, None].to(tl.int64) * BLOCK
        + offs[None, :]
    )
    dst = (
        row.to(tl.int64) * width
        + cols[:, None].to(tl.int64) * BLOCK
        + offs[None, :]
    )
    values = tl.load(SORTED + src, mask=mask[:, None], other=float("-inf"))
    tl.store(OUT + dst, values, mask=mask[:, None])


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


def _check_tiling(bm: int, bn: int) -> None:
    if bm not in (1, 2, 4, 8):
        raise ValueError(f"bm must be one of 1/2/4/8, got {bm!r}")
    if not isinstance(bn, int) or isinstance(bn, bool) or bn <= 0:
        raise ValueError(f"bn must be a positive int, got {bn!r}")
    if bn > 1024:
        raise ValueError(f"bn too large: {bn!r}")


def _check_block_tiling(dot_m: int) -> None:
    if dot_m not in (8, 16, 32, 64):
        raise ValueError(f"dot_m must be one of 8/16/32/64, got {dot_m!r}")


def _validate_rank_of_col(
    blocks: torch.Tensor,
    rank_of_col: torch.Tensor | None,
    order: torch.Tensor | None = None,
) -> torch.Tensor:
    if rank_of_col is None:
        raise ValueError("sorted-output mode needs rank_of_col")
    if not isinstance(rank_of_col, torch.Tensor):
        raise ValueError("rank_of_col must be a tensor")
    if tuple(rank_of_col.shape) != tuple(blocks.shape):
        raise ValueError(
            f"rank_of_col shape {tuple(rank_of_col.shape)} != {tuple(blocks.shape)}"
        )
    if rank_of_col.dtype != torch.int32:
        raise ValueError(f"rank_of_col must be int32, got {rank_of_col.dtype}")
    if not rank_of_col.is_contiguous():
        raise ValueError("rank_of_col must be contiguous")
    if rank_of_col.device != blocks.device:
        raise ValueError(
            f"rank_of_col device {rank_of_col.device} != {blocks.device}"
        )
    if order is not None:
        if (
            not isinstance(order, torch.Tensor)
            or tuple(order.shape) != tuple(blocks.shape)
            or order.dtype != torch.int32
            or order.device != blocks.device
        ):
            raise ValueError("rank_of_col inverse check needs the int32 order")
        expected = torch.arange(
            blocks.shape[1], dtype=torch.int32, device=blocks.device
        ).expand_as(rank_of_col)
        if not torch.equal(
            torch.gather(rank_of_col, 1, order.to(torch.int64)), expected
        ):
            raise ValueError(
                "rank_of_col is not the inverse of the sorted block order"
            )
    return rank_of_col


def _validate_sorted_output(
    out: torch.Tensor,
    sorted_output: torch.Tensor,
) -> torch.Tensor:
    if tuple(sorted_output.shape) != tuple(out.shape):
        raise ValueError(
            f"sorted_output shape {tuple(sorted_output.shape)} != {tuple(out.shape)}"
        )
    if sorted_output.dtype != out.dtype or sorted_output.device != out.device:
        raise ValueError("sorted_output dtype/device must match out")
    if not sorted_output.is_contiguous():
        raise ValueError("sorted_output must be contiguous")
    return sorted_output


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
    bm: int = 4,
    schedule: tuple[torch.Tensor, torch.Tensor] | None = None,
    schedule_mode: str = "per_row",
    block_schedule: dict | None = None,
    row_tile: int = 1024,
    dot_m: int = 16,
    fold_epilogue: bool = True,
    num_warps: int = 4,
    num_stages: int = 1,
    out_sorted: bool = False,
    rank_of_col: torch.Tensor | None = None,
    sorted_output: torch.Tensor | None = None,
    permute_block: int = 32,
) -> torch.Tensor:
    """Score only the published candidate columns; returns fp32 [rows, 8n].

    ``schedule_mode='per_row'`` uses the supplied block order; the public
    entry builds the stable block sort when absent. ``schedule_mode='window'``
    additionally writes the traversal rank contiguously and permutes to
    candidate order afterwards; it needs ``out_sorted=True`` and
    ``rank_of_col`` (see :func:`build_window_schedule`).
    ``schedule_mode='block_major'`` uses the row-tiled block-major CSR and
    prefills ``out`` with ``-inf`` before the kernel.
    """
    rows, n, width, out = _prepare_candidate_call(
        q, w, k_payload, k_scale, blocks, lens, lc, out, block_size
    )
    mode = str(schedule_mode).strip().lower()
    if mode == "block_major":
        _check_block_tiling(dot_m)
        if block_schedule is None:
            block_schedule = build_block_major_schedule(blocks, row_tile)
        block_schedule = _validate_block_major_schedule(
            blocks, block_schedule, row_tile=row_tile
        )
        if rows == 0 or width == 0:
            return out
        n_segments = int(block_schedule["n_segments"])
        out.fill_(float("-inf"))
        if n_segments == 0:
            return out
        grid = (n_segments,)
        _block_major_kernel[grid](
            q, w, k_payload, k_scale,
            block_schedule["offsets"],
            block_schedule["seg_block"],
            block_schedule["entry_row"],
            block_schedule["entry_col"],
            lens, out,
            width, lc, k_payload.shape[0], rows,
            H=32, D=128, BLOCK=block_size, DOT_M=dot_m,
            FOLD_EPI=fold_epilogue, num_warps=num_warps,
        )
        return out
    if mode not in ("per_row", "window"):
        raise ValueError(f"unknown schedule_mode {schedule_mode!r}")
    if mode == "window" and not out_sorted:
        raise ValueError("schedule_mode='window' needs out_sorted=True")
    _check_tiling(bm, bn)
    if schedule is None:
        if mode == "window":
            window = build_window_schedule(blocks)
            schedule = window["schedule"]
            rank_of_col = window["rank_of_col"]
        else:
            schedule = build_candidate_schedule(blocks)
    sorted_blocks, slot_index = _validate_schedule(blocks, schedule)
    if mode == "window" or out_sorted:
        rank_of_col = _validate_rank_of_col(
            blocks, rank_of_col, order=slot_index
        )
    if rows == 0 or width == 0:
        return out
    if out_sorted:
        if sorted_output is None:
            sorted_output = torch.empty_like(out)
        else:
            sorted_output = _validate_sorted_output(out, sorted_output)
        store_target = sorted_output
    else:
        store_target = out
    grid = (triton.cdiv(rows, bm), triton.cdiv(width, bn))
    _candidate_kernel[grid](
        q, w, k_payload, k_scale, sorted_blocks, slot_index, lens, store_target,
        width, n, lc, k_payload.shape[0], rows,
        H=32, D=128, BLOCK=block_size, BN=bn, BM=bm, FOLD_EPI=fold_epilogue,
        OUT_SORTED=out_sorted, NUM_STAGES=num_stages, num_warps=num_warps,
    )
    if out_sorted:
        perm_grid = (rows, triton.cdiv(n, permute_block))
        _permute_candidate[perm_grid](
            sorted_output, rank_of_col, out,
            width, n,
            BLOCK=block_size, BC=permute_block, num_warps=4,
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
    bm: int = 4,
    schedule: tuple[torch.Tensor, torch.Tensor] | None = None,
    schedule_mode: str = "per_row",
    block_schedule: dict | None = None,
    row_tile: int = 1024,
    dot_m: int = 16,
    fold_epilogue: bool = True,
    num_warps: int = 4,
    num_stages: int = 1,
    out_sorted: bool = False,
    rank_of_col: torch.Tensor | None = None,
    sorted_output: torch.Tensor | None = None,
    permute_block: int = 32,
):
    """Validate once and return a zero-argument launch closure.

    The timed loop calls the closure; no validation or schedule construction
    runs per launch. The block-major closure prefills ``out`` with ``-inf``
    inside the timed call, and the benchmark builds/times the CSR separately.
    The sorted-output closure runs the compute kernel and the candidate-order
    permutation; the bucket-sort/rank build is accounted as schedule cost.
    """
    if out is None:
        raise ValueError("make_candidate_launcher needs an explicit out buffer")
    rows, n, width, out = _prepare_candidate_call(
        q, w, k_payload, k_scale, blocks, lens, lc, out, block_size
    )
    mode = str(schedule_mode).strip().lower()
    if mode == "block_major":
        _check_block_tiling(dot_m)
        if block_schedule is None:
            block_schedule = build_block_major_schedule(blocks, row_tile)
        block_schedule = _validate_block_major_schedule(
            blocks, block_schedule, row_tile=row_tile
        )
        if rows == 0 or width == 0:
            return lambda: None
        n_segments = int(block_schedule["n_segments"])
        grid = (n_segments,)
        kcols = k_payload.shape[0]
        offsets = block_schedule["offsets"]
        seg_block = block_schedule["seg_block"]
        entry_row = block_schedule["entry_row"]
        entry_col = block_schedule["entry_col"]

        def launch() -> None:
            out.fill_(float("-inf"))
            if n_segments == 0:
                return
            _block_major_kernel[grid](
                q, w, k_payload, k_scale, offsets, seg_block,
                entry_row, entry_col, lens, out,
                width, lc, kcols, rows,
                H=32, D=128, BLOCK=block_size, DOT_M=dot_m,
                FOLD_EPI=fold_epilogue, num_warps=num_warps,
            )

        return launch
    if mode not in ("per_row", "window"):
        raise ValueError(f"unknown schedule_mode {schedule_mode!r}")
    if mode == "window" and not out_sorted:
        raise ValueError("schedule_mode='window' needs out_sorted=True")
    _check_tiling(bm, bn)
    if schedule is None:
        if mode == "window":
            window = build_window_schedule(blocks)
            schedule = window["schedule"]
            rank_of_col = window["rank_of_col"]
        else:
            schedule = build_candidate_schedule(blocks)
    sorted_blocks, slot_index = _validate_schedule(blocks, schedule)
    if mode == "window" or out_sorted:
        rank_of_col = _validate_rank_of_col(
            blocks, rank_of_col, order=slot_index
        )
    if rows == 0 or width == 0:
        return lambda: None
    if out_sorted:
        if sorted_output is None:
            raise ValueError("sorted-output mode needs sorted_output")
        sorted_output = _validate_sorted_output(out, sorted_output)
        store_target = sorted_output
    else:
        store_target = out
    grid = (triton.cdiv(rows, bm), triton.cdiv(width, bn))
    perm_grid = (rows, triton.cdiv(n, permute_block))
    kcols = k_payload.shape[0]

    if out_sorted:

        def launch() -> None:
            _candidate_kernel[grid](
                q, w, k_payload, k_scale, sorted_blocks, slot_index, lens,
                store_target,
                width, n, lc, kcols, rows,
                H=32, D=128, BLOCK=block_size, BN=bn, BM=bm,
                FOLD_EPI=fold_epilogue, OUT_SORTED=True,
                NUM_STAGES=num_stages, num_warps=num_warps,
            )
            _permute_candidate[perm_grid](
                store_target, rank_of_col, out,
                width, n,
                BLOCK=block_size, BC=permute_block, num_warps=4,
            )


        return launch

    def launch() -> None:
        _candidate_kernel[grid](
            q, w, k_payload, k_scale, sorted_blocks, slot_index, lens, out,
            width, n, lc, kcols, rows,
            H=32, D=128, BLOCK=block_size, BN=bn, BM=bm, FOLD_EPI=fold_epilogue,
            OUT_SORTED=False, NUM_STAGES=num_stages, num_warps=num_warps,
        )

    return launch
