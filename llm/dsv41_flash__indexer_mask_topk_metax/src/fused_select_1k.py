"""5->1 fused decode candidate-block selection: one pure-Triton kernel.

Replaces the source-side block-selection chain (block maxima + torch mbtopk
block top-k + publish keep scatter, 3 launches) with one program per row that
recomputes the row's block keys from the score row in each streaming pass:

  * pass 0..3: 256-bin `tl.histogram` + reverse cumsum pivot, one 8-bit radix
    level per pass (nv `_radix_select_candidate_ids`);
  * pass 4: emit ids and the keep mask.

No scratch buffer is allocated (the two-kernel prototype needed a
`[rows, ceil(width/8)]` keys array, 30 MB at the production captured width);
memory use is the caller's ids + keep outputs only.  Reads are length-bounded
(`cols < lens`), so the captured 1M width is never scanned.

Contract (same as `candidate_blocks.select_candidate_block_mask`):
  * ids int32 [rows, min(topk_blocks, nblocks)], unordered, -1 past the
    finite picks; the block holding position lens-1 is always kept
    (maxima forced to +inf);
  * keep bool [rows, nblocks] true exactly for the picked finite blocks over
    the row's valid prefix (blocks < ceil(lens/8); the deployed consumer
    bounds every read by lens);
  * NaN blocks occupy a slot ranked above +inf but emit -1 and never set
    keep (`nan_slots=True`, the deployed torch behavior); `nan_slots=False`
    is nv's drop behavior.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ordered_candidate_keys(maxima, valid, has_nan, KEY_BITS: tl.constexpr):
    bits = maxima.to(tl.uint32, bitcast=True)
    ordered = tl.where(bits & 0x80000000 != 0, ~bits, bits | 0x80000000)
    ordered = tl.where(has_nan, 0xFFFFFFFF, tl.where(valid, ordered, 0))
    return ordered >> (32 - KEY_BITS)


@triton.jit
def _block_keys_chunk(
    SCORES,
    row,
    length,
    base,
    WIDTH,
    SCORE_ROW,
    BLOCK_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
    KEY_BITS: tl.constexpr,
):
    """Ordered keys for a chunk of blocks of one row (length-bounded reads)."""
    i = base + tl.arange(0, CHUNK)
    cols = i[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    values = tl.load(
        SCORES + row * SCORE_ROW + cols,
        mask=(cols < WIDTH) & (cols < length),
        other=-float("inf"),
    )
    maxima = tl.max(values, axis=1)
    has_nan = tl.max((values != values).to(tl.int32), axis=1) != 0
    is_newest = (length > 0) & (i == (length - 1) // BLOCK_SIZE)
    maxima = tl.where(is_newest, float("inf"), maxima)
    has_nan &= ~is_newest
    keys = _ordered_candidate_keys(
        maxima,
        (maxima > -float("inf")) & ~has_nan,
        has_nan,
        KEY_BITS,
    )
    return i, keys


@triton.jit(do_not_specialize=["WIDTH", "SCORE_ROW", "KEEP_ROW"])
def _fused_select_1k_kernel(
    SCORES,
    LENS,
    OUT,
    KEEP,
    WIDTH,
    SCORE_ROW,
    KEEP_ROW,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    KEY_BITS: tl.constexpr,
    NAN_SLOTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(LENS + row)
    nb = (length + BLOCK_SIZE - 1) // BLOCK_SIZE
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    # A row has at most nb keys; k > nb must select all of them and -1-fill
    # the rest.  Clamping keeps the pivot solvable when there is no Kth key.
    rank = tl.minimum(K, nb)
    all_ones = (1 << KEY_BITS) - 1
    for shift in tl.static_range(KEY_BITS - 8, -1, -8):
        hist = tl.zeros((256,), dtype=tl.int32)
        for base in range(0, nb, CHUNK):
            _, keys = _block_keys_chunk(
                SCORES, row, length, base, WIDTH, SCORE_ROW,
                BLOCK_SIZE, CHUNK, KEY_BITS,
            )
            active = (keys >> shift >> 8) == (prefix >> shift >> 8)
            hist += tl.histogram(
                ((keys >> shift) & 255).to(tl.int32), 256, mask=active)
        above = tl.cumsum(hist, axis=0, reverse=True) - hist
        bucket = tl.max(tl.where(above + hist >= rank, bins, -1), axis=0)
        rank -= tl.sum(tl.where(bins == bucket, above, 0), axis=0)
        prefix |= bucket.to(tl.uint32) << shift
    count_so_far = tl.zeros((), dtype=tl.int32)
    equal_so_far = tl.zeros((), dtype=tl.int32)
    for base in range(0, nb, CHUNK):
        i, keys = _block_keys_chunk(
            SCORES, row, length, base, WIDTH, SCORE_ROW,
            BLOCK_SIZE, CHUNK, KEY_BITS,
        )
        equal = keys == prefix
        equal_rank = equal_so_far + tl.cumsum(equal.to(tl.int32), axis=0)
        keep = (keys > prefix) | (equal & (equal_rank <= rank))
        is_nan_key = keys == all_ones
        if NAN_SLOTS:
            picked = keep & (keys != 0)
        else:
            picked = keep & (keys != 0) & ~is_nan_key
        finite = picked & ~is_nan_key
        selected = tl.where(is_nan_key, -1, i).to(tl.int32)
        count = tl.cumsum(picked.to(tl.int32), axis=0)
        tl.store(OUT + row * K + count_so_far + count - 1, selected, picked)
        # Every valid block is written exactly once (0 or 1); the tail past
        # nb is never read by the consumer and stays untouched.
        tl.store(KEEP + row * KEEP_ROW + i, finite, i < nb)
        count_so_far += tl.sum(picked.to(tl.int32), axis=0)
        equal_so_far += tl.sum(equal.to(tl.int32), axis=0)
    slots = tl.arange(0, K)
    tl.store(OUT + row * K + slots, -1, slots >= count_so_far)


def fused_select_candidate_block_mask_1k(
    scores: torch.Tensor,
    lens: torch.Tensor,
    topk_blocks: int = 2048,
    block_size: int = 8,
    *,
    chunk: int = 1024,
    num_warps: int = 16,
    nan_slots: bool = True,
):
    """Drop-in for ``select_candidate_block_mask`` with one kernel launch.

    Returns ``(ids int32 [rows, min(topk_blocks, nblocks)], keep bool
    [rows, nblocks])``.  ``scores`` must be fp32 with unit column stride;
    ``lens`` int32/int64 per row.  Any lens is handled (the kernel loops over
    the row's own blocks), so the caller does not need a max-lens sync.
    """
    assert scores.ndim == 2 and scores.stride(1) == 1
    assert scores.dtype == torch.float32
    assert lens.shape[0] == scores.shape[0] and lens.dtype in (
        torch.int32, torch.int64)
    rows, width = scores.shape
    nblocks = triton.cdiv(width, block_size)
    k = min(topk_blocks, nblocks)
    lens32 = lens.reshape(-1).to(torch.int32)
    ids = torch.empty((rows, k), dtype=torch.int32, device=scores.device)
    keep = torch.empty((rows, nblocks), dtype=torch.bool, device=scores.device)
    if rows and k:
        _fused_select_1k_kernel[(rows,)](
            scores,
            lens32,
            ids,
            keep,
            width,
            scores.stride(0),
            nblocks,
            k,
            chunk,
            block_size,
            32,
            nan_slots,
            num_warps=num_warps,
        )
    return ids, keep
