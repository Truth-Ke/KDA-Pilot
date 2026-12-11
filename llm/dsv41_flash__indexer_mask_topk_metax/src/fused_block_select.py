"""Fused decode candidate-block selection (direction B prototype).

One fused pass per row: per-block maxima over the score row (length-bounded,
so the captured 1M width is never scanned) + radix select of the top
``topk_blocks`` block ids + the downstream keep-mask scatter.  The radix
template is nv's pure-Triton ``_radix_select_candidate_ids`` /
``_ordered_candidate_keys`` (histogram 256 bins + reverse cumsum pivot),
extended here to (a) length-bounded reads so the captured width may be
1,000,448, (b) chunked multi-pass selection so a row's key array never has to
fit in one program's registers (works past the 131072-column template limit),
and (c) an explicit, selectable NaN contract (see ``nan_slots``).

Deployed semantics this must reproduce (``select_candidate_block_mask``):
  * ids int32 [rows, min(topk_blocks, nblocks)], unordered, -1 past the
    row's finite picks; the block holding position ``lens-1`` is always kept
    (maxima forced to +inf);
  * keep bool [rows, nblocks] true exactly for the picked finite blocks;
  * NaN blocks: the deployed path ranks a NaN block max as above +inf
    (torch topk), then ``_publish_candidate_keep_kernel`` writes -1 for it
    because ``value > -inf`` is false for NaN - i.e. a NaN block *occupies a
    slot* and that slot is -1, and keep is not set.  ``nan_slots=True``
    replicates that; ``nan_slots=False`` is nv's original behavior (NaN is
    invalid and the slot is filled by the next finite block).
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
def _fused_block_keys_kernel(
    SCORES,
    LENS,
    KEYS,
    KEEP,
    NB,
    WIDTH,
    SCORE_ROW,
    TILE_B: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    KEY_BITS: tl.constexpr,
    ZERO_KEEP: tl.constexpr,
):
    """Per (row, block-tile): block maxima -> ordered keys [rows, NB].

    ``ZERO_KEEP`` zeroes the keep mask for the blocks this row actually owns
    (``blocks * BLOCK_SIZE < length``), so the caller needs no separate
    memset; blocks past the row's length are never read by the deployed
    consumer (``mask_candidate_scores_`` bounds by ``length``). ``KEEP`` is
    the mask viewed as int32 words (4 blocks per word, the last partial word
    rounded up), because byte-granular stores on C550 run at a small fraction
    of the line-store bandwidth. With ``ZERO_KEEP=False`` the caller supplies
    a full zeroed mask instead.
    """
    row = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * TILE_B
    blocks = start + tl.arange(0, TILE_B)
    length = tl.load(LENS + row)
    if ZERO_KEEP:
        words = start // 4 + tl.arange(0, TILE_B // 4)
        tl.store(KEEP + row * (NB // 4) + words, 0,
                 (words < NB // 4) & (words * 4 < (length + 7) // BLOCK_SIZE))
    if start * BLOCK_SIZE >= length:
        return
    columns = blocks[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    values = tl.load(
        SCORES + row * SCORE_ROW + columns,
        mask=(columns < WIDTH) & (columns < length),
        other=-float("inf"),
    )
    maxima = tl.max(values, axis=1)
    has_nan = tl.max((values != values).to(tl.int32), axis=1) != 0
    is_newest = (length > 0) & (blocks == (length - 1) // BLOCK_SIZE)
    maxima = tl.where(is_newest, float("inf"), maxima)
    has_nan &= ~is_newest
    keys = _ordered_candidate_keys(
        maxima, (maxima > -float("inf")) & ~has_nan, has_nan, KEY_BITS
    )
    tl.store(
        KEYS + row * NB + blocks,
        keys,
        (blocks < NB) & (blocks * BLOCK_SIZE < length),
    )


@triton.jit
def _fused_select_kernel(
    KEYS,
    LENS,
    OUT,
    KEEP,
    NB,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    KEY_BITS: tl.constexpr,
    NAN_SLOTS: tl.constexpr,
):
    """Per row: radix-select the top-K keys (chunked), emit ids and keep."""
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(LENS + row)
    nb = (length + 7) // 8
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    # A row has at most nb keys; k > nb must select all of them and -1-fill
    # the rest (nv's zero-padding trick relies on padding keys being present,
    # which length-bounded reads remove).  Clamping keeps the pivot solvable.
    rank = tl.minimum(K, nb)
    all_ones = (1 << KEY_BITS) - 1
    # Narrow the Kth key to one radix bucket per level (chunked histograms).
    for shift in tl.static_range(KEY_BITS - 8, -1, -8):
        hist = tl.zeros((256,), dtype=tl.int32)
        for base in range(0, nb, CHUNK):
            i = base + tl.arange(0, CHUNK)
            keys = tl.load(KEYS + row * NB + i, i < nb, 0)
            active = (keys >> shift >> 8) == (prefix >> shift >> 8)
            hist += tl.histogram(((keys >> shift) & 255).to(tl.int32), 256,
                                 mask=active)
        above = tl.cumsum(hist, axis=0, reverse=True) - hist
        bucket = tl.max(tl.where(above + hist >= rank, bins, -1), axis=0)
        rank -= tl.sum(tl.where(bins == bucket, above, 0), axis=0)
        prefix |= bucket.to(tl.uint32) << shift
    # Emission: keys above the pivot always qualify; equal keys fill by rank.
    count_so_far = tl.zeros((), dtype=tl.int32)
    equal_so_far = tl.zeros((), dtype=tl.int32)
    for base in range(0, nb, CHUNK):
        i = base + tl.arange(0, CHUNK)
        keys = tl.load(KEYS + row * NB + i, i < nb, 0)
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
        tl.store(KEEP + row * NB + i, 1, finite)
        count_so_far += tl.sum(picked.to(tl.int32), axis=0)
        equal_so_far += tl.sum(equal.to(tl.int32), axis=0)
    slots = tl.arange(0, K)
    tl.store(OUT + row * K + slots, -1, slots >= count_so_far)


def fused_select_candidate_block_mask(
    scores: torch.Tensor,
    lens: torch.Tensor,
    topk_blocks: int = 2048,
    block_size: int = 8,
    *,
    tile_b: int = 256,
    chunk: int = 4096,
    key_warps: int = 4,
    sel_warps: int = 16,
    nan_slots: bool = True,
    zero_keep: bool = True,
):
    """Drop-in for ``candidate_blocks.select_candidate_block_mask``.

    Returns ``(ids int32 [rows, min(topk_blocks, nblocks)], keep bool
    [rows, nblocks])`` exactly as the deployed function, for fp32 scores with
    unit column stride.  Reads only each row's first ``lens`` columns, so the
    score buffer may be the captured 1,000,448-wide decode buffer.
    """
    assert scores.ndim == 2 and scores.stride(1) == 1
    assert scores.dtype == torch.float32
    assert lens.shape[0] == scores.shape[0] and lens.dtype in (
        torch.int32, torch.int64)
    rows, width = scores.shape
    nb = triton.cdiv(width, block_size)
    k = min(topk_blocks, nb)
    lens32 = lens.reshape(-1).to(torch.int32)
    keys = torch.empty((rows, nb), dtype=torch.uint32, device=scores.device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=scores.device)
    if zero_keep and (nb % 4 or tile_b % 4):
        # Word-granular zeroing needs an int32-viewable mask and tile.
        zero_keep = False
    if rows and nb:
        keep = (
            torch.empty((rows, nb), dtype=torch.bool, device=scores.device)
            if zero_keep else
            torch.zeros((rows, nb), dtype=torch.bool, device=scores.device)
        )
        keep_ptr = keep.view(torch.int32) if nb % 4 == 0 else keep
        _fused_block_keys_kernel[(rows, triton.cdiv(nb, tile_b))](
            scores,
            lens32,
            keys,
            keep_ptr,
            nb,
            width,
            scores.stride(0),
            tile_b,
            block_size,
            32,
            zero_keep,
            num_warps=key_warps,
        )
    else:
        keep = torch.zeros((rows, nb), dtype=torch.bool, device=scores.device)
    if rows and k:
        _fused_select_kernel[(rows,)](
            keys,
            lens32,
            ids,
            keep,
            nb,
            k,
            chunk,
            32,
            nan_slots,
            num_warps=sel_warps,
        )
    return ids, keep
