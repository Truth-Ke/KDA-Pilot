"""Stop-window candidates for the DSV4.1 indexer decode chain (C550).

Two independent, exact replacements for the deployed chain pieces, plus one
combined entry point. All kernels are Triton; the native top-k reuses the
deployed mcoplib `topk_transform_paged` so the selection contract is exactly
the deployed one.

Contract reproduced (see docs/gate0.md §3, docs/draft.md):
  - mask: in-place `-inf` at `col < lens` and `keep[col // block_size] == False`.
  - block selection: per row the `topk_blocks` block ids of the largest block
    maxima among the first `ceil(lens/block_size)` blocks, the newest block
    always kept; ids past the count are `-1`; `keep[id]=True` for valid ids.
  - the deployed `topk_transform_v1` identity path (lens<=k) is preserved by
    reusing that kernel with an identity page table (page_size=4096).

The grid-over-width kernels the deployed tree uses (`grid=(rows, ceil(lmax/…))`
with `lmax` captured at 1M) are replaced by per-row persistent loops whose
bound is read from the device-side lengths at replay time, so the saving
survives CUDA-graph replay.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Reuse the deployed native top-k (mcoplib topk_transform_v1 via the wrapper).
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged


@triton.jit
def _mask_persistent_kernel(
    SCORES,
    KEEP,
    LENS,
    SCORE_ROW: tl.constexpr,
    KEEP_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLITS: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    length = tl.load(LENS + row * LENS_STRIDE)
    nblocks_row = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    offs = tl.arange(0, BLOCK)
    # Coverage guard (device-side, exact): when every existing block is a
    # candidate (ceil(lens/block) <= topk_blocks) the source's keep is True
    # for every active block, so the mask writes nothing. The branch is
    # evaluated at replay, so it survives CUDA-graph capture.
    if nblocks_row > TOPK_BLOCKS:
        # tiles are dealt round-robin to SPLITS programs per row: more CTAs
        # at small lens, the same traffic, and a device-side trip count.
        for start in range(split * BLOCK, length, SPLITS * BLOCK):
            col = start + offs
            active = col < length
            keep = tl.load(KEEP + row * KEEP_ROW + col // BLOCK_SIZE, active, other=True)
            tl.store(SCORES + row * SCORE_ROW + col, -float("inf"), active & ~keep)


@triton.jit
def _mask_blocks_kernel(
    SCORES,
    KEEP,
    LENS,
    SCORE_ROW: tl.constexpr,
    KEEP_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
    SPLITS: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
):
    """Block-structured mask: one keep byte per block, a [TILE_BLOCKS, 8]
    store whose predicate is uniform over the 8 columns (vectorizable).
    Skips entirely when the candidate set covers all positions (exact)."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    length = tl.load(LENS + row * LENS_STRIDE)
    nblocks_row = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    if nblocks_row > TOPK_BLOCKS:
        for start in range(split * TILE_BLOCKS, nblocks_row, SPLITS * TILE_BLOCKS):
            blk = start + tl.arange(0, TILE_BLOCKS)
            m = blk < nblocks_row
            keep = tl.load(KEEP + row * KEEP_ROW + blk, m, other=True)
            cols = blk[:, None] * BLOCK_SIZE + offs[None, :]
            active = cols < length
            tl.store(
                SCORES + row * SCORE_ROW + cols,
                -float("inf"),
                m[:, None] & active & ~keep[:, None],
            )


def mask_scores_blocks(scores: torch.Tensor, keep: torch.Tensor,
                       lens: torch.Tensor, block_size: int = 8,
                       tile_blocks: int = 256, num_warps: int = 8,
                       splits: int = 8, topk_blocks: int = 2048) -> None:
    """Block-structured variant of ``mask_scores_candidate``."""
    rows, width = scores.shape
    assert scores.stride(1) == keep.stride(1) == 1
    if rows and width:
        _mask_blocks_kernel[(rows, splits)](
            scores,
            keep,
            lens,
            scores.stride(0),
            keep.stride(0),
            lens.stride(0),
            block_size,
            tile_blocks,
            splits,
            topk_blocks,
            num_warps=num_warps,
        )


def mask_scores_candidate(scores: torch.Tensor, keep: torch.Tensor, lens: torch.Tensor,
                          block_size: int = 8, tile: int = 1024,
                          num_warps: int = 4, splits: int = 1,
                          topk_blocks: int = 2048) -> None:
    """Drop-in for ``mask_candidate_scores_`` with a length-bounded grid."""
    rows, width = scores.shape
    assert scores.stride(1) == keep.stride(1) == 1
    if rows and width:
        _mask_persistent_kernel[(rows, splits)](
            scores,
            keep,
            lens,
            scores.stride(0),
            keep.stride(0),
            lens.stride(0),
            block_size,
            tile,
            splits,
            topk_blocks,
            num_warps=num_warps,
        )


@triton.jit
def _maxima_limited_kernel(
    SCORES,
    LENS,
    OUT,
    SCORE_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    NBLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    length = tl.load(LENS + row * LENS_STRIDE)
    nblocks_row = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    last_block = (length - 1) // BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(split * TILE_BLOCKS, nblocks_row, SPLITS * TILE_BLOCKS):
        blk = start + tl.arange(0, TILE_BLOCKS)
        m = blk < nblocks_row
        cols = blk[:, None] * BLOCK_SIZE + offs[None, :]
        values = tl.load(
            SCORES + row * SCORE_ROW + cols,
            mask=m[:, None] & (cols < length),
            other=-float("inf"),
        )
        maxima = tl.max(values, axis=1)
        # empty rows have no newest block (Triton // truncates negatives)
        maxima = tl.where(length > 0, maxima, -float("inf"))
        maxima = tl.where(blk == last_block, float("inf"), maxima)
        tl.store(OUT + row * NBLOCKS + blk, maxima, m)


@triton.jit
def _drop_ids_kernel(
    IDS,
    MAXIMA,
    NBLOCKS: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Set the picked block maxima to -inf (the two-pass top-k's second leg)."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    idx = tl.load(IDS + row * K + col, col < K, other=-1)
    valid = (col < K) & (idx >= 0)
    tl.store(MAXIMA + row * NBLOCKS + idx, -float("inf"), valid)


@triton.jit
def _publish_keep_two_pass_kernel(
    IDS1,
    IDS2,
    KEEP,
    OUT_IDS,
    K: tl.constexpr,
    NBLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Publish one bool per selected block.

    ``IDS1``/``IDS2`` are the two 1024-wide passes; ``OUT_IDS`` is the
    concatenation with -1 past the valid picks. Every block id below a row's
    ``ceil(lens/8)`` has a finite max (it owns at least one position below
    lens), and the selection range is exactly that prefix, so validity is
    ``idx >= 0``. Duplicate ids (identity rows passed twice, or the second
    pass re-picking dropped top-k blocks when fewer than 1024 finite blocks
    remain) are harmless: keep is a set.
    """
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    in1 = col < K
    idx1 = tl.load(IDS1 + row * K + col, in1, other=-1)
    idx2 = tl.load(IDS2 + row * K + (col - K), (col >= K) & (col < 2 * K), other=-1)
    idx = tl.where(in1, idx1, idx2)
    valid = (col < 2 * K) & (idx >= 0)
    tl.store(OUT_IDS + row * (2 * K) + col, tl.where(valid, idx, -1).to(tl.int32),
             col < 2 * K)
    tl.store(KEEP + row * NBLOCKS + idx, True, valid)


_PAGE_TABLES: dict[tuple, torch.Tensor] = {}


def _identity_page_table(rows: int, nblocks_cap: int, device, page_size: int = 64):
    """Row-major identity block table at the deployed index page size (64).

    Cached like the capture-time workspace it would be in the integrated
    path; the deployed chain passes the same 64-slot expanded table.
    """
    key = (rows, nblocks_cap, str(device), page_size)
    table = _PAGE_TABLES.get(key)
    if table is None:
        npages = triton.cdiv(nblocks_cap, page_size)
        pages = torch.arange(npages, dtype=torch.int32, device=device)
        table = pages.unsqueeze(0).expand(rows, npages).contiguous()
        _PAGE_TABLES[key] = table
    return table


SELECT_MIN_ROWS = 16  # bs >= 4: candidate beats deployed >=1.03x; below it loses


def select_blocks_dispatch(scores: torch.Tensor, lens: torch.Tensor,
                           topk_blocks: int, block_size: int, lmax: int,
                           page_table: torch.Tensor | None = None):
    """Shape-guarded integration entry point.

    The row count is a graph-bucket property (bs is fixed per captured decode
    graph), so this host-side guard is replay-safe: rows >= 16 use the
    candidate, smaller batches fall back to the deployed selection, which is
    faster there. Measured gate: candidate 1.13x at rows=16, 1.00x at 12,
    0.82x at 4.
    """
    if scores.shape[0] >= SELECT_MIN_ROWS:
        return select_blocks_candidate(scores, lens, topk_blocks, block_size,
                                       lmax, page_table)
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
        select_candidate_block_mask,
    )
    return select_candidate_block_mask(scores, lens, topk_blocks, block_size)


def select_blocks_candidate(
    scores: torch.Tensor,
    lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    lmax: int,
    page_table: torch.Tensor | None = None,
    tile_blocks: int = 256,
    num_warps: int = 8,
    splits: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in for ``select_candidate_block_mask``.

    The deployed block selection scans the full captured width with
    ``_candidate_maxima_kernel`` and then torch-multiblock-topk's the
    ``[rows, lmax/8]`` maxima with k=2048. This candidate (a) computes only
    the blocks that exist (device-side length bound) and (b) replaces the
    torch top-k with two exact 1024-wide passes of the deployed native top-k
    (``topk_transform_v1`` supports k=512/1024): the top-1024, then the
    top-1024 of the remainder. Union = top-2048 by value; ties may reorder.
    """
    rows = scores.shape[0]
    nblocks_cap = triton.cdiv(lmax, block_size)
    maxima = torch.empty((rows, nblocks_cap), dtype=scores.dtype, device=scores.device)
    nblocks_rows = ((lens + (block_size - 1)) // block_size).to(torch.int32)
    if rows and nblocks_cap:
        _maxima_limited_kernel[(rows, splits)](
            scores,
            lens,
            maxima,
            scores.stride(0),
            lens.stride(0),
            nblocks_cap,
            block_size,
            tile_blocks,
            splits,
            num_warps=num_warps,
        )
    half = topk_blocks // 2  # 1024
    assert half in (512, 1024) and topk_blocks == 2 * half, (
        "block selection two-pass expects topk_blocks=1024/2048")
    if page_table is None:
        page_table = _identity_page_table(rows, nblocks_cap, scores.device)
    ids1 = torch.empty((rows, half), dtype=torch.int32, device=scores.device)
    ids2 = torch.empty_like(ids1)
    topk_transform_paged(maxima, nblocks_rows, page_table, ids1, 64, None)
    if rows:
        _drop_ids_kernel[(rows,)](ids1, maxima, nblocks_cap, half,
                                  triton.next_power_of_2(half), num_warps=4)
    topk_transform_paged(maxima, nblocks_rows, page_table, ids2, 64, None)
    blocks = torch.empty((rows, 2 * half), dtype=torch.int32, device=scores.device)
    keep = torch.zeros((rows, nblocks_cap), dtype=torch.bool, device=scores.device)
    if rows:
        _publish_keep_two_pass_kernel[(rows,)](
            ids1,
            ids2,
            keep,
            blocks,
            half,
            nblocks_cap,
            triton.next_power_of_2(2 * half),
            num_warps=4,
        )
    return blocks, keep

@triton.jit
def _mask_tiles_kernel(
    SCORES,
    KEEP,
    LENS,
    SCORE_ROW: tl.constexpr,
    KEEP_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COL_TILE: tl.constexpr,
    TILES: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
):
    """Loop-free mask: one program per (row, column tile); the grid is fixed
    at capture (graph-safe), no-op tiles exit on the device-side length."""
    pid = tl.program_id(0)
    row = pid // TILES
    tile = pid % TILES
    length = tl.load(LENS + row.to(tl.int64) * LENS_STRIDE)
    nblocks_row = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    if nblocks_row > TOPK_BLOCKS:
        start = tile * COL_TILE
        if start < length:
            cols = start + tl.arange(0, COL_TILE)
            active = cols < length
            keep = tl.load(KEEP + row.to(tl.int64) * KEEP_ROW + cols // BLOCK_SIZE,
                           active, other=True)
            tl.store(SCORES + row.to(tl.int64) * SCORE_ROW + cols,
                     -float("inf"), active & ~keep)


def mask_scores_tiles(scores: torch.Tensor, keep: torch.Tensor,
                      lens: torch.Tensor, block_size: int = 8,
                      col_tile: int = 4096, lmax: int = 1_000_448,
                      num_warps: int = 8, topk_blocks: int = 2048) -> None:
    rows, width = scores.shape
    assert scores.stride(1) == keep.stride(1) == 1
    tiles = (lmax + col_tile - 1) // col_tile
    if rows and width:
        _mask_tiles_kernel[(rows * tiles,)](
            scores,
            keep,
            lens,
            scores.stride(0),
            keep.stride(0),
            lens.stride(0),
            block_size,
            col_tile,
            tiles,
            topk_blocks,
            num_warps=num_warps,
        )

@triton.jit
def _mask_blocks_aligned_kernel(
    SCORES,
    KEEP,
    LENS,
    SCORE_ROW: tl.constexpr,
    KEEP_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
    SPLITS: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
):
    """Vectorizable mask: full blocks store all BLOCK_SIZE floats under a
    predicate that is uniform over the block (the only mask is ``~keep`` plus
    the block-count bound), so Triton can emit wide contiguous stores. The
    newest partial block is handled with the exact per-column predicate."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    length = tl.load(LENS + row * LENS_STRIDE)
    nblocks_row = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    if nblocks_row > TOPK_BLOCKS:
        nfull = length // BLOCK_SIZE
        offs = tl.arange(0, BLOCK_SIZE)
        for start in range(split * TILE_BLOCKS, nfull, SPLITS * TILE_BLOCKS):
            blk = start + tl.arange(0, TILE_BLOCKS)
            m = blk < nfull
            keep = tl.load(KEEP + row * KEEP_ROW + blk, m, other=True)
            cols = blk[:, None] * BLOCK_SIZE + offs[None, :]
            tl.store(
                SCORES + row * SCORE_ROW + cols,
                -float("inf"),
                m[:, None] & ~keep[:, None],
            )
        if nfull < nblocks_row:
            col0 = nfull * BLOCK_SIZE
            cols = col0 + offs
            active = cols < length
            keep_last = tl.load(KEEP + row * KEEP_ROW + nfull)
            tl.store(SCORES + row * SCORE_ROW + cols, -float("inf"),
                     active & ~keep_last)


def mask_scores_blocks_aligned(scores: torch.Tensor, keep: torch.Tensor,
                               lens: torch.Tensor, block_size: int = 8,
                               tile_blocks: int = 256, num_warps: int = 8,
                               splits: int = 8, topk_blocks: int = 2048) -> None:
    rows, width = scores.shape
    assert scores.stride(1) == keep.stride(1) == 1
    if rows and width:
        _mask_blocks_aligned_kernel[(rows, splits)](
            scores,
            keep,
            lens,
            scores.stride(0),
            keep.stride(0),
            lens.stride(0),
            block_size,
            tile_blocks,
            splits,
            topk_blocks,
            num_warps=num_warps,
        )

@triton.jit
def _mask_shift_kernel(
    SCORES,
    KEEP,
    LENS,
    SCORE_ROW: tl.constexpr,
    KEEP_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_LOG2: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLITS: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
):
    """Persistent mask without per-element integer division: the block index
    is a shift, and the column index is 32-bit (lmax < 2^31)."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    length = tl.load(LENS + row * LENS_STRIDE)
    nblocks_row = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    if nblocks_row > TOPK_BLOCKS:
        offs = tl.arange(0, BLOCK).to(tl.int32)
        for start in range(split * BLOCK, length, SPLITS * BLOCK):
            col = (start + offs).to(tl.int32)
            active = col < length
            keep = tl.load(KEEP + row * KEEP_ROW + (col >> BLOCK_LOG2), active,
                           other=True)
            tl.store(SCORES + row * SCORE_ROW + col, -float("inf"), active & ~keep)


def mask_scores_shift(scores: torch.Tensor, keep: torch.Tensor, lens: torch.Tensor,
                      block_size: int = 8, tile: int = 1024,
                      num_warps: int = 4, splits: int = 1,
                      topk_blocks: int = 2048) -> None:
    rows, width = scores.shape
    assert scores.stride(1) == keep.stride(1) == 1
    assert block_size & (block_size - 1) == 0
    if rows and width:
        _mask_shift_kernel[(rows, splits)](
            scores,
            keep,
            lens,
            scores.stride(0),
            keep.stride(0),
            lens.stride(0),
            block_size,
            block_size.bit_length() - 1,
            tile,
            splits,
            topk_blocks,
            num_warps=num_warps,
        )

@triton.jit
def _probe_store_kernel(
    OUT,
    LENS,
    OUT_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    COLS: tl.constexpr,
    TILES: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Diagnostic: contiguous -inf store over one column tile; no keep reads."""
    pid = tl.program_id(0)
    row = (pid // TILES).to(tl.int64)
    tile = pid % TILES
    length = tl.load(LENS + row * LENS_STRIDE)
    base = tile * COLS
    if base < length:
        col = base + tl.arange(0, COLS)
        ptr = OUT + row * OUT_ROW + col
        if MASKED:
            tl.store(ptr, -float("inf"), col < length)
        else:
            tl.store(ptr, -float("inf"))


def probe_store(out: torch.Tensor, lens: torch.Tensor, cols: int = 4096,
                masked: bool = False, num_warps: int = 8) -> None:
    rows, width = out.shape
    tiles = (width + cols - 1) // cols
    _probe_store_kernel[(rows * tiles,)](
        out, lens, out.stride(0), lens.stride(0), cols, tiles, masked,
        num_warps=num_warps)


@triton.jit
def _probe_block_store_kernel(
    OUT,
    KEEP,
    LENS,
    OUT_ROW: tl.constexpr,
    KEEP_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
    TILES: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
):
    """Diagnostic: loop-free block-aligned store, one tile per program, with
    the real per-block keep predicate (uniform over the 8 columns)."""
    pid = tl.program_id(0)
    row = (pid // TILES).to(tl.int64)
    tile = pid % TILES
    length = tl.load(LENS + row * LENS_STRIDE)
    nblocks_row = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    if nblocks_row > TOPK_BLOCKS:
        blk = tile * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)
        m = blk < nblocks_row
        keep = tl.load(KEEP + row * KEEP_ROW + blk, m, other=True)
        offs = tl.arange(0, BLOCK_SIZE)
        cols = blk[:, None] * BLOCK_SIZE + offs[None, :]
        active = cols < length
        drop = keep == 0
        tl.store(OUT + row * OUT_ROW + cols, -float("inf"),
                 m[:, None] & active & drop[:, None])


def probe_block_store(out: torch.Tensor, keep: torch.Tensor, lens: torch.Tensor,
                      block_size: int = 8, tile_blocks: int = 512,
                      num_warps: int = 8,
                      topk_blocks: int = 2048) -> None:
    rows, width = out.shape
    cols = tile_blocks * block_size
    tiles = (width + cols - 1) // cols
    _probe_block_store_kernel[(rows * tiles,)](
        out, keep, lens, out.stride(0), keep.stride(0), lens.stride(0),
        block_size, tile_blocks, tiles, topk_blocks, num_warps=num_warps)

# ---------------------------------------------------------------------------
# Fused mask + native token top-k.
#
# The deployed consumer masks the full scores row (scattered -inf stores, a
# hardware-capped pattern on C550) and then runs the native top-k over a
# 1M-wide row, which falls into topk_v1's 2-pass radix tier.  Instead, gather
# the kept blocks' tokens into a dense topk_blocks*8 <= 16384 row - topk_v1's
# single-pass histogram tier - run the native top-k there, and map the ids
# back through the real page table.  The masked buffer is never materialized;
# the deployed source states the layer owns d.scores and no subsequent
# operation reads its unmasked values.
# ---------------------------------------------------------------------------


@triton.jit
def _gather_kept_tokens_kernel(
    COMPACT,
    TOKEN_MAP,
    SCORES,
    IDS,
    PAGE_TABLE,
    LENS,
    SCORE_ROW: tl.constexpr,
    IDS_ROW: tl.constexpr,
    COMPACT_ROW: tl.constexpr,
    TMAP_ROW: tl.constexpr,
    PT_ROW: tl.constexpr,
    LENS_STRIDE: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAGE_BITS: tl.constexpr,
):
    """One program per (row, slot tile): copy the kept blocks' tokens into a
    dense row and build, in the same pass, the compact-position -> pool-page
    map the native top-k transform consumes.  Stores are dense and fully
    active; only the kept-token reads use indirection.  Padding slots hold
    -inf scores and a -1 map; every slot tile is written so the fixed-width
    compact row is always valid (topk_v1's single-pass tier)."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    length = tl.load(LENS + row * LENS_STRIDE)
    slot = tile * SLOTS + tl.arange(0, SLOTS)
    bid = tl.load(IDS + row * IDS_ROW + slot)
    valid = bid >= 0
    offs = tl.arange(0, BLOCK_SIZE)
    col = bid.to(tl.int64)[:, None] * BLOCK_SIZE + offs[None, :]
    keep = valid[:, None] & (col < length)
    vals = tl.load(SCORES + row * SCORE_ROW + col, keep, other=-float("inf"))
    tl.store(COMPACT + row * COMPACT_ROW + slot[:, None] * BLOCK_SIZE
             + offs[None, :], vals)
    orig0 = bid.to(tl.int64) * BLOCK_SIZE
    pg = tl.load(PAGE_TABLE + row * PT_ROW + (orig0 >> PAGE_BITS), valid,
                 other=0)
    base = (pg.to(tl.int64) << PAGE_BITS) | (orig0 & ((1 << PAGE_BITS) - 1))
    mapped = base[:, None] + offs[None, :]
    tl.store(TOKEN_MAP + row * TMAP_ROW + slot[:, None] * BLOCK_SIZE
             + offs[None, :], tl.where(keep, mapped, -1).to(tl.int32))


_FUSED_CACHE = {}


def _fused_scratch(rows: int, k_compact: int, device, dtype, dtype_map):
    key = (rows, k_compact, str(device))
    buf = _FUSED_CACHE.get(key)
    if buf is None:
        compact = torch.empty((rows, k_compact), dtype=dtype, device=device)
        tmap = torch.empty((rows, k_compact), dtype=dtype_map, device=device)
        seq = torch.full((rows,), k_compact, dtype=torch.int32, device=device)
        buf = (compact, tmap, seq)
        _FUSED_CACHE[key] = buf
    return buf


def fused_mask_topk(scores: torch.Tensor, blocks: torch.Tensor,
                    lens: torch.Tensor, page_table: torch.Tensor,
                    out_page_indices: torch.Tensor,
                    block_size: int = 8, page_size: int = 64) -> None:
    """Exact top-k over the kept candidate blocks, without a masked buffer.

    Two launches: one dense gather that also builds the compact -> pool-page
    map, then one native top-k over the compact row (fixed topk_blocks*8 <=
    16384 width, topk_v1's single-pass histogram tier) whose page transform
    emits the final pool indices.  Semantics equal the deployed
    mask + topk_transform_paged pair: the same kept-token multiset is ranked
    and padding / beyond-lens picks are -1.  The layer owns d.scores (deployed
    source comment), so the unmasked buffer is not observable.  out_raw
    indices are not produced; the 0.5.22 decode consumer passes None.
    """
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged

    assert block_size == 8 and page_size & (page_size - 1) == 0
    rows, width = scores.shape
    k_slots = blocks.shape[1]
    compact_width = k_slots * block_size
    assert compact_width <= 16384, "topk_v1 single-pass tier"
    compact, tmap, seq = _fused_scratch(rows, compact_width, scores.device,
                                        scores.dtype, out_page_indices.dtype)
    page_bits = page_size.bit_length() - 1
    slots = 256
    if rows:
        _gather_kept_tokens_kernel[(rows, triton.cdiv(k_slots, slots))](
            compact, tmap, scores, blocks, page_table, lens,
            scores.stride(0), blocks.stride(0), compact.stride(0),
            tmap.stride(0), page_table.stride(0), lens.stride(0),
            slots, block_size, page_bits, num_warps=8)
    # page_size=1: the native transform reads the prebuilt map directly.
    topk_transform_paged(compact, seq, tmap, out_page_indices, 1, None)
