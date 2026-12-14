#!/usr/bin/env python3
"""Candidate-slot index and masking contract for the consume score.

The candidate buffer is in candidate/block order: slot ``m`` maps to
``block = blocks[row, m // 8]`` and ``pos = block * 8 + (m % 8)``. For the
single-request ``long1`` case the flat-K column equals ``pos``; multi-request
batches with ``start > 0`` are rejected because the installed wheel's
global-column convention makes the mapping unsafe.

Stdlib-only; used by the CPU tests and available to the integration adapter.
"""
from __future__ import annotations

BLOCK_SIZE = 8


def align_up(value: int, align: int) -> int:
    """Round ``value`` up to a multiple of ``align`` (production width align)."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"value must be a non-negative int, got {value!r}")
    if not isinstance(align, int) or isinstance(align, bool) or align <= 0:
        raise ValueError(f"align must be a positive int, got {align!r}")
    return ((value + align - 1) // align) * align


def window_vectors(lens: list[int]) -> tuple[list[int], list[int]]:
    """Per-row varlen window for the deployed call: starts 0, ends = lens.

    The deployed ``flat_index_logits_tiles`` passes ``starts[tile]`` and
    ``starts[tile] + lengths[tile]`` per row, not a single scalar. A
    single-request ``long1`` has all starts zero.
    """
    if not isinstance(lens, (list, tuple)):
        raise ValueError("lens must be a list of non-negative ints")
    for value in lens:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"lens entries must be non-negative ints, got {value!r}")
    return [0] * len(lens), list(lens)


def slot_position(block: int, slot: int, block_size: int = BLOCK_SIZE) -> int:
    """Position of candidate slot ``slot`` inside block ``block``."""
    return block * block_size + (slot % block_size)


def flat_column(
    start: int, block: int, slot: int, block_size: int = BLOCK_SIZE
) -> int:
    """Flat-K column for a slot; only the single-request ``start == 0`` case."""
    if start != 0:
        raise ValueError(
            "multi-request column mapping is unsupported; fall back to the "
            "deployed full-width path"
        )
    return slot_position(block, slot, block_size)


def valid_slot(
    block: int, pos: int, length: int, lc: int, columns: int
) -> bool:
    """Validity contract: block >= 0, in-row length, request length, K range."""
    return block >= 0 and 0 <= pos < length and pos < lc and pos < columns


def candidate_slots(
    blocks_row: list[int],
    length: int,
    lc: int,
    columns: int,
    block_size: int = BLOCK_SIZE,
) -> list[dict]:
    """Return one record per candidate slot, in candidate/block order."""
    width = len(blocks_row) * block_size
    records = []
    for slot in range(width):
        block = blocks_row[slot // block_size]
        pos = slot_position(block, slot, block_size)
        records.append(
            {
                "slot": slot,
                "block": block,
                "pos": pos,
                "flat_col": pos,
                "valid": valid_slot(block, pos, length, lc, columns),
            }
        )
    return records


def sorted_slot_order(
    blocks_row: list[int], block_size: int = BLOCK_SIZE
) -> list[int]:
    """Slots ordered by (block id, offset), with ``-1`` padding last.

    The order is for K-gather locality experiments only; the kernel must store
    each result back to its original slot index so the output stays in
    candidate/block order.
    """
    width = len(blocks_row) * block_size

    def key(slot: int):
        block = blocks_row[slot // block_size]
        if block < 0:
            return (1, 0, 0)
        return (0, block, slot % block_size)

    return sorted(range(width), key=key)


def sorted_block_schedule(
    blocks_row: list[int],
) -> tuple[list[int], list[int]]:
    """Stable ascending block sort and original block-column index.

    This mirrors the kernel's ``torch.sort(blocks, stable=True)`` schedule at
    block granularity: ``sorted_blocks[j]`` is the j-th sorted block and
    ``slot_index[j]`` is its original block column. Unlike
    ``sorted_slot_order``, ``-1`` padding sorts first here, matching torch;
    the kernel masks padding and stores ``-inf`` at its original slots.
    """
    order = sorted(range(len(blocks_row)), key=lambda column: blocks_row[column])
    return [blocks_row[column] for column in order], order


def sorted_block_records(
    blocks_row: list[int],
    length: int,
    lc: int,
    columns: int,
    block_size: int = BLOCK_SIZE,
) -> list[dict]:
    """One record per rank in the sorted-block traversal, with scatter slot."""
    sorted_blocks, slot_index = sorted_block_schedule(blocks_row)
    width = len(blocks_row) * block_size
    records = []
    for rank in range(width):
        block_column = rank // block_size
        block = sorted_blocks[block_column]
        offset = rank % block_size
        slot = slot_index[block_column] * block_size + offset
        pos = block * block_size + offset
        records.append(
            {
                "rank": rank,
                "slot": slot,
                "block": block,
                "pos": pos,
                "flat_col": pos,
                "valid": valid_slot(block, pos, length, lc, columns),
            }
        )
    return records


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def block_major_schedule(
    blocks_rows: list[list[int]],
    row_tile: int = 1024,
) -> dict:
    """Row-tiled tile-major CSR reference for the sparse score.

    Only valid ``(row, block-column)`` pairs become entries. A pair's segment
    key is ``tile * key_bound + block`` with
    ``key_bound = max(block)+1``; a stable ascending sort of that key groups
    every entry that reuses the same K block for the same row tile and keeps
    all blocks of one tile adjacent. ``blocks_rows`` holds *KV block ids*
    (0 .. lc/8-1), not candidate column indices, so the schedule compresses
    the active keys instead of allocating one segment per possible KV block:
    ``seg_block[p]`` is the KV block id of segment ``p`` and ``seg_tile[p]``
    its row tile. ``offsets`` has ``n_segments + 1`` positions; segment ``p``
    spans ``[offsets[p], offsets[p+1])``. ``entry_row``/``entry_col`` are the
    original row and block-column, so the kernel writes each result back to
    its own candidate slot.
    """
    if not isinstance(row_tile, int) or isinstance(row_tile, bool) or row_tile <= 0:
        raise ValueError(f"row_tile must be a positive int, got {row_tile!r}")
    rows = len(blocks_rows)
    n_blocks = len(blocks_rows[0]) if rows else 0
    if any(len(row) != n_blocks for row in blocks_rows):
        raise ValueError("all block rows must have the same length")
    n_tiles = _ceil_div(rows, row_tile)
    valid_blocks = [
        block for blocks_row in blocks_rows for block in blocks_row if block >= 0
    ]
    key_bound = max(valid_blocks) + 1 if valid_blocks else 1
    entries = []
    for row, blocks_row in enumerate(blocks_rows):
        tile = row // row_tile
        for col, block in enumerate(blocks_row):
            if block >= 0:
                entries.append((tile * key_bound + block, row, col, block))
    entries.sort(key=lambda entry: entry[0])
    offsets = [0]
    seg_block = []
    seg_tile = []
    for index, (key, _row, _col, block) in enumerate(entries):
        if index == 0:
            seg_block.append(block)
            seg_tile.append(key // key_bound)
        elif key != entries[index - 1][0]:
            offsets.append(index)
            seg_block.append(block)
            seg_tile.append(key // key_bound)
    offsets.append(len(entries))
    return {
        "offsets": offsets,
        "entry_row": [entry[1] for entry in entries],
        "entry_col": [entry[2] for entry in entries],
        "entry_block": [entry[3] for entry in entries],
        "seg_block": seg_block,
        "seg_tile": seg_tile,
        "n_blocks": n_blocks,
        "n_tiles": n_tiles,
        "row_tile": row_tile,
        "key_bound": key_bound,
        "n_segments": len(seg_block),
        "entries": len(entries),
    }


def window_block_schedule(
    blocks_rows: list[list[int]],
    bucket_shift: int | None = 8,
) -> dict:
    """Per-row bucket-aligned block order for the two-dimensional K window.

    Every row is sorted by ``block >> bucket_shift`` (padding last), so rank
    window ``j`` follows the same bucket-rank order for every row. Cross-row
    K reuse is exact only when bucket occupancy aligns; independent tables
    overlap partially (see :func:`window_alignment`). ``order`` is rank ->
    original block column and ``rank_of_col`` its inverse; the latter drives
    the candidate-order permutation of the sorted score buffer.
    """
    if bucket_shift is not None and (
        not isinstance(bucket_shift, int)
        or isinstance(bucket_shift, bool)
        or bucket_shift < 0
    ):
        raise ValueError(
            f"bucket_shift must be a non-negative int or None, got {bucket_shift!r}"
        )
    rows = len(blocks_rows)
    n_blocks = len(blocks_rows[0]) if rows else 0
    if any(len(row) != n_blocks for row in blocks_rows):
        raise ValueError("all block rows must have the same length")
    real = [block for row in blocks_rows for block in row if block >= 0]
    if bucket_shift is None:
        sentinel = (max(real) + 1) if real else 1
    else:
        sentinel = (max(real) >> bucket_shift) + 1 if real else 1
    sorted_blocks = []
    order = []
    rank_of_col = []
    for blocks_row in blocks_rows:
        if bucket_shift is None:
            keys = [block if block >= 0 else sentinel for block in blocks_row]
        else:
            keys = [
                (block >> bucket_shift) if block >= 0 else sentinel
                for block in blocks_row
            ]
        row_order = sorted(range(n_blocks), key=lambda col: (keys[col], col))
        row_rank = [0] * n_blocks
        for rank, col in enumerate(row_order):
            row_rank[col] = rank
        sorted_blocks.append([blocks_row[col] for col in row_order])
        order.append(row_order)
        rank_of_col.append(row_rank)
    return {
        "sorted_blocks": sorted_blocks,
        "order": order,
        "rank_of_col": rank_of_col,
        "bucket_shift": -1 if bucket_shift is None else int(bucket_shift),
        "bucket_blocks": 0 if bucket_shift is None else 1 << bucket_shift,
        "rows": rows,
        "n_blocks": n_blocks,
    }


def window_alignment(
    blocks_rows: list[list[int]],
    bucket_shift: int | None = 8,
    bn: int = 256,
    block_size: int = BLOCK_SIZE,
) -> dict:
    """Measure how well one BN rank window aligns buckets across rows.

    Each row is sorted independently by bucket, so rank window ``j`` does not
    necessarily cover the same bucket ids for every row. For every window this
    reports the exact-set count (all rows have the same bucket set), the mean
    pairwise Jaccard, the mean buckets per row-window, and the mean distinct
    buckets in the window's union. Padding (``-1``) is excluded from the sets.
    """
    if not isinstance(bn, int) or isinstance(bn, bool) or bn <= 0:
        raise ValueError(f"bn must be a positive int, got {bn!r}")
    if bn % block_size:
        raise ValueError(f"bn {bn} is not a multiple of block_size {block_size}")
    if not blocks_rows:
        raise ValueError("blocks_rows must be non-empty")
    blocks_per_window = bn // block_size
    schedule = window_block_schedule(blocks_rows, bucket_shift)
    n_blocks = schedule["n_blocks"]
    rows = len(blocks_rows)
    n_windows = _ceil_div(n_blocks, blocks_per_window)
    if bucket_shift is None:
        bucket_of = lambda block: block  # noqa: E731 - tiny local selector
    else:
        bucket_of = lambda block: block >> bucket_shift  # noqa: E731

    exact_windows = 0
    jaccards: list[float] = []
    row_spans: list[int] = []
    distinct: list[int] = []
    for window in range(n_windows):
        start = window * blocks_per_window
        end = min(n_blocks, start + blocks_per_window)
        row_sets = []
        for row in range(rows):
            segment = schedule["sorted_blocks"][row][start:end]
            row_sets.append({bucket_of(block) for block in segment if block >= 0})
        union = set().union(*row_sets)
        distinct.append(len(union))
        row_spans.extend(len(buckets) for buckets in row_sets)
        for left in range(rows):
            for right in range(left + 1, rows):
                a = row_sets[left]
                b = row_sets[right]
                joined = a | b
                jaccards.append(1.0 if not joined else len(a & b) / len(joined))
        if all(buckets == row_sets[0] for buckets in row_sets[1:]):
            exact_windows += 1
    return {
        "rows": rows,
        "n_blocks": n_blocks,
        "bn": int(bn),
        "blocks_per_window": int(blocks_per_window),
        "n_windows": int(n_windows),
        "exact_windows": int(exact_windows),
        "exact_fraction": exact_windows / n_windows if n_windows else 0.0,
        "mean_jaccard": sum(jaccards) / len(jaccards) if jaccards else 0.0,
        "mean_buckets_per_row_window": (
            sum(row_spans) / len(row_spans) if row_spans else 0.0
        ),
        "mean_distinct_buckets_per_window": (
            sum(distinct) / len(distinct) if distinct else 0.0
        ),
        "bucket_shift": -1 if bucket_shift is None else int(bucket_shift),
    }


def permuted_window_scores(
    sorted_scores: list[float],
    rank_of_col: list[list[int]],
    block_size: int = BLOCK_SIZE,
) -> list[list[float]]:
    """Copy sorted block-column segments back to original candidate slots."""
    if not isinstance(rank_of_col, (list, tuple)) or not rank_of_col:
        raise ValueError("rank_of_col must be a non-empty list of rows")
    out = []
    for row, ranks in enumerate(rank_of_col):
        n_blocks = len(ranks)
        width = n_blocks * block_size
        source = sorted_scores[row]
        if len(source) != width:
            raise ValueError(
                f"row {row}: sorted score length {len(source)} != {width}"
            )
        row_out = [0.0] * width
        for col in range(n_blocks):
            rank = ranks[col]
            if not 0 <= rank < n_blocks:
                raise ValueError(f"row {row} col {col}: rank {rank} out of range")
            for off in range(block_size):
                row_out[col * block_size + off] = source[rank * block_size + off]
        out.append(row_out)
    return out


def block_major_records(
    blocks_rows: list[list[int]],
    row_tile: int = 1024,
) -> list[dict]:
    """Per-entry rows in global CSR order, annotated with their segment."""
    schedule = block_major_schedule(blocks_rows, row_tile)
    records = []
    key_bound = schedule["key_bound"]
    for index, (row, col, block) in enumerate(
        zip(
            schedule["entry_row"],
            schedule["entry_col"],
            schedule["entry_block"],
        )
    ):
        tile = row // row_tile
        records.append(
            {
                "index": index,
                "row": row,
                "col": col,
                "block": block,
                "tile": tile,
                "key": tile * key_bound + block,
            }
        )
    return records
