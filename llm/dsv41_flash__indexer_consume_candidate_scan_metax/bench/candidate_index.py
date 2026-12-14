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
