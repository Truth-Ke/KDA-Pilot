#!/usr/bin/env python3
"""CPU tests for the candidate-slot index and masking contract."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import candidate_index as index  # noqa: E402

BLOCK = index.BLOCK_SIZE


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_slot_mapping() -> None:
    blocks = [3, 1, 0]
    expected = {
        0: (3, 24),
        7: (3, 31),
        8: (1, 8),
        15: (1, 15),
        16: (0, 0),
        23: (0, 7),
    }
    for slot, (block, pos) in expected.items():
        _require(
            index.slot_position(blocks[slot // BLOCK], slot) == pos,
            f"slot {slot} position mismatch",
        )
        _require(
            index.flat_column(0, blocks[slot // BLOCK], slot) == pos,
            f"slot {slot} flat column mismatch",
        )


def test_unsorted_blocks_preserve_slot_order() -> None:
    records = index.candidate_slots([3, 1, 0], length=64, lc=64, columns=80)
    _require(
        [record["slot"] for record in records] == list(range(3 * BLOCK)),
        "candidate slots are not in candidate/block order",
    )
    expected_blocks = [3] * BLOCK + [1] * BLOCK + [0] * BLOCK
    _require(
        [record["block"] for record in records] == expected_blocks,
        "slot order changed with an unsorted block table",
    )


def test_padding_invalid() -> None:
    blocks = [-1, 2, -1, 5, 1, -1]
    records = index.candidate_slots(
        blocks, length=63, lc=64, columns=80
    )
    for record in records:
        if record["block"] < 0:
            _require(not record["valid"], f"padded slot {record['slot']} is valid")
        else:
            _require(
                record["valid"] == (record["pos"] < 63),
                f"slot {record['slot']} validity mismatch",
            )


def test_out_of_range_block() -> None:
    records = index.candidate_slots([100], length=64, lc=64, columns=80)
    _require(
        all(not record["valid"] for record in records),
        "an out-of-range block was treated as valid",
    )


def test_partial_newest_block() -> None:
    records = index.candidate_slots([7], length=61, lc=61, columns=77)
    for record in records:
        pos = record["pos"]
        _require(
            record["valid"] == (pos < 61),
            f"partial newest block mask wrong at pos {pos}",
        )
    _require(
        [record["valid"] for record in records[-3:]] == [False, False, False],
        "positions 61..63 must be masked",
    )


def test_short_rows() -> None:
    records = index.candidate_slots([0, 1], length=17, lc=64, columns=80)
    for record in records:
        _require(
            record["valid"] == (record["pos"] < 17),
            f"short-row mask wrong at pos {record['pos']}",
        )


def test_multi_request_rejected() -> None:
    try:
        index.flat_column(5, 3, 1)
    except ValueError as exc:
        _require("multi-request" in str(exc), f"unexpected message: {exc}")
        return
    raise AssertionError("start > 0 was not rejected")


def test_sorted_order_is_bijection_and_sorted() -> None:
    blocks = [3, -1, 1, 0]
    order = index.sorted_slot_order(blocks)
    _require(len(order) == 4 * BLOCK, "sorted order length mismatch")
    _require(sorted(order) == list(range(4 * BLOCK)), "sorted order is not a bijection")
    ordered_blocks = [blocks[slot // BLOCK] for slot in order]
    real = [block for block in ordered_blocks if block >= 0]
    _require(real == sorted(real), "real blocks are not ascending")
    first_padding = next(
        (position for position, block in enumerate(ordered_blocks) if block < 0),
        len(ordered_blocks),
    )
    _require(
        all(block < 0 for block in ordered_blocks[first_padding:]),
        "padding blocks are not last",
    )
    for block in set(real):
        offsets = [
            slot % BLOCK for slot in order if blocks[slot // BLOCK] == block
        ]
        _require(offsets == sorted(offsets), f"offsets not ascending for block {block}")


def test_sorted_order_stores_back_to_original_slots() -> None:
    blocks = [3, -1, 1, 0]
    direct = [None] * (4 * BLOCK)
    stored = [None] * (4 * BLOCK)
    for record in index.candidate_slots(blocks, length=64, lc=64, columns=80):
        direct[record["slot"]] = (record["pos"], record["valid"])
    for slot in index.sorted_slot_order(blocks):
        block = blocks[slot // BLOCK]
        pos = index.slot_position(block, slot)
        stored[slot] = (pos, index.valid_slot(block, pos, 64, 64, 80))
    _require(direct == stored, "sorted traversal did not store back correctly")


def test_duplicate_blocks_are_valid() -> None:
    records = index.candidate_slots([3, 3], length=64, lc=64, columns=80)
    _require(all(record["valid"] for record in records), "duplicate blocks rejected")
    _require(
        records[0]["pos"] == records[BLOCK]["pos"],
        "duplicate blocks map to different positions",
    )


TESTS = [
    test_slot_mapping,
    test_unsorted_blocks_preserve_slot_order,
    test_padding_invalid,
    test_out_of_range_block,
    test_partial_newest_block,
    test_short_rows,
    test_multi_request_rejected,
    test_sorted_order_is_bijection_and_sorted,
    test_sorted_order_stores_back_to_original_slots,
    test_duplicate_blocks_are_valid,
]


def main() -> int:
    failures = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(TESTS) - failures}/{len(TESTS)} checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
