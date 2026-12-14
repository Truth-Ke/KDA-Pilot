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


def test_align_up() -> None:
    cases = [
        (64, 64, 64),
        (32767, 64, 32768),
        (131069, 64, 131072),
        (33472, 64, 33472),
        (0, 64, 0),
    ]
    for value, align, expected in cases:
        got = index.align_up(value, align)
        _require(got == expected, f"align_up({value}, {align}) = {got}")
    for value, align in ((-1, 64), (1, 0), (True, 64), (1, -64)):
        try:
            index.align_up(value, align)
        except ValueError:
            continue
        raise AssertionError(f"align_up accepted value={value!r} align={align!r}")


def test_window_vectors_single_row() -> None:
    starts, ends = index.window_vectors([131072])
    _require(starts == [0], f"single-row starts {starts}")
    _require(ends == [131072], f"single-row ends {ends}")


def test_window_vectors_ramp() -> None:
    rows = 8368
    lens = [1 + round((131072 - 1) * row / (rows - 1)) for row in range(rows)]
    starts, ends = index.window_vectors(lens)
    _require(len(starts) == rows == len(ends), "window vector length mismatch")
    _require(all(value == 0 for value in starts), "starts must all be zero")
    _require(ends == lens, "ends must equal lens")
    _require(ends[0] == 1 and ends[-1] == 131072, "ramp endpoints wrong")


def test_window_vectors_rejections() -> None:
    for bad in ([-1], [1.5], [True], "abc"):
        try:
            index.window_vectors(bad)
        except ValueError:
            continue
        raise AssertionError(f"window_vectors accepted {bad!r}")


def test_sorted_block_schedule_stable_and_bijection() -> None:
    blocks = [3, -1, 1, 3, 0, -1]
    sorted_blocks, order = index.sorted_block_schedule(blocks)
    _require(sorted_blocks == [-1, -1, 0, 1, 3, 3], f"sort {sorted_blocks}")
    _require(order == [1, 5, 4, 2, 0, 3], f"stable order {order}")
    _require(sorted(order) == list(range(len(blocks))), "order is not a bijection")


def test_sorted_block_scatter_matches_direct_slots() -> None:
    for blocks, length, lc, columns in (
        ([3, -1, 1, 0], 64, 64, 80),
        ([-1, 2, -1, 5, 1, -1], 63, 64, 80),
        ([7], 61, 61, 77),
        ([0, 1], 17, 64, 80),
        ([3, 3], 64, 64, 80),
    ):
        direct = {
            record["slot"]: (
                record["block"],
                record["pos"],
                record["valid"],
            )
            for record in index.candidate_slots(
                blocks, length=length, lc=lc, columns=columns
            )
        }
        records = index.sorted_block_records(
            blocks, length=length, lc=lc, columns=columns
        )
        width = len(blocks) * BLOCK
        _require(len(records) == width, f"{blocks}: rank count {len(records)}")
        _require(
            len({record["slot"] for record in records}) == width,
            f"{blocks}: scatter is not one-to-one",
        )
        for record in records:
            _require(
                (record["block"], record["pos"], record["valid"])
                == direct[record["slot"]],
                f"{blocks}: scatter mismatch at slot {record['slot']}",
            )


def test_sorted_block_duplicates_keep_offsets() -> None:
    records = index.sorted_block_records(
        [3, 3], length=64, lc=64, columns=80
    )
    by_slot = {record["slot"]: record for record in records}
    _require(by_slot[0]["pos"] == 24 and by_slot[8]["pos"] == 24, "duplicate pos")
    _require(all(record["valid"] for record in records), "duplicate invalid")


def test_sorted_block_padding_is_invalid() -> None:
    records = index.sorted_block_records(
        [-1, 2, -1], length=64, lc=64, columns=80
    )
    padded = [record for record in records if record["block"] < 0]
    _require(len(padded) == 2 * BLOCK, f"padding count {len(padded)}")
    _require(
        all(not record["valid"] for record in padded),
        "padding block was treated as valid",
    )
    _require(
        all(record["valid"] for record in records if record["block"] >= 0),
        "real block was treated as invalid",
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
    test_sorted_block_schedule_stable_and_bijection,
    test_sorted_block_scatter_matches_direct_slots,
    test_sorted_block_duplicates_keep_offsets,
    test_sorted_block_padding_is_invalid,
    test_duplicate_blocks_are_valid,
    test_align_up,
    test_window_vectors_single_row,
    test_window_vectors_ramp,
    test_window_vectors_rejections,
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
