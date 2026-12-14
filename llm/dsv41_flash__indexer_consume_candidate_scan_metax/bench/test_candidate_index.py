#!/usr/bin/env python3
"""CPU tests for the candidate-slot index and masking contract."""
from __future__ import annotations

import os
import random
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


def test_block_major_groups_unsorted_blocks() -> None:
    schedule = index.block_major_schedule(
        [[3, -1, 1, 0], [1, 2, 3, 0]], row_tile=1024
    )
    records = index.block_major_records(
        [[3, -1, 1, 0], [1, 2, 3, 0]], row_tile=1024
    )
    _require(schedule["entries"] == 7, f"entry count {schedule['entries']}")
    _require(
        [record["key"] for record in records]
        == sorted(record["key"] for record in records),
        "CSR entries are not sorted by segment key",
    )
    _require(
        [record["block"] for record in records] == [0, 0, 1, 1, 2, 3, 3],
        "block order changed",
    )


def test_block_major_duplicates_all_entries() -> None:
    blocks_rows = [[3, 3, -1, 3], [3, -1, 3, 3]]
    schedule = index.block_major_schedule(blocks_rows, row_tile=2)
    _require(schedule["entries"] == 6, f"duplicate entries {schedule['entries']}")
    records = index.block_major_records(blocks_rows, row_tile=2)
    per_row = {}
    for record in records:
        per_row.setdefault(record["row"], []).append(record["col"])
    _require(
        all(cols == sorted(cols) for cols in per_row.values()),
        "duplicate block columns are not preserved in row-major order",
    )
    _require(
        sorted((record["row"], record["col"]) for record in records)
        == sorted(
            (row, col)
            for row, blocks_row in enumerate(blocks_rows)
            for col, block in enumerate(blocks_row)
            if block >= 0
        ),
        "duplicate block-column pairs lost",
    )


def test_block_major_padding_has_no_entry() -> None:
    blocks_rows = [[-1, 2, -1, 5, 1, -1], [-1, -1, -1, -1, -1, -1]]
    schedule = index.block_major_schedule(blocks_rows, row_tile=1)
    real = sum(1 for row in blocks_rows for block in row if block >= 0)
    _require(schedule["entries"] == real, "padding produced entries")
    _require(
        all(block >= 0 for block in schedule["entry_block"]),
        "padding block reached the schedule",
    )
    _require(
        schedule["offsets"][-1] == real,
        "offsets do not terminate at the entry count",
    )


def test_block_major_short_rows_partial_newest() -> None:
    # The CSR is built from block ids only; row length and the partial newest
    # block are kernel-side masks, so both rows contribute every real column.
    blocks_rows = [[7, 0], [7, 1]]
    schedule = index.block_major_schedule(blocks_rows, row_tile=1)
    _require(schedule["entries"] == 4, "short row lost a block entry")
    newest = [record for record in index.block_major_records(blocks_rows, 1)
              if record["block"] == 7]
    _require(len(newest) == 2, "partial newest block was dropped")


def test_block_major_rows_not_divisible_by_tile() -> None:
    rows = 5
    blocks_rows = [[row % 3, 1] for row in range(rows)]
    schedule = index.block_major_schedule(blocks_rows, row_tile=2)
    _require(schedule["n_tiles"] == 3, f"n_tiles {schedule['n_tiles']}")
    records = index.block_major_records(blocks_rows, row_tile=2)
    expected = sorted(
        (row // 2, row, col, block)
        for row, blocks_row in enumerate(blocks_rows)
        for col, block in enumerate(blocks_row)
        if block >= 0
    )
    got = sorted(
        (record["tile"], record["row"], record["col"], record["block"])
        for record in records
    )
    _require(got == expected, "partial last tile entries lost or reordered")
    last_tile_rows = {record["row"] for record in records if record["tile"] == 2}
    _require(last_tile_rows == {4}, f"last tile rows {last_tile_rows}")


def test_block_major_segment_offsets_are_exact() -> None:
    blocks_rows = [[2, -1, 1], [1, 2, 0], [-1, 0, 2], [0, 1, -1]]
    row_tile = 2
    schedule = index.block_major_schedule(blocks_rows, row_tile=row_tile)
    records = index.block_major_records(blocks_rows, row_tile=row_tile)
    offsets = schedule["offsets"]
    n_segments = schedule["n_segments"]
    _require(len(offsets) == n_segments + 1, "offset size")
    _require(offsets[0] == 0 and offsets[-1] == schedule["entries"], "offset ends")
    _require(all(a <= b for a, b in zip(offsets, offsets[1:])), "offset not monotone")
    for key in range(n_segments):
        segment = records[offsets[key]:offsets[key + 1]]
        expected_block = schedule["seg_block"][key]
        expected_tile = schedule["seg_tile"][key]
        _require(
            all(record["block"] == expected_block for record in segment),
            f"segment {key} mixed blocks",
        )
        _require(
            all(record["tile"] == expected_tile for record in segment),
            f"segment {key} mixed tiles",
        )
        _require(
            [record["index"] for record in segment]
            == list(range(offsets[key], offsets[key + 1])),
            f"segment {key} index gap",
        )
        _require(
            all(
                record["key"]
                == expected_tile * schedule["key_bound"] + expected_block
                for record in segment
            ),
            f"segment {key} key mismatch",
        )


def test_block_major_tile_major_segment_order() -> None:
    blocks_rows = [[0, 1], [2, 3], [0, 1], [2, 3]]
    row_tile = 2
    schedule = index.block_major_schedule(blocks_rows, row_tile=row_tile)
    records = index.block_major_records(blocks_rows, row_tile=row_tile)
    expected = [(block, tile) for tile in range(2) for block in range(4)]
    got = list(zip(schedule["seg_block"], schedule["seg_tile"]))
    _require(got == expected, f"segment order {got} != {expected}")
    _require(
        schedule["key_bound"] == 4,
        f"key_bound {schedule['key_bound']}",
    )
    tile0 = [record for record in records if record["tile"] == 0]
    tile1 = [record for record in records if record["tile"] == 1]
    _require(
        records[: len(tile0)] == tile0 and records[len(tile0) :] == tile1,
        "tile 0 and tile 1 records are not contiguous",
    )
    _require(
        all(
            record["key"] == record["tile"] * schedule["key_bound"] + record["block"]
            for record in records
        ),
        "record key is not tile-major",
    )


def test_block_major_same_block_different_tiles() -> None:
    blocks_rows = [[3, 3], [3, 3], [3, 3]]
    schedule = index.block_major_schedule(blocks_rows, row_tile=1)
    records = index.block_major_records(blocks_rows, row_tile=1)
    tiles = [record["tile"] for record in records]
    _require(schedule["n_tiles"] == 3, "tile count")
    _require(tiles == [0, 0, 1, 1, 2, 2], f"tile order {tiles}")
    _require(
        len({record["key"] for record in records}) == 3,
        "same block across tiles did not split into three segments",
    )


def test_block_major_stable_row_major_within_segment() -> None:
    blocks_rows = [[1, 2, 1], [1, 1, 2], [2, 1, 2]]
    records = index.block_major_records(blocks_rows, row_tile=3)
    for key in {record["key"] for record in records}:
        segment = [record for record in records if record["key"] == key]
        _require(
            [(record["row"], record["col"]) for record in segment]
            == sorted((record["row"], record["col"]) for record in segment),
            f"segment {key} is not stable row-major",
        )


def test_block_major_rejections() -> None:
    for row_tile in (0, -1, True, 1.5):
        try:
            index.block_major_schedule([[0]], row_tile=row_tile)
        except ValueError:
            continue
        raise AssertionError(f"accepted row_tile={row_tile!r}")
    try:
        index.block_major_schedule([[0, 1], [2]], row_tile=1)
    except ValueError:
        return
    raise AssertionError("accepted ragged block rows")


def test_window_bucket_order_and_rank_inverse() -> None:
    blocks_rows = [[3, -1, 1, 0, 5, 4], [4, 5, -1, 3, 1, 0]]
    schedule = index.window_block_schedule(blocks_rows, bucket_shift=1)
    _require(schedule["bucket_blocks"] == 2, "bucket width wrong")
    for row, blocks_row in enumerate(blocks_rows):
        sorted_blocks = schedule["sorted_blocks"][row]
        order = schedule["order"][row]
        rank_of_col = schedule["rank_of_col"][row]
        _require(
            sorted(order) == list(range(len(blocks_row))),
            f"row {row}: order is not a bijection",
        )
        _require(
            sorted_blocks == [blocks_row[col] for col in order],
            f"row {row}: sorted blocks do not follow the order",
        )
        for col, rank in enumerate(rank_of_col):
            _require(order[rank] == col, f"row {row}: rank inverse mismatch")
        keys = [
            (block >> 1) if block >= 0 else 3 for block in sorted_blocks
        ]
        _require(keys == sorted(keys), f"row {row}: buckets are not ascending")
        first_padding = next(
            (i for i, block in enumerate(sorted_blocks) if block < 0), len(keys)
        )
        _require(
            all(block < 0 for block in sorted_blocks[first_padding:]),
            f"row {row}: padding is not last",
        )


def test_window_permutation_round_trip() -> None:
    blocks_rows = [[3, -1, 1, 0], [2, 0, 2, 1]]
    schedule = index.window_block_schedule(blocks_rows, bucket_shift=1)
    sorted_scores = []
    for row in range(len(blocks_rows)):
        width = len(blocks_rows[row]) * BLOCK
        sorted_scores.append([rank * BLOCK + off for rank in range(len(blocks_rows[row])) for off in range(BLOCK)])
    permuted = index.permuted_window_scores(
        sorted_scores, schedule["rank_of_col"]
    )
    for row in range(len(blocks_rows)):
        ranks = schedule["rank_of_col"][row]
        for col, rank in enumerate(ranks):
            for off in range(BLOCK):
                _require(
                    permuted[row][col * BLOCK + off] == rank * BLOCK + off,
                    f"row {row} col {col} off {off}: permutation mismatch",
                )


def test_window_permutation_rejects_bad_rank() -> None:
    for bad in ([[8]], [[-1]]):
        try:
            index.permuted_window_scores([[0.0] * (len(bad[0]) * BLOCK)], bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted rank_of_col {bad!r}")


def _independent_blocks(rows: int, n_blocks: int, pool: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    table = []
    for _ in range(rows):
        row = [rng.randrange(pool) for _ in range(n_blocks)]
        row[-1] = pool - 1  # adapter's newest block
        table.append(row)
    return table


def test_window_alignment_aligned() -> None:
    rows = 16
    n_blocks = 2_048
    table = [list(range(n_blocks)) for _ in range(rows)]
    stats = index.window_alignment(table, bucket_shift=8, bn=256)
    _require(stats["n_windows"] == 64, f"windows {stats['n_windows']}")
    _require(
        stats["exact_windows"] == stats["n_windows"],
        f"aligned exact {stats['exact_windows']}/{stats['n_windows']}",
    )
    _require(abs(stats["mean_jaccard"] - 1.0) < 1e-12, "aligned Jaccard")
    _require(
        abs(stats["mean_buckets_per_row_window"] - 1.0) < 1e-12,
        "aligned buckets per window",
    )


def test_window_alignment_independent_is_partial() -> None:
    rows = 64
    table = _independent_blocks(rows, 2_048, 16_384, seed=1234)
    stats = index.window_alignment(table, bucket_shift=8, bn=256)
    _require(
        stats["exact_windows"] < stats["n_windows"],
        f"independent exact {stats['exact_windows']}/{stats['n_windows']}",
    )
    _require(
        0.4 < stats["mean_jaccard"] < 0.95,
        f"independent Jaccard {stats['mean_jaccard']}",
    )
    _require(
        1.0 <= stats["mean_buckets_per_row_window"] <= 3.5,
        f"independent buckets/window {stats['mean_buckets_per_row_window']}",
    )
    _require(
        stats["mean_distinct_buckets_per_window"] >= 3.0,
        f"independent distinct buckets {stats['mean_distinct_buckets_per_window']}",
    )


def test_window_none_shift_sorts_by_block_with_padding_last() -> None:
    blocks_rows = [[3, -1, 1, 0], [4, 5, -1, 3]]
    schedule = index.window_block_schedule(blocks_rows, bucket_shift=None)
    _require(schedule["bucket_shift"] == -1, "None shift marker")
    _require(schedule["bucket_blocks"] == 0, "None bucket width")
    for row, blocks_row in enumerate(blocks_rows):
        sorted_blocks = schedule["sorted_blocks"][row]
        real = sorted(block for block in blocks_row if block >= 0)
        _require(
            sorted_blocks[: len(real)] == real,
            f"row {row}: raw block sort {sorted_blocks}",
        )
        _require(
            all(block < 0 for block in sorted_blocks[len(real) :]),
            f"row {row}: padding is not last",
        )
        order = schedule["order"][row]
        rank = schedule["rank_of_col"][row]
        for col, value in enumerate(rank):
            _require(order[value] == col, f"row {row}: inverse mismatch")


def test_window_alignment_rejections() -> None:
    for bn in (0, -8, 7, True):
        try:
            index.window_alignment([[0]], bucket_shift=8, bn=bn)
        except ValueError:
            continue
        raise AssertionError(f"accepted bn={bn!r}")
    try:
        index.window_alignment([], bucket_shift=8, bn=256)
    except ValueError:
        return
    raise AssertionError("accepted an empty block table")


def test_window_bucket_rejections() -> None:
    for shift in (-1, True, 1.5):
        try:
            index.window_block_schedule([[0]], bucket_shift=shift)
        except ValueError:
            continue
        raise AssertionError(f"accepted bucket_shift={shift!r}")
    try:
        index.window_block_schedule([[0, 1], [2]], bucket_shift=1)
    except ValueError:
        return
    raise AssertionError("accepted ragged block rows")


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
    test_block_major_groups_unsorted_blocks,
    test_block_major_duplicates_all_entries,
    test_block_major_padding_has_no_entry,
    test_block_major_short_rows_partial_newest,
    test_block_major_rows_not_divisible_by_tile,
    test_block_major_segment_offsets_are_exact,
    test_block_major_tile_major_segment_order,
    test_block_major_same_block_different_tiles,
    test_block_major_stable_row_major_within_segment,
    test_block_major_rejections,
    test_window_bucket_order_and_rank_inverse,
    test_window_permutation_round_trip,
    test_window_permutation_rejects_bad_rank,
    test_window_bucket_rejections,
    test_window_alignment_aligned,
    test_window_alignment_independent_is_partial,
    test_window_none_shift_sorts_by_block_with_padding_last,
    test_window_alignment_rejections,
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
