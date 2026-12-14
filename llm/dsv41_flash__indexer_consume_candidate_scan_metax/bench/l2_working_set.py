#!/usr/bin/env python3
"""Synthetic K working-set model for the candidate-only consume score.

Each compressed position is a 132-byte record (128 int8 payload bytes plus one
fp32 scale). One candidate block is eight positions (1,056 bytes), and one
query row's candidate view is 2,048 blocks (2,162,688 bytes). The deployed
full-width kernel reuses each K tile across query rows; the candidate kernel
gathers its own block table per row, so the BM-row group working set is the
union of the rows' block sets.

This model reports the union bytes under three overlap regimes and the largest
BM that fits the card's 8 MiB L2. It is **synthetic and modeled**: it uses a
measured copy-bandwidth ceiling only to translate bytes into a lower-bound
time, and it makes no speedup claim. The real overlap must be measured on
production block tables in the standalone A/B.
"""
from __future__ import annotations

import argparse
import math
import sys

POSITION_BYTES = 132  # 128 int8 payload + 4 fp32 scale
BLOCK_SIZE = 8
BLOCK_BYTES = BLOCK_SIZE * POSITION_BYTES  # 1,056
BLOCKS_PER_ROW = 2_048
ROW_BYTES = BLOCKS_PER_ROW * BLOCK_BYTES  # 2,162,688
L2_BYTES = 8 * 1024 * 1024  # 8 MiB, C500 family (wiki hardware note)
HEAD_MACS_PER_POSITION = 32 * 128
COPY_BANDWIDTH_GBPS = 1300.0  # measured copy ceiling range 1300-1333 GB/s
POOL_BLOCKS_128K = 131_072 // BLOCK_SIZE  # 16,384 blocks visible at 128K


def full_overlap_union_bytes(bm: int) -> int:
    """All rows share the same block set."""
    if bm <= 0:
        raise ValueError("bm must be positive")
    return ROW_BYTES


def partial_overlap_union_bytes(bm: int, overlap_fraction: float) -> int:
    """Each additional row reuses ``overlap_fraction`` of the union."""
    if bm <= 0:
        raise ValueError("bm must be positive")
    if not 0.0 <= overlap_fraction <= 1.0:
        raise ValueError("overlap_fraction must be in [0, 1]")
    return int(round(ROW_BYTES * (1.0 + (bm - 1) * (1.0 - overlap_fraction))))


def independent_union_blocks(
    bm: int,
    pool_blocks: int = POOL_BLOCKS_128K,
    row_blocks: int = BLOCKS_PER_ROW,
) -> float:
    """Expected distinct blocks for BM independent rows.

    Each row chooses ``row_blocks`` **distinct** blocks uniformly from the
    pool; rows are independent. Drawing without replacement inside a row is
    what makes ``BM=1`` equal exactly ``row_blocks``; sampling each slot with
    replacement would understate the union by about 6%.
    """
    if bm <= 0 or pool_blocks <= 0 or row_blocks <= 0:
        raise ValueError("bm, pool_blocks, and row_blocks must be positive")
    if row_blocks > pool_blocks:
        raise ValueError("row_blocks cannot exceed pool_blocks")
    return pool_blocks * (1.0 - (1.0 - row_blocks / pool_blocks) ** bm)


def independent_union_bytes(
    bm: int,
    pool_blocks: int = POOL_BLOCKS_128K,
    row_blocks: int = BLOCKS_PER_ROW,
) -> int:
    return int(round(independent_union_blocks(bm, pool_blocks, row_blocks) * BLOCK_BYTES))


def max_bm_fitting(union_bytes_fn, l2_bytes: int = L2_BYTES, max_bm: int = 4096) -> int:
    """Largest power-of-two BM whose group union fits L2 (0 when none fits)."""
    best = 0
    bm = 1
    while bm <= max_bm:
        if union_bytes_fn(bm) <= l2_bytes:
            best = bm
            bm *= 2
        else:
            break
    return best


def modeled_traffic_seconds(
    rows: int,
    bm: int,
    union_bytes: int,
    bandwidth_gbps: float = COPY_BANDWIDTH_GBPS,
) -> float:
    """Modeled lower-bound time to stream the grouped K unions."""
    if rows <= 0 or bm <= 0:
        raise ValueError("rows and bm must be positive")
    groups = math.ceil(rows / bm)
    return groups * union_bytes / (bandwidth_gbps * 1e9)


def arithmetic_intensity() -> tuple[float, float]:
    """MACs per K byte: payload-only and including the fp32 scale."""
    return (
        HEAD_MACS_PER_POSITION / 128.0,
        HEAD_MACS_PER_POSITION / POSITION_BYTES,
    )


def report_rows(rows: int = 1024) -> list[tuple]:
    scenarios = [
        ("full_overlap", full_overlap_union_bytes),
        ("partial_0.5", lambda bm: partial_overlap_union_bytes(bm, 0.5)),
        ("partial_0.75", lambda bm: partial_overlap_union_bytes(bm, 0.75)),
        ("independent_128k_pool", independent_union_bytes),
    ]
    table = []
    for name, fn in scenarios:
        for bm in (1, 2, 4, 8, 16):
            union = fn(bm)
            table.append(
                (
                    name,
                    bm,
                    union,
                    union / (1024 * 1024),
                    union <= L2_BYTES,
                    modeled_traffic_seconds(rows, bm, union) * 1e3,
                )
            )
    return table


def render_markdown(rows: int = 1024) -> str:
    table = report_rows(rows)
    payload_intensity, record_intensity = arithmetic_intensity()
    lines = [
        "# Synthetic L2 working-set model — candidate-only consume score",
        "",
        "Status: **modeled, not measured.** No speedup is claimed. The overlap",
        "fractions and the 128K block pool are synthetic; the production block-table",
        "overlap must be measured in the standalone A/B.",
        "",
        "Constants:",
        "",
        f"- position record: {POSITION_BYTES} B (128 int8 payload + 4 B fp32 scale)",
        f"- block: {BLOCK_SIZE} positions = {BLOCK_BYTES} B",
        f"- row candidate set: {BLOCKS_PER_ROW} blocks = {ROW_BYTES} B "
        f"({ROW_BYTES / (1024 * 1024):.3f} MiB)",
        f"- L2: {L2_BYTES} B ({L2_BYTES // (1024 * 1024)} MiB)",
        f"- arithmetic intensity: {payload_intensity:.2f} MACs per payload byte, "
        f"{record_intensity:.2f} MACs per record byte",
        f"- modeled bandwidth ceiling: {COPY_BANDWIDTH_GBPS:.0f} GB/s "
        "(measured copy range 1300-1333 GB/s)",
        "",
        f"## Group union for {rows} rows",
        "",
        "| scenario | BM | union bytes | union MiB | fits 8 MiB L2 | modeled stream ms |",
        "|---|---:|---:|---:|:---:|---:|",
    ]
    for name, bm, union, mib, fits, ms in table:
        lines.append(
            f"| {name} | {bm} | {union} | {mib:.3f} | {'yes' if fits else 'no'} | {ms:.3f} |"
        )
    best = {
        "full_overlap": max_bm_fitting(
            full_overlap_union_bytes, max_bm=min(rows, 4096)
        ),
        "partial_0.5": max_bm_fitting(lambda bm: partial_overlap_union_bytes(bm, 0.5)),
        "partial_0.75": max_bm_fitting(lambda bm: partial_overlap_union_bytes(bm, 0.75)),
        "independent_128k_pool": max_bm_fitting(independent_union_bytes),
    }
    lines.extend(
        [
            "",
            "Largest power-of-two BM that fits the 8 MiB L2:",
            "",
            *[f"- {name}: BM={bm}" for name, bm in best.items()],
            "",
            "The modeled stream time is a lower bound on K traffic only; it excludes",
            "the int8 MMA, the epilogue, the gather indexing, and launch overhead. It",
            "is not a candidate latency and must not be promoted as one.",
            "",
        ]
    )
    return "\n".join(lines)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def self_test() -> int:
    checks = 0
    failures = 0

    def check(name: str, condition: bool) -> None:
        nonlocal checks, failures
        checks += 1
        if condition:
            print(f"PASS {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    check("block_bytes", BLOCK_BYTES == 8 * 132 == 1056)
    check("row_bytes", ROW_BYTES == 2048 * BLOCK_BYTES == 2_162_688)
    check("l2_bytes", L2_BYTES == 8 * 1024 * 1024)
    check("full_overlap_constant", full_overlap_union_bytes(1) == full_overlap_union_bytes(16))
    check(
        "partial_single_row",
        partial_overlap_union_bytes(1, 0.5) == ROW_BYTES,
    )
    check(
        "partial_two_rows_half",
        partial_overlap_union_bytes(2, 0.5) == int(round(ROW_BYTES * 1.5)),
    )
    independent = [independent_union_bytes(bm) for bm in (1, 2, 4, 8, 16)]
    check("independent_monotonic", all(a < b for a, b in zip(independent, independent[1:])))
    check(
        "independent_saturates",
        independent_union_blocks(1 << 20) <= POOL_BLOCKS_128K * BLOCK_BYTES,
    )
    check("independent_bm1_equals_row", independent_union_bytes(1) == ROW_BYTES)
    check("independent_bm2_bytes", independent_union_bytes(2) == 4_055_040)
    check("independent_bm4_bytes", independent_union_bytes(4) == 7_159_680)
    check("independent_bm8_exceeds_l2", independent_union_bytes(8) > L2_BYTES)
    check("max_bm_full", max_bm_fitting(full_overlap_union_bytes, max_bm=64) == 64)
    check(
        "max_bm_partial_half",
        max_bm_fitting(lambda bm: partial_overlap_union_bytes(bm, 0.5)) == 4,
    )
    check("max_bm_independent", max_bm_fitting(independent_union_bytes) == 4)
    payload_intensity, record_intensity = arithmetic_intensity()
    check("intensity_payload", abs(payload_intensity - 32.0) < 1e-9)
    check(
        "intensity_record",
        abs(record_intensity - HEAD_MACS_PER_POSITION / POSITION_BYTES) < 1e-9,
    )
    seconds = modeled_traffic_seconds(1024, 1, ROW_BYTES)
    check("traffic_positive", seconds > 0)
    check(
        "traffic_reuse",
        modeled_traffic_seconds(1024, 4, independent_union_bytes(4))
        < modeled_traffic_seconds(1024, 1, ROW_BYTES),
    )
    print(f"{checks - failures}/{checks} model checks passed")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    text = render_markdown(args.rows)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"wrote {args.output}")
    else:
        print(text)

    report_rows(args.rows)
    print(
        "largest BM fitting 8 MiB L2: "
        f"full={max_bm_fitting(full_overlap_union_bytes, max_bm=min(args.rows, 4096))} "
        f"partial_0.5={max_bm_fitting(lambda bm: partial_overlap_union_bytes(bm, 0.5))} "
        f"partial_0.75={max_bm_fitting(lambda bm: partial_overlap_union_bytes(bm, 0.75))} "
        f"independent={max_bm_fitting(independent_union_bytes)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
