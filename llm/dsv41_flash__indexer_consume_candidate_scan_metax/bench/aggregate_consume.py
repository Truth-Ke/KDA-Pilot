#!/usr/bin/env python3
"""Chunked aggregate model for the 128K prefill consume pass.

The production prefill arrives in 8,368-token chunks. For a from-scratch
131,072-row request, chunk ``c`` covers rows ``[start, end)`` and every row in
the chunk sees a causal window ending at the chunk end; the request-level gate
``2 * candidate_width <= lc_max`` is applied per chunk (``lc_max = end``).
Early chunks are ineligible and keep the full-width score; later chunks take
the candidate path.

The model reports the full-width work ``Σ rows × lc_row``, the candidate work
``Σ rows × 16,384`` on eligible chunks, the aggregate work reduction, and the
work-weighted aggregate speedup for a per-call operator speedup ``S``. It also
reports the minimum ``S`` needed to reach the 1.5x aggregate gate. Synthetic
timings can be supplied to check the weighting; no measurement is produced.
"""
from __future__ import annotations

import argparse
import math
import sys

TOTAL_ROWS = 131_072
CHUNK_ROWS = 8_368
CANDIDATE_WIDTH = 16_384
GATE_FACTOR = 2
TARGET_AGGREGATE_SPEEDUP = 1.5


def chunks(total_rows: int = TOTAL_ROWS, chunk_rows: int = CHUNK_ROWS):
    if total_rows <= 0 or chunk_rows <= 0:
        raise ValueError("total_rows and chunk_rows must be positive")
    out = []
    start = 0
    while start < total_rows:
        end = min(start + chunk_rows, total_rows)
        out.append((start, end))
        start = end
    return out


def chunk_full_work(start: int, end: int) -> int:
    """Σ rows × lc_row for rows in [start, end) with lc_row = start+1..end."""
    rows = end - start
    return rows * (start + 1 + end) // 2


def chunk_eligible(end: int) -> bool:
    return GATE_FACTOR * CANDIDATE_WIDTH <= end


def model(operator_speedup: float, total_rows: int = TOTAL_ROWS, chunk_rows: int = CHUNK_ROWS):
    if operator_speedup <= 0:
        raise ValueError("operator_speedup must be positive")
    table = []
    full_work = 0
    candidate_work = 0
    ineligible_work = 0
    eligible_work = 0
    eligible_chunks = 0
    for start, end in chunks(total_rows, chunk_rows):
        rows = end - start
        work = chunk_full_work(start, end)
        eligible = chunk_eligible(end)
        chunk_candidate_work = rows * CANDIDATE_WIDTH if eligible else work
        full_work += work
        candidate_work += chunk_candidate_work
        if eligible:
            eligible_chunks += 1
            eligible_work += work
        else:
            ineligible_work += work
        table.append(
            {
                "chunk": len(table),
                "start": start,
                "end": end,
                "rows": rows,
                "lc_max": end,
                "eligible": eligible,
                "full_work": work,
                "candidate_work": chunk_candidate_work,
                "reduction": work / chunk_candidate_work,
            }
        )
    if candidate_work <= 0:
        raise ValueError("candidate work is zero")
    aggregate_reduction = full_work / candidate_work
    aggregate_speedup = full_work / (
        ineligible_work + eligible_work / operator_speedup
    )
    required = required_speedup_for_target(full_work, ineligible_work, eligible_work)
    return {
        "chunks": table,
        "chunk_count": len(table),
        "eligible_chunks": eligible_chunks,
        "eligible_rows": sum(row["rows"] for row in table if row["eligible"]),
        "full_work": full_work,
        "candidate_work": candidate_work,
        "ineligible_work": ineligible_work,
        "eligible_work": eligible_work,
        "aggregate_reduction": aggregate_reduction,
        "operator_speedup": operator_speedup,
        "aggregate_speedup": aggregate_speedup,
        "target": TARGET_AGGREGATE_SPEEDUP,
        "meets_target": aggregate_speedup >= TARGET_AGGREGATE_SPEEDUP,
        "required_operator_speedup": required,
    }


def required_speedup_for_target(
    full_work: float, ineligible_work: float, eligible_work: float,
    target: float = TARGET_AGGREGATE_SPEEDUP,
) -> float:
    """Minimum per-call S such that full / (ineligible + eligible/S) >= target."""
    if eligible_work <= 0:
        return math.inf
    budget = full_work / target
    remaining = budget - ineligible_work
    if remaining <= 0:
        return math.inf
    return eligible_work / remaining


def aggregate_from_times(baseline_us: list[float], candidate_us: list[float]) -> dict:
    """Work-weighted aggregate from synthetic per-chunk times (no measurement)."""
    if len(baseline_us) != len(candidate_us) or not baseline_us:
        raise ValueError("times must be non-empty and equal length")
    if any(value <= 0 for value in baseline_us + candidate_us):
        raise ValueError("times must be positive")
    total_baseline = sum(baseline_us)
    total_candidate = sum(candidate_us)
    return {
        "total_baseline_us": total_baseline,
        "total_candidate_us": total_candidate,
        "aggregate_speedup": total_baseline / total_candidate,
    }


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

    chunk_list = chunks()
    check("chunk_count", len(chunk_list) == 16)
    check("chunk_rows_sum", sum(end - start for start, end in chunk_list) == TOTAL_ROWS)
    check(
        "chunk_contiguous",
        all(chunk_list[i][1] == chunk_list[i + 1][0] for i in range(len(chunk_list) - 1)),
    )
    check(
        "first_three_ineligible",
        all(not chunk_eligible(end) for _, end in chunk_list[:3]),
    )
    check("fourth_eligible", chunk_eligible(chunk_list[3][1]))
    result = model(operator_speedup=2.0)
    check("eligible_chunks_13", result["eligible_chunks"] == 13)
    check("eligible_rows_105968", result["eligible_rows"] == 105_968)
    check(
        "full_work_triangular",
        result["full_work"] == TOTAL_ROWS * (TOTAL_ROWS + 1) // 2,
    )
    check("aggregate_reduction_band", 4.0 <= result["aggregate_reduction"] <= 4.3)
    check("speedup_at_1_is_1", abs(model(1.0)["aggregate_speedup"] - 1.0) < 1e-12)
    check(
        "speedup_monotonic",
        model(3.0)["aggregate_speedup"] > model(2.0)["aggregate_speedup"],
    )
    check("meets_at_2", model(2.0)["meets_target"] is True)
    check("fails_at_1p2", model(1.2)["meets_target"] is False)
    check(
        "required_speedup_consistent",
        abs(
            model(model(2.0)["required_operator_speedup"])["aggregate_speedup"]
            - TARGET_AGGREGATE_SPEEDUP
        )
        < 1e-9,
    )
    synthetic = aggregate_from_times([10.0, 10.0], [10.0, 5.0])
    check(
        "synthetic_time_weighting",
        abs(synthetic["aggregate_speedup"] - 20.0 / 15.0) < 1e-12,
    )
    print(f"{checks - failures}/{checks} aggregate checks passed")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator-speedup", type=float, default=2.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()

    result = model(args.operator_speedup)
    print(
        "chunk start end rows lc_max eligible full_work candidate_work reduction"
    )
    for row in result["chunks"]:
        print(
            f"{row['chunk']:>2} {row['start']:>6} {row['end']:>6} {row['rows']:>5} "
            f"{row['lc_max']:>6} {str(row['eligible']):>8} {row['full_work']:>12} "
            f"{row['candidate_work']:>14} {row['reduction']:.3f}"
        )
    print(
        f"chunks={result['chunk_count']} eligible={result['eligible_chunks']} "
        f"eligible_rows={result['eligible_rows']}"
    )
    print(
        f"full_work={result['full_work']} candidate_work={result['candidate_work']} "
        f"aggregate_reduction={result['aggregate_reduction']:.4f}"
    )
    print(
        f"operator_speedup={result['operator_speedup']:.3f} "
        f"aggregate_speedup={result['aggregate_speedup']:.4f} "
        f"target={result['target']} meets={result['meets_target']}"
    )
    print(
        f"required_operator_speedup_for_{result['target']}x="
        f"{result['required_operator_speedup']:.4f}"
    )
    return 0 if result["meets_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
