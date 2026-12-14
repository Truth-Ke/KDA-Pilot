#!/usr/bin/env python3
"""Per-regime dispatch bound from a measured aggregate consume record.

The candidate only wins once the request-level ``lc`` is large enough that
the deployed baseline's full-width work exceeds the candidate's fixed
per-call cost. This script reads the per-chunk medians of a measured
aggregate record and reports:

  * each chunk's measured event/wall speedup;
  * the oracle ``min(baseline, candidate)`` bound (uses each chunk's actual
    times, so it is an upper bound on any dispatch);
  * a set of production ``lc >= T`` thresholds, where chunks below ``T`` use
    the deployed baseline and the rest use the candidate.

It is an analysis of already-measured times, not a new benchmark run. Wall
latency is the judging metric; event is reported alongside.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

THRESHOLDS = (50_000, 60_000, 70_000, 80_000, 90_000, 100_000, 110_000)


def _ratio(baseline: list[float], candidate: list[float]) -> float:
    return sum(baseline) / sum(candidate) if sum(candidate) else 0.0


def analyse(record: dict) -> dict:
    chunks = record.get("chunks") or []
    if not chunks:
        raise ValueError("aggregate record has no chunks")
    baseline_event = [float(c["baseline_median_us"]) for c in chunks]
    candidate_event = [float(c["candidate_effective_median_us"]) for c in chunks]
    baseline_wall = [float(c["baseline_wall_median_us"]) for c in chunks]
    candidate_wall = [float(c["candidate_wall_median_us"]) for c in chunks]
    rows = []
    for chunk, be, ce, bw, cw in zip(
        chunks, baseline_event, candidate_event, baseline_wall, candidate_wall
    ):
        lc_max = int(chunk["end"])
        rows.append(
            {
                "id": chunk["id"],
                "chunk_index": chunk["chunk_index"],
                "start": chunk["start"],
                "end": chunk["end"],
                "lc_max": lc_max,
                "eligible": bool(chunk.get("eligible")),
                "hard_eligible": bool(
                    chunk.get("candidate_hard_eligible", chunk.get("eligible"))
                ),
                "schedule": chunk.get("candidate_schedule"),
                "dispatch_path": chunk.get("candidate_dispatch_path", "unknown"),
                "baseline_event_us": be,
                "candidate_event_us": ce,
                "event_speedup": be / ce if ce else 0.0,
                "baseline_wall_us": bw,
                "candidate_wall_us": cw,
                "wall_speedup": bw / cw if cw else 0.0,
            }
        )
    measured_event = _ratio(baseline_event, candidate_event)
    measured_wall = _ratio(baseline_wall, candidate_wall)

    def oracle(chunk, baseline, candidate):
        # Ineligible chunks must keep the deployed path; only hard-eligible
        # chunks are part of the dispatch opportunity.
        return min(baseline, candidate) if chunk.get("eligible") else baseline

    oracle_event = _ratio(
        baseline_event,
        [
            oracle(chunk, b, c)
            for chunk, b, c in zip(chunks, baseline_event, candidate_event)
        ],
    )
    oracle_wall = _ratio(
        baseline_wall,
        [
            oracle(chunk, b, c)
            for chunk, b, c in zip(chunks, baseline_wall, candidate_wall)
        ],
    )
    thresholds = []
    for threshold in THRESHOLDS:
        selected_event = []
        selected_wall = []
        for chunk, be, ce, bw, cw in zip(
            chunks, baseline_event, candidate_event, baseline_wall, candidate_wall
        ):
            lc_max = int(chunk["end"])
            use_candidate = bool(chunk.get("eligible")) and lc_max >= threshold
            selected_event.append(ce if use_candidate else be)
            selected_wall.append(cw if use_candidate else bw)
        thresholds.append(
            {
                "min_lc": threshold,
                "event_speedup": _ratio(baseline_event, selected_event),
                "wall_speedup": _ratio(baseline_wall, selected_wall),
            }
        )
    parity = next(
        (
            row["lc_max"]
            for row in rows
            if row["eligible"] and row["wall_speedup"] >= 1.0
        ),
        None,
    )
    dispatch_mix: dict[str, int] = {}
    for row in rows:
        dispatch_mix[row["dispatch_path"]] = (
            dispatch_mix.get(row["dispatch_path"], 0) + 1
        )
    return {
        "event": "dispatch_analysis",
        "source": "measured aggregate chunks; analysis only, not a new run",
        "dispatch_mix": dispatch_mix,
        "measured_event_speedup": measured_event,
        "measured_wall_speedup": measured_wall,
        "oracle_min_dispatch_event_speedup": oracle_event,
        "oracle_min_dispatch_wall_speedup": oracle_wall,
        "wall_parity_lc": parity,
        "thresholds": thresholds,
        "chunks": rows,
    }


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

    def chunk(index, end, eligible, baseline, candidate):
        return {
            "id": f"c{index}",
            "chunk_index": index,
            "start": end - 1000,
            "end": end,
            "eligible": eligible,
            "candidate_schedule": "per_row_identity" if eligible else "none",
            "baseline_median_us": baseline,
            "candidate_effective_median_us": candidate,
            "baseline_wall_median_us": baseline,
            "candidate_wall_median_us": candidate,
        }

    record = {
        "chunks": [
            chunk(0, 50_000, False, 10.0, 10.0),
            chunk(1, 70_000, True, 20.0, 25.0),
            chunk(2, 80_000, True, 30.0, 15.0),
        ]
    }
    report = analyse(record)
    check(
        "measured_wall",
        abs(report["measured_wall_speedup"] - 60.0 / 50.0) < 1e-12,
    )
    check(
        "oracle_excludes_ineligible",
        abs(report["oracle_min_dispatch_wall_speedup"] - 60.0 / 45.0) < 1e-12,
    )
    thresholds = {row["min_lc"]: row for row in report["thresholds"]}
    check(
        "threshold_70k",
        abs(thresholds[70_000]["wall_speedup"] - 60.0 / 50.0) < 1e-12,
    )
    check(
        "threshold_80k",
        abs(thresholds[80_000]["wall_speedup"] - 60.0 / 45.0) < 1e-12,
    )
    check("parity_lc", report["wall_parity_lc"] == 80_000)
    print(f"{checks - failures}/{checks} dispatch-analysis checks passed")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.aggregate is None or args.out is None:
        parser.error("--aggregate and --out are required unless --self-test")
    text = args.aggregate.read_text(encoding="utf-8").strip()
    record = json.loads(text.splitlines()[-1])
    report = analyse(record)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
