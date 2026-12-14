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
        rows.append(
            {
                "id": chunk["id"],
                "chunk_index": chunk["chunk_index"],
                "start": chunk["start"],
                "end": chunk["end"],
                "eligible": bool(chunk.get("eligible")),
                "schedule": chunk.get("candidate_schedule"),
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
    oracle_event = _ratio(
        baseline_event, [min(b, c) for b, c in zip(baseline_event, candidate_event)]
    )
    oracle_wall = _ratio(
        baseline_wall, [min(b, c) for b, c in zip(baseline_wall, candidate_wall)]
    )
    thresholds = []
    for threshold in THRESHOLDS:
        selected_event = []
        selected_wall = []
        for chunk, be, ce, bw, cw in zip(
            chunks, baseline_event, candidate_event, baseline_wall, candidate_wall
        ):
            use_candidate = bool(chunk.get("eligible")) and int(chunk["end"]) >= threshold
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
        (row["end"] for row in rows if row["eligible"] and row["wall_speedup"] >= 1.0),
        None,
    )
    return {
        "event": "dispatch_analysis",
        "source": "measured aggregate chunks; analysis only, not a new run",
        "measured_event_speedup": measured_event,
        "measured_wall_speedup": measured_wall,
        "oracle_min_dispatch_event_speedup": oracle_event,
        "oracle_min_dispatch_wall_speedup": oracle_wall,
        "wall_parity_lc": parity,
        "thresholds": thresholds,
        "chunks": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    text = args.aggregate.read_text(encoding="utf-8").strip()
    record = json.loads(text.splitlines()[-1])
    report = analyse(record)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
