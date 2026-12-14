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
    """Report the measured policy, hard-eligible oracle, and lc thresholds.

    Estimator convention:
      * ``measured_*`` is the aggregate record's candidate-side estimator
        (each chunk's candidate-arm sample, including the harness fallback
        re-measurement on the candidate side).
      * ``policy_*`` applies the record's actual dispatch paths: candidate
        chunks use the candidate arm, every fallback chunk uses the deployed
        baseline arm. This is the production estimator for the recorded
        ``dispatch_min_lc``.
      * The oracle is a counterfactual over hard-eligible chunks: each may
        take the better of its baseline and candidate arms; hard-ineligible
        chunks must keep the deployed baseline.
    """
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
        lc_max = int(chunk.get("lc_max", chunk["end"]))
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
                "dispatch_min_lc": int(chunk.get("candidate_dispatch_min_lc", 0)),
                "baseline_event_us": be,
                "candidate_event_us": ce,
                "event_speedup": be / ce if ce else 0.0,
                "baseline_wall_us": bw,
                "candidate_wall_us": cw,
                "wall_speedup": bw / cw if cw else 0.0,
            }
        )
    measured_event = float(
        record.get("aggregate_speedup_event", _ratio(baseline_event, candidate_event))
    )
    measured_wall = float(
        record.get("aggregate_speedup_wall", _ratio(baseline_wall, candidate_wall))
    )

    def oracle(chunk, baseline, candidate):
        # Only hard-eligible chunks are part of the dispatch opportunity;
        # a hard-ineligible request must keep the deployed baseline.
        hard = chunk.get(
            "candidate_hard_eligible", chunk.get("eligible")
        )
        return min(baseline, candidate) if hard else baseline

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
    policy_event = _ratio(
        baseline_event,
        [
            ce if row["dispatch_path"] == "candidate" else be
            for row, be, ce in zip(rows, baseline_event, candidate_event)
        ],
    )
    policy_wall = _ratio(
        baseline_wall,
        [
            cw if row["dispatch_path"] == "candidate" else bw
            for row, bw, cw in zip(rows, baseline_wall, candidate_wall)
        ],
    )
    thresholds = []
    for threshold in THRESHOLDS:
        selected_event = []
        selected_wall = []
        for chunk, be, ce, bw, cw in zip(
            chunks, baseline_event, candidate_event, baseline_wall, candidate_wall
        ):
            lc_max = int(chunk.get("lc_max", chunk["end"]))
            hard = bool(
                chunk.get("candidate_hard_eligible", chunk.get("eligible"))
            )
            use_candidate = hard and lc_max >= threshold
            selected_event.append(ce if use_candidate else be)
            selected_wall.append(cw if use_candidate else bw)
        thresholds.append(
            {
                "min_lc": threshold,
                "event_speedup": _ratio(baseline_event, selected_event),
                "wall_speedup": _ratio(baseline_wall, selected_wall),
            }
        )
    hard_rows = [row for row in rows if row["hard_eligible"]]
    first_win = next(
        (row["lc_max"] for row in hard_rows if row["wall_speedup"] >= 1.0),
        None,
    )
    consistent = None
    for row in reversed(hard_rows):
        if row["wall_speedup"] <= 1.01:
            break
        consistent = row["lc_max"]
    dispatch_min_lc_values = sorted(
        {row["dispatch_min_lc"] for row in rows}
    )
    dispatch_mix: dict[str, int] = {}
    for row in rows:
        dispatch_mix[row["dispatch_path"]] = (
            dispatch_mix.get(row["dispatch_path"], 0) + 1
        )
    return {
        "event": "dispatch_analysis",
        "source": "measured aggregate chunks; analysis only, not a new run",
        "estimator_note": (
            "measured_* is the record's candidate-side aggregate; policy_* "
            "uses the deployed baseline for fallback_* chunks and the "
            "candidate arm for candidate chunks; oracle is the hard-eligible "
            "per-chunk min over both arms with hard-ineligible chunks kept "
            "on the baseline"
        ),
        "dispatch_mix": dispatch_mix,
        "plan_dispatch_min_lc": (
            dispatch_min_lc_values[0] if len(dispatch_min_lc_values) == 1 else None
        ),
        "measured_event_speedup": measured_event,
        "measured_wall_speedup": measured_wall,
        "policy_event_speedup": policy_event,
        "policy_wall_speedup": policy_wall,
        "oracle_min_dispatch_event_speedup": oracle_event,
        "oracle_min_dispatch_wall_speedup": oracle_wall,
        "first_hard_eligible_win_lc": first_win,
        "first_consistent_win_lc": consistent,
        "wall_parity_lc": first_win,
        "wall_parity_definition": (
            "first hard-eligible chunk with wall speedup >= 1.0; "
            "first_consistent_win_lc is the start of the winning suffix "
            "with wall speedup > 1.01"
        ),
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

    def chunk(index, end, lc_max, hard, eligible, path, baseline, candidate):
        return {
            "id": f"c{index}",
            "chunk_index": index,
            "start": max(0, end - 1000),
            "end": end,
            "lc_max": lc_max,
            "eligible": eligible,
            "candidate_hard_eligible": hard,
            "candidate_dispatch_path": path,
            "candidate_dispatch_min_lc": 70_000,
            "candidate_schedule": "per_row_identity" if hard else "none",
            "baseline_median_us": baseline,
            "candidate_effective_median_us": candidate,
            "baseline_wall_median_us": baseline,
            "candidate_wall_median_us": candidate,
        }

    record = {
        "chunks": [
            chunk(0, 50_000, 50_000, False, False, "fallback_ineligible", 10.0, 12.0),
            # hard-eligible but plan fallback: the candidate wins here, so a
            # plan-eligible mask would wrongly keep the baseline.
            chunk(1, 55_000, 60_000, True, False, "fallback_dispatch", 10.05, 10.0),
            chunk(2, 80_000, 80_000, True, True, "candidate", 30.0, 15.0),
        ]
    }
    report = analyse(record)
    check(
        "measured_candidate_side",
        abs(report["measured_wall_speedup"] - 50.05 / 37.0) < 1e-12,
    )
    check(
        "hard_eligible_oracle_includes_plan_fallback",
        abs(report["oracle_min_dispatch_wall_speedup"] - 50.05 / 35.0) < 1e-12,
    )
    check(
        "policy_estimator_uses_baseline_for_fallback",
        abs(report["policy_wall_speedup"] - 50.05 / 35.05) < 1e-12,
    )
    thresholds = {row["min_lc"]: row for row in report["thresholds"]}
    check(
        "threshold_50k_uses_lc_max",
        abs(thresholds[50_000]["wall_speedup"] - 50.05 / 35.0) < 1e-12,
    )
    check(
        "threshold_60k_keys_on_lc_max_not_end",
        abs(thresholds[60_000]["wall_speedup"] - 50.05 / 35.0) < 1e-12,
    )
    check(
        "threshold_70k",
        abs(thresholds[70_000]["wall_speedup"] - 50.05 / 35.05) < 1e-12,
    )
    check("first_hard_eligible_win", report["first_hard_eligible_win_lc"] == 60_000)
    check("first_consistent_win", report["first_consistent_win_lc"] == 80_000)
    check("parity_alias", report["wall_parity_lc"] == 60_000)
    check(
        "dispatch_mix",
        report["dispatch_mix"]
        == {"candidate": 1, "fallback_dispatch": 1, "fallback_ineligible": 1},
    )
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
