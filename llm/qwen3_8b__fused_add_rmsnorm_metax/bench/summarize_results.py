#!/usr/bin/env python3
"""Verdict from results.jsonl. The exit code is the decision, not prose.

Three gates, per the KDA-Pilot promotion discipline:
  1. no failed rows,
  2. headline geomean over production rows > 1.0,
  3. no unexplained row below the regression floor.

The floor is a TASK-level judgement, not a global constant. It must be set
from this chip's measured A/A artifact spread, never copied from a B200 task.

C500 measurement: an A/A run (KDA_AA=1, baseline on both sides) over the 13
production rows gave wall geomean 1.0045 with min 0.965 and max 1.038. Identical
code therefore reads as low as 0.965 on this chip, so a 0.97 floor borrowed
from B200 would reject pure measurement noise. The floor is set to 0.96, just
below the observed A/A minimum. See docs/run_log.md.

Reports event and wall separately. Wall is the primary metric for standalone
operator call cost on this task; event explains the kernel change.

    python bench/summarize_results.py [--floor 0.97] [--self-test]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent


def summarize(rows: list[dict], floor: float) -> dict:
    results = [r for r in rows if r.get("event") == "result"]
    failed = [r for r in results if r.get("status") != "PASSED"]
    per_row = []
    for r in results:
        if r.get("status") != "PASSED":
            continue
        b_ev = r["baseline"]["median_us"]
        c_ev = r["candidate"]["median_us"]
        b_wl = statistics.median(r["baseline_wall_us"])
        c_wl = statistics.median(r["candidate_wall_us"])
        per_row.append({
            "id": r["id"],
            "production": r.get("production", True),
            "baseline_event_us": b_ev,
            "candidate_event_us": c_ev,
            "baseline_wall_us": b_wl,
            "candidate_wall_us": c_wl,
            "event_speedup": b_ev / c_ev if c_ev > 0 else float("inf"),
            "wall_speedup": b_wl / c_wl if c_wl > 0 else float("inf"),
        })

    prod = [r for r in per_row if r["production"]]

    def geomean(values):
        return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None

    below_floor = [r for r in prod if r["wall_speedup"] < floor]
    headline = {
        "production_rows": len(prod),
        "wall_geomean": geomean([r["wall_speedup"] for r in prod]),
        "event_geomean": geomean([r["event_speedup"] for r in prod]),
        "wall_min": min((r["wall_speedup"] for r in prod), default=None),
        "wall_max": max((r["wall_speedup"] for r in prod), default=None),
    }
    gates = {
        "no_failed_rows": not failed,
        "wall_geomean_above_1": bool(headline["wall_geomean"] and headline["wall_geomean"] > 1.0),
        "no_unexplained_below_floor": not below_floor,
    }
    return {
        "floor": floor,
        "headline": headline,
        "gates": gates,
        "promote": all(gates.values()),
        "failed_rows": [r["id"] for r in failed],
        "below_floor_rows": [r["id"] for r in below_floor],
        "rows": per_row,
    }


def self_test() -> int:
    """Prove the judge itself works: a failing row and a sub-floor row must
    both block promotion, and a clean run must pass."""
    def row(rid, b, c, status="PASSED", production=True):
        return {"event": "result", "id": rid, "status": status, "production": production,
                "baseline": {"median_us": b}, "candidate": {"median_us": c},
                "baseline_wall_us": [b], "candidate_wall_us": [c]}

    cases = [
        ("clean win", [row("a", 10, 5)], True),
        ("failed row", [row("a", 10, 5), row("b", 10, 5, status="INCORRECT")], False),
        ("regression", [row("a", 10, 20)], False),
        ("below floor", [row("a", 10, 10.5)], False),
        ("non-prod ignored", [row("a", 10, 5), row("w", 10, 20, production=False)], True),
    ]
    ok = True
    for name, rows, expected in cases:
        got = summarize(rows, 0.97)["promote"]
        good = got == expected
        ok = ok and good
        print(f"  self-test {name:22s} expected={expected} got={got} {'OK' if good else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=BENCH_DIR / "results.jsonl")
    parser.add_argument("--floor", type=float, default=0.96)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    report = summarize(rows, args.floor)
    h = report["headline"]
    print(f"{'id':>50} {'b_wall':>8} {'c_wall':>8} {'wall_sp':>8} {'ev_sp':>7} prod")
    for r in report["rows"]:
        print(f"{r['id'][-50:]:>50} {r['baseline_wall_us']:8.2f} {r['candidate_wall_us']:8.2f} "
              f"{r['wall_speedup']:8.3f} {r['event_speedup']:7.3f} {r['production']}")
    print(f"\nproduction rows: {h['production_rows']}")
    if h["wall_geomean"] is None:
        print("no PASSED production rows; nothing to score")
    else:
        print(f"wall  geomean: {h['wall_geomean']:.4f}  min {h['wall_min']:.3f}  max {h['wall_max']:.3f}")
        print(f"event geomean: {h['event_geomean']:.4f}")
    for name, passed in report["gates"].items():
        print(f"  gate {name:32s} {'PASS' if passed else 'FAIL'}")
    print(f"\nVERDICT: {'PROMOTE' if report['promote'] else 'NO-GO'}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["promote"] else 1


if __name__ == "__main__":
    raise SystemExit(main())