#!/usr/bin/env python3
"""Derive the regression floor from a common-inner A/A run.

The A/A run executes the deployed baseline on BOTH sides through the same
harness. A per-row A/A speedup is pure measurement noise; the floor must sit
just below the observed minimum so real regressions are rejected while noise
is not. The floor is derived per task, never copied from another chip.

    python bench/derive_floor.py [--results bench/results_aa.jsonl]
                                 [--margin 0.005] [--json docs/aa_summary.json]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_results as sr  # noqa: E402  (same-directory harness helper)

BENCH_DIR = Path(__file__).resolve().parent
DECODE_MAX_M = 8


def _geomean(values: list[float]) -> float | None:
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=BENCH_DIR / "results_aa.jsonl")
    parser.add_argument("--margin", type=float, default=0.005)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    results = [r for r in records if r.get("event") == "result" and r.get("status") == "PASSED"]
    per_regime: dict[str, list[dict]] = {"decode": [], "prefill": []}
    for r in results:
        if not r.get("production", True):
            continue
        m = int(r["workload"]["tensors"]["arg.0"]["shape"][0])
        regime = "decode" if m <= DECODE_MAX_M else "prefill"
        b = statistics.median(r["baseline_wall_us"])
        c = statistics.median(r["candidate_wall_us"])
        per_regime[regime].append({
            "id": r["id"], "captured_m": m,
            "wall_speedup": b / c if c > 0 else float("inf"),
            "event_speedup": r["baseline"]["median_us"] / r["candidate"]["median_us"]
            if r["candidate"]["median_us"] > 0 else float("inf"),
            "baseline_wall_samples": list(r["baseline_wall_us"]),
            "candidate_wall_samples": list(r["candidate_wall_us"]),
        })

    summary = {}
    observed_min = None
    for regime, rows in per_regime.items():
        walls = [r["wall_speedup"] for r in rows]
        boot = sr.bootstrap(rows)
        for r in rows:
            lo, hi = boot["per_row"].get(r["id"], (None, None))
            r["ci95_low"] = lo
            r["ci95_high"] = hi
        block = {
            "production_rows": len(rows),
            "wall_geomean": _geomean(walls),
            "wall_min": min(walls) if walls else None,
            "wall_max": max(walls) if walls else None,
            "ci95_low": boot["geomean"][0],
            "ci95_high": boot["geomean"][1],
            "n_resamples": boot["n_resamples"],
            "rows": rows,
        }
        summary[regime] = block
        if walls:
            observed_min = min(walls) if observed_min is None else min(observed_min, min(walls))
        print(f"{regime}: rows={len(rows)} geomean={block['wall_geomean']:.4f} "
              f"min={block['wall_min']:.4f} max={block['wall_max']:.4f} "
              f"ci=[{block['ci95_low']:.4f}, {block['ci95_high']:.4f}]")

    if observed_min is None:
        raise SystemExit("A/A run has no PASSED production rows; cannot derive a floor")
    floor = max(0.90, min(0.99, observed_min - args.margin))
    all_rows = per_regime["decode"] + per_regime["prefill"]
    boot_all = sr.bootstrap(all_rows)
    min_lo, min_hi = boot_all["min"]
    summary["observed_min"] = observed_min
    summary["observed_min_ci95_low"] = min_lo
    summary["observed_min_ci95_high"] = min_hi
    summary["margin"] = args.margin
    summary["floor"] = floor
    summary["floor_ci95_low"] = (
        max(0.90, min(0.99, min_lo - args.margin)) if min_lo is not None else None)
    summary["floor_ci95_high"] = (
        max(0.90, min(0.99, min_hi - args.margin)) if min_hi is not None else None)
    print(f"observed A/A minimum: {observed_min:.4f} "
          f"(bootstrap 95% CI [{min_lo:.4f}, {min_hi:.4f}])")
    print(f"recommended floor:    {floor:.4f} "
          f"(bootstrap-derived [{summary['floor_ci95_low']:.4f}, "
          f"{summary['floor_ci95_high']:.4f}])")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
