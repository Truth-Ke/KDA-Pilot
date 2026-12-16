#!/usr/bin/env python3
"""Per-regime verdict from results.jsonl. The exit code is the decision.

Decode and prefill are scored and judged SEPARATELY. There is deliberately no
cross-regime headline geomean: the two regimes have different active bounds
(decode is dispatch-bound, prefill is bandwidth-bound), so collapsing them
would hide which regime carries the result.

Regime boundary (fixed by the captured workload, not by scenario labels):
  * decode  : captured M <= 8 (the serving decode batch sizes observed)
  * prefill : captured M > 8

For each regime:
  * equal-weight wall geomean over its production rows,
  * within-regime call-weighted wall geomean (observed_calls weights),
  * a verdict: GO only when the equal-weight wall geomean >= the 1.2x target;
    parity or regression is NO-GO with a named active bound.
The floor is a TASK-level judgement derived from this chip's measured A/A
spread, never copied from another chip.

    python bench/summarize_results.py [--floor 0.99] [--self-test]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
DECODE_MAX_M = 8
TARGET = 1.2
# The floor is the A/A-derived 0.99; the default must be the safe value so a
# direct invocation cannot silently weaken the gate (round-1 review S1).
DEFAULT_FLOOR = 0.99
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261211


def _captured_m(row: dict) -> int:
    w = row.get("workload") or {}
    try:
        return int(w["tensors"]["arg.0"]["shape"][0])
    except (KeyError, TypeError, IndexError, ValueError):
        raise SystemExit(
            f"row {row.get('id')!r} carries no captured M; refusing to score it"
        )


def _captured_calls(row: dict) -> int:
    w = row.get("workload") or {}
    try:
        return int(w.get("observed_calls", 0))
    except (TypeError, ValueError):
        return 0


def _regime_name(m: int) -> str:
    return "decode" if m <= DECODE_MAX_M else "prefill"


def _geomean(values: list[float]) -> float | None:
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def bootstrap(rows: list[dict]) -> dict:
    """Fixed-seed bootstrap of the regime wall statistic and each row ratio.

    For every resample, the per-row wall samples are drawn with replacement on
    each side and reduced with the same statistic the verdict uses (median of
    the wall samples, then baseline/candidate). The regime value is the
    equal-weight geomean of the resampled row ratios. With only a handful of
    rows this is a descriptive interval for the regime statistic under trial
    noise, not a population CI; it is reported as such.
    """
    rows = [r for r in rows
            if r.get("baseline_wall_samples") and r.get("candidate_wall_samples")]
    if not rows:
        return {"per_row": {}, "geomean": (None, None),
                "min": (None, None), "n_resamples": 0}
    rng = random.Random(BOOTSTRAP_SEED)
    per_row = {r["id"]: [] for r in rows}
    geo = []
    mins = []
    cw = []
    samples = [(r["id"], r["baseline_wall_samples"], r["candidate_wall_samples"],
                r.get("observed_calls") or 1) for r in rows]
    for _ in range(BOOTSTRAP_RESAMPLES):
        ratios = []
        weights = []
        for rid, b, c, calls in samples:
            mb = _median([b[rng.randrange(len(b))] for _ in range(len(b))])
            mc = _median([c[rng.randrange(len(c))] for _ in range(len(c))])
            ratio = mb / mc if mc > 0 else float("inf")
            per_row[rid].append(ratio)
            ratios.append(ratio)
            weights.append(calls)
        geo.append(_geomean(ratios))
        mins.append(min(ratios))
        cw.append(_call_weighted(ratios, weights))

    def ci(values):
        s = sorted(values)
        return s[int(0.025 * (len(s) - 1))], s[int(0.975 * (len(s) - 1))]

    cw = [v for v in cw if v is not None]
    return {
        "per_row": {rid: ci(v) for rid, v in per_row.items()},
        "geomean": ci(geo),
        "min": ci(mins),
        "call_weighted": ci(cw) if cw else (None, None),
        "n_resamples": BOOTSTRAP_RESAMPLES,
    }


def _call_weighted(values: list[float], weights: list[int]) -> float | None:
    total = sum(weights)
    if not values or total <= 0:
        return None
    return math.exp(sum(w * math.log(v) for v, w in zip(values, weights)) / total)


def _score_rows(rows: list[dict], floor: float) -> dict:
    """rows are PASSED per-row records with M/calls/speedups attached."""
    walls = [r["wall_speedup"] for r in rows]
    events = [r["event_speedup"] for r in rows]
    calls = [r["observed_calls"] for r in rows]
    geomean = _geomean(walls)
    boot = bootstrap(rows)
    for r in rows:
        lo, hi = boot["per_row"].get(r["id"], (None, None))
        r["ci95_low"] = lo
        r["ci95_high"] = hi
    below_floor = [r for r in rows if r["wall_speedup"] < floor]
    below_target = [r for r in rows if r["wall_speedup"] < TARGET]
    gates = {
        "no_failed_rows": True,  # failed rows are excluded before this call
        "wall_geomean_at_least_target": bool(geomean is not None and geomean >= TARGET),
        "no_row_below_floor": not below_floor,
    }
    verdict = "GO" if all(gates.values()) else "NO-GO"
    if verdict == "GO":
        reason = None
    elif geomean is not None and geomean < 1.0:
        reason = f"regime wall geomean {geomean:.4f} is parity or worse"
    elif geomean is not None and geomean < TARGET:
        reason = f"regime wall geomean {geomean:.4f} is below the {TARGET}x target"
    else:
        reason = "regime has a row below the regression floor"
    return {
        "production_rows": len(rows),
        "production_calls": sum(calls),
        "rows": rows,
        "wall_geomean": geomean,
        "event_geomean": _geomean(events),
        "wall_call_weighted_geomean": _call_weighted(walls, calls),
        "wall_min": min(walls, default=None),
        "wall_max": max(walls, default=None),
        "ci95_low": boot["geomean"][0],
        "ci95_high": boot["geomean"][1],
        "wall_call_weighted_ci95_low": boot["call_weighted"][0],
        "wall_call_weighted_ci95_high": boot["call_weighted"][1],
        "n_resamples": boot["n_resamples"],
        "ci95_low_clears_target": bool(boot["geomean"][0] is not None
                                       and boot["geomean"][0] >= TARGET),
        "below_floor_rows": [r["id"] for r in below_floor],
        "below_target_rows": [r["id"] for r in below_target],
        "gates": gates,
        "verdict": verdict,
        "verdict_reason": reason,
    }


def _row_set_check(per_row: list[dict], manifest: dict) -> dict:
    production = [r for r in per_row if r["production"]]
    ids = [r["id"] for r in production]
    expected = list(manifest["production_ids"])
    missing = [i for i in expected if i not in set(ids)]
    unexpected = [i for i in ids if i not in set(expected)]
    calls = {r["id"]: r["observed_calls"] for r in production}
    call_mismatch = [i for i in ids
                     if manifest["calls_by_id"].get(i) != calls.get(i)]
    total = sum(calls.values())
    match = (not missing and not unexpected and not call_mismatch
             and total == manifest["production_calls"])
    return {
        "checked": True,
        "match": bool(match),
        "missing": missing,
        "unexpected": unexpected,
        "call_mismatch": call_mismatch,
        "production_calls": total,
        "expected_production_calls": manifest["production_calls"],
    }


def summarize(rows: list[dict], floor: float,
              manifest: dict | None = None,
              enforce_manifest: bool = True) -> dict:
    results = [r for r in rows if r.get("event") == "result"]
    failed = [r for r in results if r.get("status") != "PASSED"]
    per_row = []
    for r in results:
        if r.get("status") != "PASSED":
            continue
        m = _captured_m(r)
        b_ev = r["baseline"]["median_us"]
        c_ev = r["candidate"]["median_us"]
        b_wl = statistics.median(r["baseline_wall_us"])
        c_wl = statistics.median(r["candidate_wall_us"])
        per_row.append({
            "id": r["id"],
            "regime": _regime_name(m),
            "captured_m": m,
            "observed_calls": _captured_calls(r),
            "production": r.get("production", True),
            "baseline_event_us": b_ev,
            "candidate_event_us": c_ev,
            "baseline_wall_us": b_wl,
            "candidate_wall_us": c_wl,
            "event_speedup": b_ev / c_ev if c_ev > 0 else float("inf"),
            "wall_speedup": b_wl / c_wl if c_wl > 0 else float("inf"),
            "baseline_wall_samples": list(r["baseline_wall_us"]),
            "candidate_wall_samples": list(r["candidate_wall_us"]),
        })

    production = [r for r in per_row if r["production"]]
    row_set = (_row_set_check(per_row, manifest) if manifest
               else {"checked": False, "match": True})
    regimes = {}
    for name, bound in (("decode", "M <= 8"), ("prefill", "M > 8")):
        regime_rows = [r for r in production if r["regime"] == name]
        scored = _score_rows(regime_rows, floor)
        scored["boundary"] = bound
        if failed:
            scored["gates"]["no_failed_rows"] = False
            scored["verdict"] = "NO-GO"
            scored["verdict_reason"] = "the run contains failed rows"
        if enforce_manifest and manifest and not row_set["match"]:
            scored["gates"]["row_set_matches"] = False
            scored["verdict"] = "NO-GO"
            scored["verdict_reason"] = "workload row set mismatch (dropped/changed rows)"
        regimes[name] = scored

    row_set_ok = (not (enforce_manifest and manifest)) or row_set["match"]
    promote = bool(
        not failed
        and row_set_ok
        and all(regimes[name]["verdict"] == "GO" for name in ("decode", "prefill"))
    )
    # Deliberately no cross-regime headline geomean: the verdict is per regime.
    return {
        "floor": floor,
        "target": TARGET,
        "decode_max_m": DECODE_MAX_M,
        "regimes": regimes,
        "row_set": row_set,
        "promote": promote,
        "failed_rows": [r["id"] for r in failed],
        "rows": per_row,
    }


def self_test() -> int:
    """Prove the judge works: each regime is gated independently, and no
    aggregate headline is emitted."""
    def row(rid, m, b, c, calls=10, production=True, status="PASSED",
            b_spread=0.0, c_spread=0.0):
        b_samples = [b * (1.0 - b_spread), b, b * (1.0 + b_spread)]
        c_samples = [c * (1.0 - c_spread), c, c * (1.0 + c_spread)]
        workload = {
            "id": rid,
            "production": production,
            "tensors": {
                "arg.0": {"shape": [m, 4096]},
                "arg.1": {"shape": [m, 4096]},
                "arg.2": {"shape": [4096]},
            },
            "args": [None, None, None, 1e-6],
            "observed_calls": calls,
        }
        return {"event": "result", "id": rid, "status": status,
                "production": production, "workload": workload,
                "baseline": {"median_us": b}, "candidate": {"median_us": c},
                "baseline_wall_us": b_samples, "candidate_wall_us": c_samples}

    decode_ok = [row("d1", 1, 10, 8), row("d2", 8, 10, 8)]
    prefill_ok = [row("p1", 721, 10, 6), row("p2", 8192, 10, 6)]
    cases = [
        ("both regimes GO", decode_ok + prefill_ok, True),
        ("decode below target", [row("d1", 1, 10, 9)] + prefill_ok, False),
        ("prefill below target", decode_ok + [row("p1", 721, 10, 9)], False),
        ("decode regression", [row("d1", 1, 10, 11)] + prefill_ok, False),
        ("failed row", decode_ok + prefill_ok + [row("bad", 1, 10, 5, status="INCORRECT")], False),
        ("warmup-only ignored", decode_ok + prefill_ok
         + [row("w", 1, 10, 100, production=False)], True),
        ("row below default floor", decode_ok + [row("d3", 1, 10, 10 / 0.985)]
         + prefill_ok, False),
        ("noisy CI disclosed", [row("d1", 1, 10, 8, c_spread=0.6),
                                row("d2", 8, 10, 8, c_spread=0.6)] + prefill_ok,
         True),
    ]
    ok = True
    ok = (DEFAULT_FLOOR == 0.99)
    print(f"  self-test default-floor-0.99     got={DEFAULT_FLOOR} "
          f"{'OK' if ok else 'FAIL'}")
    for name, rows, expected in cases:
        report = summarize(rows, DEFAULT_FLOOR)
        got = report["promote"]
        no_headline = "headline" not in report and "wall_geomean" not in report
        good = got == expected and no_headline
        if name == "noisy CI disclosed":
            dec = report["regimes"]["decode"]
            has_ci = (dec.get("ci95_low") is not None
                      and dec.get("ci95_high") is not None
                      and dec.get("n_resamples", 0) >= 10000)
            below = dec["ci95_low"] < TARGET
            good = good and has_ci and below and not dec["ci95_low_clears_target"]
            print(f"  self-test {name:22s} ci=[{dec['ci95_low']:.4f}, "
                  f"{dec['ci95_high']:.4f}] low_below_target={below} "
                  f"{'OK' if good else 'FAIL'}")
        else:
            print(f"  self-test {name:22s} expected={expected} got={got} "
                  f"no_aggregate_headline={no_headline} {'OK' if good else 'FAIL'}")
        ok = ok and good
    ok = ok and manifest_self_test()
    return 0 if ok else 1


def manifest_self_test() -> bool:
    """Replay the dropped-row scenario: a pruned run must be NO-GO."""
    results_path = BENCH_DIR / "results.jsonl"
    manifest_path = BENCH_DIR / "workload_manifest.json"
    if not results_path.exists() or not manifest_path.exists():
        print("  self-test dropped-row           SKIP (no committed results/manifest)")
        return True
    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    manifest = json.loads(manifest_path.read_text())
    report = summarize(rows, 0.99, manifest=manifest)
    ok = report["promote"] and report["row_set"]["match"]

    def is_m1(row):
        if row.get("event") != "result":
            return False
        try:
            return int(row["workload"]["tensors"]["arg.0"]["shape"][0]) == 1
        except (KeyError, TypeError, IndexError, ValueError):
            return False

    dropped = [r for r in rows if not is_m1(r)]
    bad = summarize(dropped, 0.99, manifest=manifest)
    ok = (ok and not bad["promote"] and not bad["row_set"]["match"]
          and bool(bad["row_set"]["missing"]))
    print(f"  self-test dropped-row           full_run_promote={report['promote']} "
          f"dropped_promote={bad['promote']} missing={bad['row_set']['missing']} "
          f"{'OK' if ok else 'FAIL'}")
    return ok


def _print_regime(name: str, block: dict) -> None:
    print(f"\n== {name.upper()} ({block['boundary']}) ==")
    print(f"{'id':>50} {'M':>5} {'calls':>6} {'b_wall':>8} {'c_wall':>8} "
          f"{'wall_sp':>8} {'ev_sp':>7}")
    for r in sorted(block["rows"], key=lambda x: x["captured_m"]):
        print(f"{r['id'][-50:]:>50} {r['captured_m']:>5} {r['observed_calls']:>6} "
              f"{r['baseline_wall_us']:8.2f} {r['candidate_wall_us']:8.2f} "
              f"{r['wall_speedup']:8.3f} {r['event_speedup']:7.3f}")
    print(f"production rows: {block['production_rows']}  "
          f"production calls: {block['production_calls']}")
    if block["wall_geomean"] is None:
        print("no PASSED production rows; nothing to score")
    else:
        print(f"wall geomean (equal-weight): {block['wall_geomean']:.4f}  "
              f"min {block['wall_min']:.3f}  max {block['wall_max']:.3f}")
        cw = block["wall_call_weighted_geomean"]
        print(f"wall geomean (call-weighted): {cw:.4f}" if cw is not None
              else "wall geomean (call-weighted): n/a")
        print(f"event geomean (equal-weight): {block['event_geomean']:.4f}")
        print(f"bootstrap 95% CI (geomean): [{block['ci95_low']:.4f}, "
              f"{block['ci95_high']:.4f}]  n={block['n_resamples']}  "
              f"low_clears_{TARGET}x={block['ci95_low_clears_target']}")
        print(f"bootstrap 95% CI (call-weighted): "
              f"[{block['wall_call_weighted_ci95_low']:.4f}, "
              f"{block['wall_call_weighted_ci95_high']:.4f}]")
    for gate, passed in block["gates"].items():
        print(f"  gate {gate:32s} {'PASS' if passed else 'FAIL'}")
    print(f"VERDICT [{name}]: {block['verdict']}")
    if block.get("verdict_reason"):
        print(f"  reason: {block['verdict_reason']}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=BENCH_DIR / "results.jsonl")
    parser.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    import validate_workloads

    manifest = validate_workloads.validate_file(BENCH_DIR / "workloads.json")
    rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    report = summarize(rows, args.floor, manifest=manifest)
    _print_regime("decode", report["regimes"]["decode"])
    _print_regime("prefill", report["regimes"]["prefill"])
    rs = report["row_set"]
    print(f"\nrow set: match={rs['match']} production_calls={rs['production_calls']}"
          f"/{rs['expected_production_calls']}")
    if rs["missing"] or rs["unexpected"] or rs["call_mismatch"]:
        print(f"  missing={rs['missing']} unexpected={rs['unexpected']} "
              f"call_mismatch={rs['call_mismatch']}")
    print(f"\nVERDICT: {'PROMOTE (both regimes GO)' if report['promote'] else 'NO-GO'}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["promote"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
