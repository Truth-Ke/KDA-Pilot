#!/usr/bin/env python3
"""Verdict from results.jsonl. The exit code is the decision, not prose.

Use explicit workload regimes when supplied. Legacy decode/prefill keys
represent M-size proxies only. The floor comes from the task's own A/A.

Compare independent runs only when each is complete. Report the lower result
for each regime and the spread as evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
DECODE_MAX_M = 8
COMPARISON_FIELDS = (
    "mode", "task_code_sha256", "hostname", "physical_gpu_id", "gpu_uuid",
    "gpu", "torch", "runtime_packages", "settings", "sampling_policy", "evidence_class", "target_arch",
)
VALIDITY_GATES = (
    "run_complete_and_idle", "row_set_complete", "no_failed_rows",
    "comparable_aa", "comparable_retests", "independent_retests",
)


def _attach_feedback(report: dict) -> None:
    """Explain the shared performance gates independently of promotion."""
    gates = report["gates"]
    invalid = [key for key in VALIDITY_GATES if gates.get(key) is False]
    if not report["common_inner"]:
        invalid.append("common_inner")
    mode = report["measurement"]["mode"]
    if mode not in ("AA", "AB"):
        invalid.append("measurement_mode_not_ab")
    traffic_missing = report["objective"] == "traffic" and report["estimated_traffic"] is None
    if not invalid and mode == "AB" and traffic_missing:
        invalid.append("traffic_counts_incomplete")

    eligibility = invalid.copy()
    if mode == "AA":
        eligibility.append("aa_calibration")
    if not gates["eligible_evidence"]:
        eligibility.append("non_deploy_evidence")
    if gates.get("formal_repeat") is False:
        eligibility.append("formal_repeat_missing")
    report["eligibility"] = {"eligible": not eligibility, "reasons": eligibility}

    if invalid:
        status, reasons = "invalid", invalid
    elif mode == "AA":
        status, reasons = "not_applicable", ["aa_calibration"]
    else:
        reasons = [key for key, passed in gates.items()
                   if not passed and key not in ("eligible_evidence", "formal_repeat")]
        status = "missed" if reasons else "passed"
    feedback = {
        "status": status, "reasons": reasons, "basis": None,
        "most_costly_regression": None, "largest_savings": None,
    }
    if status in ("passed", "missed"):
        basis = "calls" if report.get("estimated_traffic") is not None else "per_call"
        feedback["basis"] = basis
        production = [row for row in report.get("rows", []) if row.get("production")]

        def saved(row: dict) -> float:
            delta = row["baseline_wall_us"] - row["candidate_wall_us"]
            return delta * row["observed_calls"] if basis == "calls" else delta

        if production:
            worst = min(production, key=saved)
            best = max(production, key=saved)
            if saved(worst) < 0:
                feedback["most_costly_regression"] = {"id": worst["id"], "saved_us": saved(worst)}
            if saved(best) > 0:
                feedback["largest_savings"] = {"id": best["id"], "saved_us": saved(best)}
    report["performance_feedback"] = feedback


def _regime(workload: dict, decode_max_m: int) -> tuple[str, int | None]:
    if workload.get("regime"):
        return workload["regime"], None
    shape = workload.get("tensors", {}).get("arg.0", {}).get("shape")
    if not shape:
        return "all", None
    m = int(shape[0])
    return ("decode" if m <= decode_max_m else "prefill"), m


def _geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def summarize(
    rows: list[dict],
    workloads: list[dict],
    floor: float,
    *,
    decode_max_m: int = DECODE_MAX_M,
    aa: dict | None = None,
    parity: tuple[str, ...] | list[str] = (),
    objective: str = "auto",
) -> dict:
    results = [r for r in rows if r.get("event") == "result"]
    summary = [r for r in rows if r.get("event") == "summary"]
    frozen = {w["id"]: w for w in workloads}
    actual = {r["id"]: r["workload"] for r in results}
    failed = [r["id"] for r in results if r.get("status") != "PASSED"]

    per_row = []
    for r in results:
        if r.get("status") != "PASSED":
            continue
        b_ev, c_ev = r["baseline"]["median_us"], r["candidate"]["median_us"]
        b_wl = statistics.median(r["baseline_wall_us"])
        c_wl = statistics.median(r["candidate_wall_us"])
        if not all(math.isfinite(v) and v > 0 for v in (b_wl, c_wl)):
            failed.append(r["id"])
            continue
        event_speedup = (
            b_ev / c_ev if all(math.isfinite(v) and v > 0 for v in (b_ev, c_ev)) else None
        )
        regime, m = _regime(r["workload"], decode_max_m)
        calls = r["workload"].get("observed_calls", 1)
        per_row.append({
            "id": r["id"], "M": m,
            "regime": regime,
            "production": r.get("production", True),
            "candidate_routes": r.get("candidate_routes"),
            "observed_calls": calls,
            "estimated_baseline_us": calls * b_wl,
            "estimated_saved_us": calls * (b_wl - c_wl),
            "baseline_wall_us": b_wl, "candidate_wall_us": c_wl,
            "baseline_event_us": b_ev, "candidate_event_us": c_ev,
            "wall_speedup": b_wl / c_wl,
            "event_speedup": event_speedup,
        })

    regimes = {}
    groups = sorted({_regime(w, decode_max_m)[0] for w in workloads if w.get("production", True)})
    for name in groups:
        rr = [r for r in per_row if r["production"] and r["regime"] == name]
        walls = [r["wall_speedup"] for r in rr]
        calls = sum(r["observed_calls"] for r in rr)
        weighted = (
            math.exp(sum(r["observed_calls"] * math.log(r["wall_speedup"]) for r in rr) / calls)
            if rr and calls else None
        )
        regimes[name] = {
            "rows": len(rr), "calls": calls,
            "wall_geomean": _geomean(walls),
            "event_geomean": _geomean([r["event_speedup"] for r in rr if r["event_speedup"] is not None]),
            "call_weighted_wall_geomean": weighted,
            "wall_min": min(walls) if walls else None,
            "wall_max": max(walls) if walls else None,
            "below_floor": [r["id"] for r in rr if r["wall_speedup"] < floor],
        }

    end = summary[0] if len(summary) == 1 else {}
    idle_after = end.get("idle_after")
    provenance = next((r for r in rows if r.get("event") == "provenance"), {})
    production = [r for r in per_row if r["production"]]
    prod_scored = len(production)
    observed = [w.get("observed_calls") for w in workloads if w.get("production", True)]
    has_counts = bool(observed) and all(isinstance(n, int) and n > 0 for n in observed)
    if objective == "auto":
        objective = "traffic" if has_counts else "groups"

    measurement = {key: provenance.get(key) for key in COMPARISON_FIELDS}
    common_inner = all(
        r["baseline"].get("inner_iterations") == r["candidate"].get("inner_iterations")
        for r in results if r.get("status") == "PASSED"
    )

    def regime_gate(name):
        g = regimes[name]
        ref = (aa or {}).get("regimes", {}).get(name, {}).get("wall_geomean")
        g["aa_wall_geomean"] = ref
        g["beats_aa"] = None if ref is None or g["wall_geomean"] is None else bool(g["wall_geomean"] > ref)
        g["meets_1x_target"] = bool(g["wall_geomean"] and g["wall_geomean"] > 1.0)
        g["declared_parity"] = name in parity
        if name in parity:
            # The candidate deliberately does not accelerate this regime: it
            # routes these shapes to the deployed implementation. The gate is
            # then "no row below the task floor" (no regression), not "beat
            # A/A", which a parity-by-design regime can never satisfy. A row
            # below the floor still fails, so parity cannot hide a regression.
            return not g["below_floor"]
        return g["meets_1x_target"] and (aa is None or g["beats_aa"] is True)

    gates = {
        "run_complete_and_idle": (
            bool(idle_after) and rows[-1] is end
            and end.get("total") == len(results) == end.get("passed")
        ),
        "row_set_complete": (
            len(results) == len(actual) == len(workloads) == len(frozen)
            and actual == frozen
            and all(r.get("production", True) == frozen[r["id"]].get("production", True)
                    for r in results)
        ),
        "no_failed_rows": not failed,
        "eligible_evidence": measurement["evidence_class"] != "non_deploy",
        "no_row_below_floor": all(not g["below_floor"] for g in regimes.values()),
    }

    # A ratio of sums accounts for call frequency AND latency. Include fallback
    # costs, and avoid extrapolating a subset to the full captured traffic.
    traffic = None
    if has_counts and gates["row_set_complete"] and gates["no_failed_rows"]:
        baseline = math.fsum(r["estimated_baseline_us"] for r in production)
        candidate = math.fsum(r["observed_calls"] * r["candidate_wall_us"] for r in production)
        traffic = {
            "baseline_us": baseline,
            "candidate_us": candidate,
            "saved_us": baseline - candidate,
            "speedup": baseline / candidate,
        }
    if objective == "traffic":
        gates["traffic_improves"] = traffic is not None and traffic["saved_us"] > 0

    def candidate_observed(row):
        routes = row["candidate_routes"]
        # Legacy adapters did not expose the selected path.
        return not routes or any(route not in ("fallback", "baseline") for route in routes)

    gates["has_accelerated_group"] = bool(set(groups) - set(parity))
    for name in groups:
        passed = regime_gate(name)
        if name not in parity:
            passed = passed and any(
                candidate_observed(r) for r in per_row if r["production"] and r["regime"] == name
            )
        gates[f"{name}_improves_on_aa"] = passed
    if aa is not None:
        gates["comparable_aa"] = (
            aa["measurement"]["mode"] == "AA"
            and measurement["mode"] == "AB"
            and measurement["physical_gpu_id"] is not None
            and all(aa["measurement"][k] == measurement[k] for k in COMPARISON_FIELDS if k != "mode")
            and aa["common_inner"]
            and all(aa["gates"][k] for k in ("run_complete_and_idle", "row_set_complete", "no_failed_rows"))
        )
    report = {
        "objective": objective, "estimated_traffic": traffic,
        "floor": floor, "decode_max_m": decode_max_m,
        "declared_parity": sorted(parity),
        "run_id": provenance.get("run_id"),
        "measurement": measurement,
        "common_inner": common_inner,
        "regimes": regimes, "gates": gates,
        "promote": all(gates.values()),
        "expected_production_rows": sum(w.get("production", True) for w in workloads),
        "scored_production_rows": prod_scored,
        "failed_rows": failed,
        "rows": per_row,
    }
    _attach_feedback(report)
    return report


def compare_runs(runs: list[tuple[Path, dict]]) -> dict:
    """Report a lower observed point per regime, keeping all run verdicts."""
    report = dict(runs[0][1])
    report["gates"] = {
        name: all(rep["gates"][name] for _, rep in runs) for name in report["gates"]
    }
    run_ids = [rep["run_id"] for _, rep in runs]
    report["gates"]["independent_retests"] = all(run_ids) and len(set(run_ids)) == len(runs)
    measurement = report["measurement"]
    report["gates"]["comparable_retests"] = (
        measurement["mode"] == "AB"
        and bool(measurement["task_code_sha256"] and measurement["sampling_policy"])
        and measurement["physical_gpu_id"] is not None
        and all(rep["measurement"] == measurement and rep["common_inner"] for _, rep in runs)
    )
    report["promote"] = all(report["gates"].values())
    valid = [rep for _, rep in runs if rep["gates"]["run_complete_and_idle"]
             and rep["gates"]["row_set_complete"] and rep["gates"]["no_failed_rows"]]
    report["retests"] = [
        {"file": str(path), "run_id": rep["run_id"], "measurement": rep["measurement"],
         "gates": rep["gates"], "regimes": rep["regimes"],
         "estimated_traffic": rep["estimated_traffic"],
         "performance_feedback": rep["performance_feedback"]}
        for path, rep in runs
    ]
    report["reproducibility"] = {}
    _attach_feedback(report)
    if not (report["gates"]["comparable_retests"] and report["gates"]["independent_retests"]):
        return report
    for phase in report["regimes"]:
        values = [rep["regimes"][phase]["wall_geomean"] for rep in valid]
        values = [v for v in values if v is not None]
        if values:
            report["reproducibility"][phase] = {
                "lower_wall_geomean": min(values),
                "spread": (max(values) - min(values)) / min(values) if len(values) > 1 else None,
            }
    return report


def self_test() -> int:
    def row(rid, m, b, c, production=True, status="PASSED"):
        workload = {"id": rid, "production": production, "observed_calls": 1,
                    "tensors": {"arg.0": {"shape": [m, 4096]}}}
        return {"event": "result", "id": rid, "status": status, "production": production,
                "workload": workload, "baseline": {"median_us": b},
                "candidate": {"median_us": c}, "baseline_wall_us": [b],
                "candidate_wall_us": [c]}

    def end(rows):
        return [*rows, {"event": "summary", "idle_after": {"util_pct": 0.0},
                        "total": len(rows), "passed": len(rows)}]

    good = [row("d", 1, 10, 5), row("p", 1000, 10, 5), row("w", 4, 10, 15, False)]
    frozen = [r["workload"] for r in good]
    cases = [
        ("complete", end(good), True),
        ("no summary", good, False),
        ("decode regresses", end([row("d", 1, 10, 20), *good[1:]]), False),
        ("prefill regresses", end([good[0], row("p", 1000, 10, 20), good[2]]), False),
        ("failed row", end([row("d", 1, 10, 5, status="INCORRECT"), *good[1:]]), False),
        ("subset", end(good[:2]), False),
        ("same count, duplicate ID", end([good[0], good[1], good[0]]), False),
        ("same ID, wrong shape", end([row("d", 2, 10, 5), *good[1:]]), False),
        ("zero wall sample", end([row("d", 1, 10, 0), *good[1:]]), False),
    ]
    ok = True
    for name, rows, expected in cases:
        passed = summarize(rows, frozen, 0.96)["promote"] is expected
        print(f"  self-test {name:28s} {'OK' if passed else 'FAIL'}")
        ok = ok and passed
    # Declared-parity regimes: a candidate that deliberately routes a regime
    # to the deployed path must not be failed for failing to BEAT it, but a
    # row below the floor must still fail.
    parity_rows = [row("d", 1, 10, 10.1), row("p", 1000, 10, 5), row("w", 4, 10, 15, False)]
    parity_frozen = [r["workload"] for r in parity_rows]
    passed = summarize(end(parity_rows), parity_frozen, 0.99)["promote"] is False
    print(f"  self-test {'parity undeclared fails':28s} {'OK' if passed else 'FAIL'}")
    ok = ok and passed
    passed = summarize(end(parity_rows), parity_frozen, 0.99, parity=("decode",))["promote"] is True
    print(f"  self-test {'declared parity promotes':28s} {'OK' if passed else 'FAIL'}")
    ok = ok and passed
    regressed = [row("d", 1, 10, 10.5), row("p", 1000, 10, 5), row("w", 4, 10, 15, False)]
    passed = summarize(end(regressed), parity_frozen, 0.99, parity=("decode",))["promote"] is False
    print(f"  self-test {'parity hides no regression':28s} {'OK' if passed else 'FAIL'}")
    ok = ok and passed
    valid = summarize(end(good), frozen, 0.96)
    invalid = summarize(good, frozen, 0.96)
    passed = not compare_runs([(Path("run1"), valid), (Path("run2"), invalid)])["promote"]
    print(f"  self-test {'incomplete retest':28s} {'OK' if passed else 'FAIL'}")
    ok = ok and passed
    provenance = {"event": "provenance", "run_id": "one", "mode": "AB",
                  "physical_gpu_id": 6, "task_code_sha256": "same-code",
                  "sampling_policy": "common inner, alternating order"}
    valid = summarize([provenance, *end(good)], frozen, 0.96)
    for name, changes, expected in (
        ("comparable retest", {"run_id": "two"}, True),
        ("copied run", {}, False),
        ("different device", {"run_id": "two", "physical_gpu_id": 7}, False),
        ("different code", {"run_id": "two", "task_code_sha256": "new-code"}, False),
        ("A/A as retest", {"run_id": "two", "mode": "AA"}, False),
    ):
        retest = summarize([{**provenance, **changes}, *end(good)], frozen, 0.96)
        paired = compare_runs([(Path("run1"), valid), (Path("run2"), retest)])
        passed = (paired["promote"] is expected
                  and all("performance_feedback" in r for r in paired["retests"]))
        print(f"  self-test {name:28s} {'OK' if passed else 'FAIL'}")
        ok = ok and passed
    aa = summarize([{**provenance, "mode": "AA"}, *end(good)], frozen, 0.96)
    ab_rows = [provenance, *end([{**r, "candidate_wall_us": [4]} for r in good])]
    for name, reference, expected in (
        ("matching A/A", aa, True),
        ("A/B as reference", valid, False),
        ("incomplete A/A", {**aa, "gates": {**aa["gates"], "row_set_complete": False}}, False),
    ):
        passed = summarize(ab_rows, frozen, 0.96, aa=reference)["promote"] is expected
        print(f"  self-test {name:28s} {'OK' if passed else 'FAIL'}")
        ok = ok and passed
    ok = ok and not summarize(ab_rows, frozen, 0.96, parity=("decode", "prefill"))["promote"]
    diagnostic = {**provenance, "evidence_class": "non_deploy"}
    fast_diag = summarize([diagnostic, *end(good)], frozen, 0.96)
    slow_rows = [row("fast", 1, 10, 5), row("costly", 1000, 10, 10.1)]
    slow_rows[1]["workload"]["observed_calls"] = 100
    slow_frozen = [r["workload"] for r in slow_rows]
    slow_diag = summarize([diagnostic, *end(slow_rows)], slow_frozen, 0.96)
    invalid_diag = summarize([diagnostic, *good], frozen, 0.96)
    for name, report, expected in (
        ("diagnostic gain", fast_diag, "passed"),
        ("diagnostic loss", slow_diag, "missed"),
        ("diagnostic invalid", invalid_diag, "invalid"),
    ):
        passed = (report["performance_feedback"]["status"] == expected
                  and not report["eligibility"]["eligible"] and not report["promote"])
        print(f"  self-test {name:28s} {'OK' if passed else 'FAIL'}")
        ok = ok and passed

    per_rows = [row("fast", 1, 10, 5), slow_rows[1]]
    del per_rows[0]["workload"]["observed_calls"]
    per_frozen = [r["workload"] for r in per_rows]
    partial_counts = [diagnostic, *end(per_rows)]
    per_diag = summarize(partial_counts, per_frozen, 0.96)
    traffic_incomplete = summarize(partial_counts, per_frozen, 0.96, objective="traffic")
    aa_diag = summarize([{**diagnostic, "mode": "AA"}, *end(good)], frozen, 0.96)
    fb = slow_diag["performance_feedback"]
    reg, sav = fb["most_costly_regression"], fb["largest_savings"]
    passed = (
        fast_diag["performance_feedback"]["status"] == "passed"
        and not fast_diag["eligibility"]["eligible"]
        and "non_deploy_evidence" in fast_diag["eligibility"]["reasons"]
        and fb["status"] == "missed"
        and {"prefill_improves_on_aa", "traffic_improves"} <= set(fb["reasons"])
        and fb["basis"] == "calls"
        and reg and reg["id"] == "costly" and abs(reg["saved_us"] + 10.0) < 1e-6
        and sav and sav["id"] == "fast" and abs(sav["saved_us"] - 5.0) < 1e-6
        and per_diag["performance_feedback"]["basis"] == "per_call"
        and abs(per_diag["performance_feedback"]["most_costly_regression"]["saved_us"]
                + 0.1) < 1e-6
        and traffic_incomplete["performance_feedback"]["status"] == "invalid"
        and traffic_incomplete["performance_feedback"]["reasons"] == ["traffic_counts_incomplete"]
        and aa_diag["performance_feedback"]["status"] == "not_applicable"
    )
    print(f"  self-test {'diagnostic feedback details':28s} {'OK' if passed else 'FAIL'}")
    ok = ok and passed
    custom = row("custom", 16, 10, 5)
    custom["workload"] = {"id": "custom", "regime": "sparse"}
    report = summarize(end([custom]), [custom["workload"]], 0.96)
    ok = ok and report["promote"] and "sparse" in report["regimes"]
    custom["candidate_routes"] = ["fallback"]
    ok = ok and not summarize(end([custom]), [custom["workload"]], 0.96)["promote"]
    print(f"  self-test {'combined verdict checks':28s} {'OK' if ok else 'FAIL'}")
    hot, rare = row("hot", 1, 10, 10.1), row("rare", 2, 10, 5)
    hot["workload"]["observed_calls"] = 1000
    mix = [hot["workload"], rare["workload"]]
    rows = end([hot, rare])
    report = summarize(rows, mix, 0.99)
    passed = (not report["promote"] and report["estimated_traffic"]["saved_us"] == -95
              and summarize(rows, mix, 0.99, objective="groups")["promote"])
    print(f"  self-test {'hot regression':28s} {'OK' if passed else 'FAIL'}")
    ok = ok and passed
    del rare["workload"]["observed_calls"]
    report = summarize(rows, mix, 0.99)
    passed = (report["estimated_traffic"] is None and report["promote"]
              and not summarize(rows, mix, 0.99, objective="traffic")["promote"])
    print(f"  self-test {'partial frequency data':28s} {'OK' if passed else 'FAIL'}")
    return 0 if ok and passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=BENCH_DIR / "results.jsonl")
    parser.add_argument("--also", type=Path, nargs="+", default=[])
    parser.add_argument("--workloads", type=Path, default=BENCH_DIR / "workloads.json")
    parser.add_argument("--floor", type=float, help="task-specific wall ratio floor from A/A")
    parser.add_argument("--objective", choices=("auto", "groups", "traffic"), default="auto",
                        help="traffic adds a total wall saving requirement to group checks. "
                             "auto adds it when all production rows have observed calls.")
    parser.add_argument("--decode-max-m", type=int, default=DECODE_MAX_M)
    parser.add_argument("--aa", type=Path, default=None,
                        help="A/A results on the same chip. When given, each regime must "
                             "beat both 1.0 and the matching A/A reference")
    parser.add_argument("--parity", nargs="+", default=[],
                        help="regimes the candidate deliberately does not accelerate "
                             "(it routes them to the deployed path). Those regimes are "
                             "gated on 'no row below the floor' instead of 'beat A/A'; "
                             "they are recorded as declared parity, never as a win.")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    if args.floor is None or not 0 < args.floor <= 1:
        parser.error("--floor must name the task's measured floor in (0, 1]")

    workloads = json.loads(args.workloads.read_text())

    groups = {_regime(w, args.decode_max_m)[0] for w in workloads if w.get("production", True)}
    if set(args.parity) - groups:
        parser.error(f"--parity must name production groups from {sorted(groups)}")
    aa_rep = None
    if args.aa:
        aa_rows = [json.loads(line) for line in args.aa.read_text().splitlines() if line.strip()]
        aa_rep = summarize(aa_rows, workloads, args.floor, decode_max_m=args.decode_max_m)

    runs = []
    for path in [args.results, *args.also]:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        runs.append((path, summarize(rows, workloads, args.floor,
                                     decode_max_m=args.decode_max_m, aa=aa_rep,
                                     parity=args.parity, objective=args.objective)))
    if len({path.resolve() for path, _ in runs}) != len(runs):
        parser.error("provide a distinct result file for every repeat")
    report = compare_runs(runs) if args.also else runs[0][1]
    report["gates"]["formal_repeat"] = bool(args.also)
    _attach_feedback(report)
    promotable = report["promote"]
    report["promote"] = promotable and bool(args.also)

    if any(w.get("production", True) and _regime(w, args.decode_max_m)[1] is not None for w in workloads):
        print(f"Shape regimes: decode proxy M <= {args.decode_max_m}, prefill proxy M > {args.decode_max_m}")
    print(f"Objective: {report['objective']}")
    for path, run in runs:
        traffic = run["estimated_traffic"]
        if traffic:
            print(f"{path}: estimated traffic wall {traffic['baseline_us']:.2f} -> "
                  f"{traffic['candidate_us']:.2f} us, saved {traffic['saved_us']:+.2f} us "
                  f"({traffic['speedup']:.4f}x)")
    print(f"Rows below are from {args.results}")
    for phase, rep in report.get("reproducibility", {}).items():
        spread = "unavailable" if rep["spread"] is None else f"{rep['spread']:.3%}"
        print(f"{phase}: lower wall geomean {rep['lower_wall_geomean']:.4f}, spread {spread}")

    print(f"{'id':>48} {'regime':>8} {'b_wall':>8} {'c_wall':>8} {'wall_sp':>8} {'ev_sp':>7}")
    for r in report["rows"]:
        if r["production"]:
            speedup = r["event_speedup"]
            event = f"{speedup:.3f}" if speedup is not None else "n/a"
            print(f"{r['id'][-48:]:>48} {r['regime']:>8} {r['baseline_wall_us']:8.2f} "
                  f"{r['candidate_wall_us']:8.2f} {r['wall_speedup']:8.3f} {event:>7}")
    production = [r for r in report["rows"] if r["production"]]
    if production:
        print("Largest baseline cost estimates (calls default to one, first run):")
        for r in sorted(production, key=lambda row: -row["estimated_baseline_us"])[:3]:
            print(f"  {r['id']}  baseline={r['estimated_baseline_us']:.1f}us "
                  f"saved={r['estimated_saved_us']:+.1f}us  routes={r['candidate_routes'] or 'unrecorded'}")
    for name, g in report["regimes"].items():
        print(f"\n[{name}] rows={g['rows']} calls={g['calls']}")
        if g["wall_geomean"] is None:
            print("  no PASSED production rows in this regime")
            continue
        event_geo = g["event_geomean"]
        event = f"{event_geo:.4f}" if event_geo is not None else "n/a"
        weighted = g["call_weighted_wall_geomean"]
        weighted_text = f"{weighted:.4f}" if weighted is not None else "n/a"
        print(f"  wall geomean {g['wall_geomean']:.4f}  event {event}  "
              f"call-weighted wall {weighted_text}")
        print(f"  min {g['wall_min']:.3f}  max {g['wall_max']:.3f}  below floor {len(g['below_floor'])}")
        if g.get("declared_parity"):
            print("  DECLARED PARITY: checked against the row floor only")
        elif g["aa_wall_geomean"] is not None:
            verdict = "beats A/A" if g["beats_aa"] else "does NOT beat A/A"
            print(f"  A/A {g['aa_wall_geomean']:.4f} -> {verdict}; "
                  f"1.0x target {'met' if g['meets_1x_target'] else 'not met'}")
    print()
    for name, passed in report["gates"].items():
        print(f"  gate {name:28s} {'PASS' if passed else 'FAIL'}")
    feedback = report["performance_feedback"]
    reasons = "; ".join(feedback["reasons"])
    print(f"\nPerformance feedback: {feedback['status']}" + (f" ({reasons})" if reasons else ""))
    if feedback["status"] in ("passed", "missed"):
        basis = "by calls" if feedback["basis"] == "calls" else "per call"
        reg, sav = feedback["most_costly_regression"], feedback["largest_savings"]
        reg_text = f"{reg['id']} {reg['saved_us']:+.2f} us" if reg else "none"
        sav_text = f"{sav['id']} {sav['saved_us']:+.2f} us" if sav else "none"
        print(f"  first-run row extremes ({basis}): most costly regression: {reg_text}; "
              f"largest savings: {sav_text}")
    eligibility = report["eligibility"]
    state = "eligible" if eligibility["eligible"] else "not eligible"
    reasons = ", ".join(eligibility["reasons"])
    print(f"Evidence eligibility: {state}" + (f" ({reasons})" if reasons else ""))
    verdict = "PROMOTE" if report["promote"] else "NO-GO"
    if not args.also and report["measurement"]["mode"] == "AA":
        if all(report["gates"][key] for key in (
            "run_complete_and_idle", "row_set_complete", "no_failed_rows",
        )):
            verdict = "CALIBRATION"
    elif promotable and not args.also:
        verdict = "PROVISIONAL"
    report["verdict"] = verdict
    print(f"\nVERDICT: {verdict}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return {"PROMOTE": 0, "NO-GO": 1, "PROVISIONAL": 2, "CALIBRATION": 2}[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
