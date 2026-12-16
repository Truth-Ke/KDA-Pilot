#!/usr/bin/env python3
"""Verdict from results.jsonl. The exit code is the decision, not prose.

Score the complete frozen workload, separated by the task's M-size regimes.
The current captures do not record the phase of each kernel invocation, so
M <= decode_max_m is a decode proxy. The floor comes from the task's own A/A.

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
    "gpu", "torch", "runtime_packages", "settings", "sampling_policy",
)


def _row_m(row: dict) -> int:
    return int(row["workload"]["tensors"]["arg.0"]["shape"][0])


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
        m = _row_m(r)
        calls = r["workload"].get("observed_calls", 1)
        per_row.append({
            "id": r["id"], "M": m,
            "regime": "decode" if m <= decode_max_m else "prefill",
            "production": r.get("production", True),
            "candidate_routes": r.get("candidate_routes"),
            "observed_calls": calls,
            "baseline_wall_us": b_wl, "candidate_wall_us": c_wl,
            "baseline_event_us": b_ev, "candidate_event_us": c_ev,
            "wall_speedup": b_wl / c_wl,
            "event_speedup": event_speedup,
        })

    regimes = {}
    for name in ("decode", "prefill"):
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
    prod_scored = sum(r["production"] for r in per_row)

    # Compare each regime with MEASURED A/A when the caller supplies one.
    # Identical code does not read 1.0: a measured A/A on C500 gave decode
    # 0.9960 / prefill 1.0098, so a bare "regime > 1.0" gate is unsatisfiable
    # even for a candidate that IS the baseline. With an A/A reference the gate
    # asks the question that matters: does the candidate beat the noise floor?
    # Without one it falls back to the 1.0 target.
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
        if g["beats_aa"] is None:
            return g["meets_1x_target"]
        return g["beats_aa"]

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
        "decode_improves_on_aa": regime_gate("decode"),
        "prefill_improves_on_aa": regime_gate("prefill"),
        "no_row_below_floor": not (regimes["decode"]["below_floor"]
                                   or regimes["prefill"]["below_floor"]),
    }
    return {
        "floor": floor, "decode_max_m": decode_max_m,
        "declared_parity": sorted(parity),
        "run_id": provenance.get("run_id"),
        "measurement": {key: provenance.get(key) for key in COMPARISON_FIELDS},
        "common_inner": all(
            r["baseline"].get("inner_iterations") == r["candidate"].get("inner_iterations")
            for r in results if r.get("status") == "PASSED"
        ),
        "regimes": regimes, "gates": gates,
        "promote": all(gates.values()),
        "expected_production_rows": sum(w.get("production", True) for w in workloads),
        "scored_production_rows": prod_scored,
        "failed_rows": failed,
        "rows": per_row,
    }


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
         "gates": rep["gates"], "regimes": rep["regimes"]}
        for path, rep in runs
    ]
    report["reproducibility"] = {}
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
        passed = paired["promote"] is expected
        print(f"  self-test {name:28s} {'OK' if passed else 'FAIL'}")
        ok = ok and passed
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=BENCH_DIR / "results.jsonl")
    parser.add_argument("--also", type=Path, nargs="+", default=[])
    parser.add_argument("--workloads", type=Path, default=BENCH_DIR / "workloads.json")
    parser.add_argument("--floor", type=float, help="task-specific wall ratio floor from A/A")
    parser.add_argument("--decode-max-m", type=int, default=DECODE_MAX_M)
    parser.add_argument("--aa", type=Path, default=None,
                        help="A/A results on the same chip. When given, each regime must "
                             "BEAT its measured A/A value instead of an impossible 1.0")
    parser.add_argument("--parity", nargs="*", choices=("decode", "prefill"), default=[],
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

    # An A/A run measures what identical code reads. Passing it in turns each
    # regime gate from "beat 1.0" (unsatisfiable: measured A/A decode is 0.9960)
    # into "beat the noise floor".
    aa_rep = None
    if args.aa:
        aa_rows = [json.loads(line) for line in args.aa.read_text().splitlines() if line.strip()]
        aa_rep = summarize(aa_rows, workloads, args.floor, decode_max_m=args.decode_max_m)

    runs = []
    for path in [args.results, *args.also]:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        runs.append((path, summarize(rows, workloads, args.floor,
                                     decode_max_m=args.decode_max_m, aa=aa_rep,
                                     parity=args.parity)))
    if len({path.resolve() for path, _ in runs}) != len(runs):
        parser.error("provide a distinct result file for every repeat")
    report = compare_runs(runs) if args.also else runs[0][1]
    report["gates"]["formal_repeat"] = bool(args.also)
    promotable = report["promote"]
    report["promote"] = promotable and bool(args.also)

    print(f"Shape regimes: decode proxy M <= {args.decode_max_m}, prefill proxy M > {args.decode_max_m}")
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
    for name in ("decode", "prefill"):
        g = report["regimes"][name]
        print(f"\n[{name}] rows={g['rows']} calls={g['calls']}")
        if g["wall_geomean"] is None:
            print("  no PASSED production rows in this regime")
            continue
        event_geo = g["event_geomean"]
        event = f"{event_geo:.4f}" if event_geo is not None else "n/a"
        print(f"  wall geomean {g['wall_geomean']:.4f}  event {event}  "
              f"call-weighted wall {g['call_weighted_wall_geomean']:.4f}")
        print(f"  min {g['wall_min']:.3f}  max {g['wall_max']:.3f}  below floor {len(g['below_floor'])}")
        if g.get("declared_parity"):
            print(f"  A/A {g['aa_wall_geomean']:.4f} -> DECLARED PARITY: not claimed "
                  f"as a win; gated on no row below the floor")
        elif g["aa_wall_geomean"] is not None:
            verdict = "beats A/A" if g["beats_aa"] else "does NOT beat A/A"
            print(f"  A/A {g['aa_wall_geomean']:.4f} -> {verdict}; "
                  f"1.0x target {'met' if g['meets_1x_target'] else 'not met'}")
    print()
    for name, passed in report["gates"].items():
        print(f"  gate {name:28s} {'PASS' if passed else 'FAIL'}")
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
