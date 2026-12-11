#!/usr/bin/env python3
"""Build the Gate-2 roofline/dispatch tables from the recorded evidence.

Inputs (all measured, no synthetic numbers):
  evidence/graph/graph_sweep.json   stand-alone CUDA-graph replay per shape/arm
  evidence/graph/device_times.json  raw-profiler device-only per-call times
  evidence/run_001/benchmark.json   formal in-process ABBA vs deployed plain
  evidence/graph/qa_equivalence.json model-QA numeric evidence

Convention (sibling task qk-norm-rope): util_pct = roofline_ms / measured_ms,
roofline from the candidate's own traffic at HBM_MIXED_GBPS = 1358 GB/s
(measured C500 d2d copy, read+write).  Regime rule: bandwidth-bound when the
roofline time is >= 0.5x the measured same-traffic copy floor, else
launch/latency-bound and the measured floor is the reference.
"""

from __future__ import annotations

import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, "evidence", "graph")

HBM_MIXED_GBPS = 1358.0
PEAK_BF16_TFLOPS = 280.0
FN_BYTES = 24 * 20480 * 4          # 1,966,080
NORMW_BYTES = 5120 * 2             # 10,240
# per-token traffic (bytes)
CAND_BYTES_M = 105_440             # 2-pass: 40960+1600 | 1600+40960+10320
CAND_COMPULSORY_M = 51_200         # residual + y + post + comb
DEP_DELAYED_M = 105_472            # + pre_mix_in/out
DEP_PLAIN_M = 105_440


def flops(m):
    return 2 * m * 24 * 20480


def load(name):
    with open(os.path.join(EV, name)) as f:
        return json.load(f)


def main():
    sweep = load("graph_sweep.json")["results"]
    devt = load("device_times.json")
    bench = json.load(open(os.path.join(ROOT, "evidence/run_001/benchmark.json")))
    qa = load("qa_equivalence.json")

    rows = []
    for M_s in sorted(sweep, key=int):
        M = int(M_s)
        r = sweep[M_s]
        g = r.get("candidate", {}).get("graph_us")
        dd = r.get("deployed_delayed", {}).get("graph_us")
        dp = r.get("deployed_plain", {}).get("graph_us")
        fl = r.get("floor_copy", {}).get("graph_us")
        e1 = r.get("empty1", {}).get("graph_us")
        if not all(v is not None for v in (g, dd, dp, fl, e1)):
            continue
        # device-only basis: stand-alone graph replay minus the measured
        # empty-graph replay overhead; cross-checked against the profiler at
        # M in {4,60,384,4096,16384}.
        c_dev = g - e1
        d_dev = dd - e1
        p_dev = dp - e1
        fl_dev = max(fl - e1, 1e-9)
        prof = devt.get(M_s, {})
        prof_c = prof.get("candidate", {}).get("device_us_per_call")
        prof_d = prof.get("deployed_delayed", {}).get("device_us_per_call")
        cand_b = CAND_BYTES_M * M + FN_BYTES + NORMW_BYTES
        comp_b = CAND_COMPULSORY_M * M + FN_BYTES + NORMW_BYTES
        dep_b = DEP_DELAYED_M * M + FN_BYTES + NORMW_BYTES
        roof_us = max(
            cand_b / (HBM_MIXED_GBPS * 1e9) * 1e6,
            flops(M) / (PEAK_BF16_TFLOPS * 1e12) * 1e6,
        )
        comp_roof_us = max(
            comp_b / (HBM_MIXED_GBPS * 1e9) * 1e6,
            flops(M) / (PEAK_BF16_TFLOPS * 1e12) * 1e6,
        )
        regime = "bandwidth-bound" if roof_us >= 0.5 * fl_dev else "launch/latency-bound"
        util = 100.0 * roof_us / c_dev if c_dev > 0 else None
        comp_util = 100.0 * comp_roof_us / c_dev if c_dev > 0 else None
        floor_util = 100.0 * fl_dev / c_dev if c_dev > 0 else None
        sp_d = d_dev / c_dev
        sp_p = p_dev / c_dev
        # eligibility (user rule): util>=85, or 70<=util<85 and speedup>=1.05
        # evaluated against the production delayed contract (primary) and the
        # same-contract plain arm (secondary).
        elig_d = None
        if util is not None:
            elig_d = util >= 85.0 or (util >= 70.0 and sp_d >= 1.05)
        rows.append(
            {
                "M": M,
                "candidate_graph_us": round(g, 2),
                "deployed_delayed_graph_us": round(dd, 2),
                "deployed_plain_graph_us": round(dp, 2),
                "replay_overhead_us": round(e1, 2),
                "candidate_device_us": round(c_dev, 2),
                "deployed_delayed_device_us": round(d_dev, 2),
                "deployed_plain_device_us": round(p_dev, 2),
                "profiler_candidate_us": round(prof_c, 2) if prof_c else None,
                "profiler_deployed_delayed_us": round(prof_d, 2) if prof_d else None,
                "floor_copy_device_us": round(fl_dev, 2),
                "candidate_actual_bytes": cand_b,
                "compulsory_bytes": comp_b,
                "roofline_us": round(roof_us, 2),
                "compulsory_roofline_us": round(comp_roof_us, 2),
                "regime": regime,
                "util_pct": round(util, 1) if util else None,
                "compulsory_util_pct": round(comp_util, 1) if comp_util else None,
                "util_vs_measured_floor_pct": round(floor_util, 1) if floor_util else None,
                "speedup_vs_deployed_delayed": round(sp_d, 3),
                "speedup_vs_deployed_plain": round(sp_p, 3),
                "eligible_vs_delayed": bool(elig_d) if elig_d is not None else None,
            }
        )

    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    with open(os.path.join(ROOT, "docs/roofline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'M':>6} {'cand_dev':>9} {'depD_dev':>9} {'depP_dev':>9} {'spD':>6} {'spP':>6} {'util%':>6} {'comp_util%':>10} {'floor%':>7} {'regime':>22} {'elig':>5}")
    for r in rows:
        print(
            f"{r['M']:>6} {r['candidate_device_us']:9.1f} "
            f"{r['deployed_delayed_device_us']:9.1f} "
            f"{r['deployed_plain_device_us']:9.1f} "
            f"{r['speedup_vs_deployed_delayed']:6.3f} "
            f"{r['speedup_vs_deployed_plain']:6.3f} "
            f"{r['util_pct']:6.1f} {r['compulsory_util_pct']:10.1f} "
            f"{r['util_vs_measured_floor_pct']:7.1f} {r['regime']:>22} "
            f"{str(r['eligible_vs_delayed']):>5}"
        )

    # Gate 1 arithmetic
    print("\nGate 1 (TPOT 23.09 ms, 79 mhc_pre calls/step):")
    for label, M_s in (("bs=15 (M=60)", "60"), ("bs=1 (M=4)", "4")):
        r = next(x for x in rows if x["M"] == int(M_s))
        f = 79 * r["deployed_delayed_device_us"] / 23090.0
        S = r["speedup_vs_deployed_delayed"]
        delta = (1 - 1 / ((1 - f) + f / S)) * 100
        f2 = 79 * r["deployed_plain_device_us"] / 23090.0
        S2 = r["speedup_vs_deployed_plain"]
        delta2 = (1 - 1 / ((1 - f2) + f2 / S2)) * 100
        print(
            f"  {label}: delayed f={f*100:.2f}% S={S:.3f} D={delta:.2f}% | "
            f"plain f={f2*100:.2f}% S={S2:.3f} D={delta2:.2f}%"
        )
    print("\nFormal ABBA (run_001, deployed plain baseline):")
    for w in bench["workloads"]:
        print(
            f"  {w['name']:>14} base={w['baseline_median_ms']*1e3:8.2f}us "
            f"cand={w['median_ms']*1e3:8.2f}us x{w['speedup']:.3f} "
            f"AA={w['aa_measured_pct']:.2f}% clocks={w['clock_before_mhz']}/{w['clock_after_mhz']}"
        )
    print(f"  weighted={bench['weighted_speedup']:.3f}")
    print("\nQA equivalence (deployed mcoplib oracle):")
    for M_s, r in qa.items():
        print(
            f"  M={M_s}: |dpre| max={r['pre_prev_vs_pre_cur']['max_abs']:.3f} "
            f"mean={r['pre_prev_vs_pre_cur']['mean_abs']:.3f}; "
            f"y(plain vs delayed-own) max={r['y_delayed_own_vs_plain']['max_abs']:.4f} "
            f"mean={r['y_delayed_own_vs_plain']['mean_abs']:.2e}; "
            f"y(stale vs own) max={r['y_delayed_prev_vs_delayed_own']['max_abs']:.3f} "
            f"mean={r['y_delayed_prev_vs_delayed_own']['mean_abs']:.3f}"
        )


if __name__ == "__main__":
    main()
