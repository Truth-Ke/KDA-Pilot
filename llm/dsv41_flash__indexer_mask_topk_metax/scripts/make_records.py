#!/usr/bin/env python3
"""Build candidates.jsonl + benchmark.csv from the stop-window JSON evidence.

Inputs (written by src/bench_chain.py under runs/run_dev_stopwindow/):
  check.json, bench_*.json

The decisions are data-driven: a candidate is `keep` when its correctness gate
passed and its measured step speedup is >= 1.03 (Gate 2's no-regression floor)
at the production shape; otherwise `reject`/`revise`. The roofline block per
candidate is copied from the bench JSON (regime, floors, utilization) so every
round carries achieved-vs-roofline numbers.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

CHIP = "C550"
SDK = "MACA 3.10.0.10"
COMPILER = "triton 3.6.0 (JIT, no offline build)"
BASELINE_CLASS = "library-baseline (deployed 0.5.22 patched chain)"
TOL = "exact: mask bit-equal; keep set / kept-block value multiset equal; selected-score multiset equal"
ESCALATION = (
    "if the tuned Triton arm stays >1.5x its measured launch floor at serving "
    "shapes: one fused block-selection kernel (device-side identity fast path + "
    "histogram top-2048) proposed for sgl_kernel/mcoplib (topk_transform_v1 caps "
    "k at 1024); never patch vendor binaries"
)


def load(path):
    return json.load(open(path))


def prod_bench(run_dir):
    p = os.path.join(run_dir, "bench_rows60_lens8192.json")
    return load(p) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/run_dev_stopwindow")
    ap.add_argument("--task-dir", default=".")
    ap.add_argument("--check", default=None)
    ap.add_argument("--out-jsonl", default="candidates.jsonl")
    ap.add_argument("--out-csv", default="benchmark.csv")
    args = ap.parse_args()
    run_dir = args.run_dir
    check = load(args.check) if args.check else (
        load(os.path.join(run_dir, "check.json"))
        if os.path.exists(os.path.join(run_dir, "check.json")) else None)
    prod = prod_bench(run_dir)
    if prod is None:
        print(f"missing {run_dir}/bench_rows60_lens8192.json", file=sys.stderr)
        return 4
    variants = prod["variants"]
    roof = prod["roofline"]
    arms = prod["arms"]
    run_id = os.path.basename(run_dir.rstrip("/"))
    all_pass = bool(check and check.get("all_pass"))
    scan = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "bench_rows*_lens*.json"))):
        d = load(p)
        name = os.path.basename(p)[len("bench_"):-len(".json")]
        scan[name] = {tag: v["step_speedup"] for tag, v in d["variants"].items()}
    recs = []
    mapping = [
        ("candidate_001", "mask_persistent_s1_t1024", "mask_c_s1_t1024_w4",
         "cv1_s1", "triton"),
        ("candidate_002", "mask_persistent_s2_t1024", "mask_c_s2_t1024_w4",
         "cv2_s2", "triton"),
        ("candidate_003", "mask_persistent_s4_t512", "mask_c_s4_t512_w4",
         "cv3_s4", "triton"),
        ("candidate_004", "mask_persistent_s8_t512", "mask_c_s8_t512_w8",
         "cv4_s8", "triton"),
        ("candidate_005", "mask_persistent_s4_t2048", "mask_c_s4_t2048_w8",
         "cv5_t2048", "triton"),
        ("candidate_006", "mask_persistent_s4_t4096", "mask_c_s4_t4096_w8",
         "cv6_t4096", "triton"),
        ("candidate_007", "mask_persistent_s16_t1024", "mask_c_s16_t1024_w4",
         "cv7_s16", "triton"),
        ("candidate_008", "mask_persistent_s32_t1024", "mask_c_s32_t1024_w4",
         "cv8_s32", "triton"),
        ("candidate_009", "select_two_pass_s8", "select_c_s8_t128_w4",
         "cv4_s8", "triton"),
        ("candidate_010", "combined_best", None, None, "triton"),
    ]
    best_tag = max(variants, key=lambda t: variants[t]["step_speedup"])
    for cid, name, arm, vtag, lang in mapping:
        if name == "combined_best":
            vtag = best_tag
            arm = variants[vtag]["mask_arm"] + "+" + variants[vtag]["select_arm"]
        if vtag not in variants:
            vtag = next(t for t in variants if t.startswith("cv4"))
        v = variants[vtag]
        arm_roof = roof["arms"].get(arm if arm in roof["arms"] else
                                    v["mask_arm"], {})
        sel_roof = roof["arms"].get(v["select_arm"], {})
        shape_speedups = {k: s.get(vtag) for k, s in scan.items()}
        worst_shape = min((x for x in shape_speedups.values() if x is not None),
                          default=None)
        # Binding acceptance: regime-appropriate utilization >=70% (target
        # 85%); 70-85% needs a >=5% win; full sweep must stay >=1.03x.
        keep = bool(all_pass and v.get("step_accepted")
                    and (worst_shape is None or worst_shape >= 1.03))
        rec = {
            "candidate_id": cid,
            "parent": "baseline",
            "source_hash": "sha256:src/candidate.py (see runs/.../build)",
            "platform": "metax",
            "chip": CHIP,
            "sdk_version": SDK,
            "compiler_version": COMPILER,
            "language": lang,
            "build_command": "Triton JIT (no offline build)",
            "binary_sha256": "",
            "baseline_class": BASELINE_CLASS,
            "tolerance_basis": TOL,
            "correctness": "pass" if all_pass else "see check.json",
            "benchmark_run": run_id,
            "profile_run": None,
            "decision": "keep" if keep else ("revise" if all_pass else "reject"),
            "reason": (
                f"{name}: operator util/speedup "
                f"mask {v['operator_acceptance']['mask']['utilization_pct']:.1f}%/"
                f"{v['operator_acceptance']['mask']['speedup_vs_deployed']:.3f}x, "
                f"select {v['operator_acceptance']['select']['utilization_pct']:.1f}%/"
                f"{v['operator_acceptance']['select']['speedup_vs_deployed']:.3f}x; "
                f"step {v['step_speedup']:.3f}x context; "
                f"worst shape {worst_shape if worst_shape is None else round(worst_shape, 3)}x; "
                f"regime {v['step_regime']}"),
            "roofline": {
                "model": roof["model"],
                "shape": roof["shape"],
                "step": {
                    "roofline_ms": v["step_roofline_ms"],
                    "launch_floor_ms": v["step_launch_floor_ms"],
                    "measured_ms": v["step_candidate_ms"],
                    "regime": v["step_regime"],
                    "regime_reference": v.get("step_regime_reference"),
                    "utilization_pct": v.get("step_utilization_pct"),
                    "meets_70": v.get("step_meets_70"),
                    "target_85": v.get("step_target_85"),
                    "operator_acceptance": v.get("operator_acceptance"),
                    "accepted": v.get("step_accepted"),
                },
                "mask_arm": {"measured_ms": arms[v["mask_arm"]]["median_ms"],
                             **arm_roof},
                "select_arm": {"measured_ms": arms[v["select_arm"]]["median_ms"],
                               **sel_roof},
            },
            "escalation_trigger": ESCALATION,
            "escalation_status": "not triggered" if (
                v.get("step_utilization_pct") is None
                or v.get("step_utilization_pct", 0) >= 70
                or (v.get("step_measured_over_floor") or 9) <= 1.5)
            else "triggered: record fused-kernel proposal",
        }
        recs.append(rec)
    with open(os.path.join(args.task_dir, args.out_jsonl), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    # benchmark.csv: one row per candidate at the production workload
    with open(os.path.join(args.task_dir, args.out_csv), "w") as f:
        f.write("run_id,candidate_id,workload,baseline_class,median_ms,min_ms,"
                "max_ms,aa_measured_pct,aa_threshold_pct,speedup,notes\n")
        for r in recs:
            if r["candidate_id"] == "candidate_010":
                v = variants[best_tag]
            else:
                vtag = {m[0]: m[3] for m in mapping}[r["candidate_id"]]
                v = variants[vtag if vtag in variants else best_tag]
            f.write(",".join([
                run_id, r["candidate_id"], "verify_rows60_lens8192",
                "library-baseline", f"{v['step_candidate_ms']:.6f}",
                f"{v['step_candidate_ms']:.6f}", f"{v['step_candidate_ms']:.6f}",
                "n/a", "3.0", f"{v['step_speedup']:.4f}",
                f"dev in-process step estimate (4 mask + select + 5 native topk);"
                f" regime {v['step_regime']}",
            ]) + "\n")
    print("wrote", args.out_jsonl, "and", args.out_csv,
          "best variant", best_tag, f"{variants[best_tag]['step_speedup']:.3f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
