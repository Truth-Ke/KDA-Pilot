#!/usr/bin/env python3
"""Summarize the production decode trace for Gate 0/1.

Clean decode steps = scheduler.run_batch spans that contain no sparse-prefill
attention kernel and are shorter than 100 ms (the profiling window also
contained prefill batches, recorded as much longer spans with the sparse
prefill kernel and a large all-reduce).
"""

import gzip
import json
import statistics
import sys
from collections import defaultdict

MAIN = "flash_fwd_splitkv_sparse_mla_kernel"
COMBINE = "flash_fwd_splitkv_mla_combine_kernel"
SCHED = "get_mla_metadata_kernel"
IDX_MQA = "mqa_logits"
IDX_MASK = "_mask_candidate_scores_kernel"
IDX_SCHED = "build_paged_mqa_logits"
PREFILL = "sparse_attn_global_fwd_kernel"


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)["traceEvents"]


def main():
    path = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    ev = load(path)
    X = [e for e in ev if e.get("ph") == "X" and e.get("dur", 0) > 0]
    kern = [e for e in X if (e.get("cat") or "").lower() == "kernel"]
    steps = sorted(
        (e for e in X if "run_batch" in (e.get("name") or "")
         and (e.get("cat") or "").lower() == "user_annotation"),
        key=lambda e: e["ts"])
    spans = [(a["ts"], b["ts"]) for a, b in zip(steps, steps[1:])]

    clean = []
    contaminated = []
    for i, (t0, t1) in enumerate(spans):
        ks = [k for k in kern if t0 <= k["ts"] < t1]
        bad = (t1 - t0 > 100000 or any(PREFILL in k["name"] for k in ks))
        (contaminated if bad else clean).append((i, t0, t1, ks))

    def stat(ks, pred):
        sel = [k for k in ks if pred(k["name"])]
        return len(sel), sum(k["dur"] for k in sel)

    agg = defaultdict(lambda: [0, 0.0])
    wall, total = [], []
    per_step = []
    for i, t0, t1, ks in clean:
        wall.append(t1 - t0)
        total.append(sum(k["dur"] for k in ks))
        for k in ks:
            a = agg[k["name"]]
            a[0] += 1
            a[1] += k["dur"]
        row = {"step": i, "wall_us": t1 - t0,
               "kernel_us": sum(k["dur"] for k in ks)}
        for tag, pred in (
            ("main", lambda n: MAIN in n),
            ("combine", lambda n: COMBINE in n),
            ("sched", lambda n: SCHED in n),
            ("idx_mqa", lambda n: IDX_MQA in n),
            ("idx_mask", lambda n: IDX_MASK in n),
            ("idx_sched", lambda n: IDX_SCHED in n),
        ):
            c, d = stat(ks, pred)
            row[tag + "_calls"] = c
            row[tag + "_us"] = d
        per_step.append(row)

    n = len(clean)
    wall_mean = statistics.mean(wall)
    wall_med = statistics.median(wall)
    kernel_mean = statistics.mean(total)

    def s(tag):
        return sum(r[tag + "_us"] for r in per_step) / n

    def c(tag):
        return sum(r[tag + "_calls"] for r in per_step) / n

    core_us = s("main") + s("combine")
    all_attn_us = core_us + s("sched")
    idx_us = s("idx_mqa") + s("idx_mask") + s("idx_sched")

    def f(x):
        return x / wall_mean

    def amd(fr, sp):
        return 100.0 * (1.0 / ((1.0 - fr) + fr / sp) - 1.0)

    res = {
        "trace": path,
        "clean_steps": n,
        "clean_step_indices": [r["step"] for r in per_step],
        "contaminated_steps": [
            {"step": i, "wall_us": t1 - t0, "reason":
             "sparse-prefill kernel and/or span >100 ms"}
            for i, t0, t1, _ in contaminated],
        "step_wall_us_mean": wall_mean,
        "step_wall_us_median": wall_med,
        "kernel_us_mean": kernel_mean,
        "main_splitkv": {"calls_per_step": c("main"), "us_per_step": s("main")},
        "combine": {"calls_per_step": c("combine"), "us_per_step": s("combine")},
        "flashmla_scheduler": {"calls_per_step": c("sched"),
                               "us_per_step": s("sched")},
        "indexer_mqa_logits": {"calls_per_step": c("idx_mqa"),
                               "us_per_step": s("idx_mqa")},
        "indexer_mask": {"calls_per_step": c("idx_mask"),
                         "us_per_step": s("idx_mask")},
        "indexer_sched": {"calls_per_step": c("idx_sched"),
                          "us_per_step": s("idx_sched")},
        "attention_core_us_per_step": core_us,
        "attention_incl_scheduler_us_per_step": all_attn_us,
        "f_attention_core_pct": 100.0 * f(core_us),
        "f_attention_core_of_kernel_time_pct": 100.0 * core_us / kernel_mean,
        "f_flashmla_scheduler_pct": 100.0 * f(s("sched")),
        "f_combine_pct": 100.0 * f(s("combine")),
        "f_indexer_pct": 100.0 * f(idx_us),
        "amdahl_pct": {
            "attention_core": {f"S={sp}": amd(f(core_us), sp)
                               for sp in (1.05, 1.2, 1.5, 2.0)},
            "combine_only": {f"S={sp}": amd(f(s("combine")), sp)
                             for sp in (1.2, 1.5, 2.0, 4.0)},
            "flashmla_scheduler": {f"S={sp}": amd(f(s("sched")), sp)
                                   for sp in (2.0, 4.0, 8.0, 1e9)},
        },
        "top_kernels": sorted(
            ({"name": k, "calls_per_step": v[0] / n, "us_per_step": v[1] / n}
             for k, v in agg.items()),
            key=lambda r: -r["us_per_step"])[:20],
    }
    print(json.dumps(res, indent=2))
    if out:
        with open(out, "w") as fo:
            json.dump(res, fo, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
