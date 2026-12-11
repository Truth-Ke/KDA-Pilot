#!/usr/bin/env python3
"""Gate 0 (indexer_k direction): per-step window and kernel-share analysis.

CPU-only; reads the production profile_by_stage trace already used by the
sibling task (indexer-scores-c550/runs/run_dev_gate0/trace/...json.gz).

For each `step[...]` window (gpu_user_annotation, tid 13):
  * window duration (us)
  * total kernel device time inside the window (us) and its share
  * fused_norm_rope_indexer (deployed V4.1 K norm+rope) time/calls
  * fused_q_indexer_rope_hadamard_quant (Q prep) time/calls
  * any kernel name matching fused_k_indexer / indexer_k / k_indexer (the
    V3.2 DSA pair the direction names) — expected absent on this model
"""
import gzip
import json
import re
import sys

TRACE = ("/home/tk/work_new/data/kda-tasks/indexer-scores-c550/"
         "runs/run_dev_gate0/trace/1796883584.064799-TP-0-DECODE.trace.json.gz")
OUT = "/home/tk/work_new/data/kda-tasks/indexer-score-stream-c550/docs/indexer_k_trace.json"
PAT = {
    "k_norm_rope_indexer": r"fused_norm_rope_indexer",
    "q_indexer_rope_quant": r"fused_q_indexer_rope_hadamard_quant",
    "v32_k_indexer_pair": r"fused_k_indexer_norm_rope|k_indexer_norm_rope",
    "indexer_any": r"indexer",
}


def main():
    with gzip.open(TRACE) as f:
        ev = json.load(f)["traceEvents"]
    steps = [e for e in ev if e.get("cat") == "gpu_user_annotation"
             and e.get("tid") == 13 and e["name"].startswith("step[")]
    steps.sort(key=lambda e: e["ts"])
    kernels = [e for e in ev if e.get("cat") == "kernel"]

    # attribute each kernel to the first step window containing its start
    per = {}
    names = {}
    for e in kernels:
        st = None
        for s in steps:
            if s["ts"] <= e["ts"] < s["ts"] + s["dur"]:
                st = s["name"]
                break
        if st is None:
            continue
        d = per.setdefault(st, {"kernels_us": 0.0, "count": 0,
                                "pat_us": {}, "pat_calls": {}})
        d["kernels_us"] += e["dur"]
        d["count"] += 1
        for key, pat in PAT.items():
            if re.search(pat, e["name"]):
                d["pat_us"][key] = d["pat_us"].get(key, 0.0) + e["dur"]
                d["pat_calls"][key] = d["pat_calls"].get(key, 0) + 1
                names.setdefault(key, set()).add(e["name"])
                break

    windows = {}
    for s in steps:
        windows.setdefault(s["name"], []).append(s)

    out = {"trace": TRACE,
           "windows": {k: len(v) for k, v in windows.items()},
           "per_stage": {}}
    for name, ws in windows.items():
        n = len(ws)
        agg = per.get(name, {"kernels_us": 0.0, "count": 0,
                             "pat_us": {}, "pat_calls": {}})
        wall = sum(s["dur"] for s in ws) / n
        kus = agg["kernels_us"] / n
        out["per_stage"][name] = {
            "steps": n,
            "window_wall_us_per_step": round(wall, 1),
            "kernels_us_per_step": round(kus, 1),
            "kernel_busy_fraction_pct": round(100 * kus / wall, 2) if wall else None,
            "pattern_us_per_step": {k: round(v / n, 2)
                                    for k, v in agg["pat_us"].items()},
            "pattern_calls_per_step": {k: round(v / n, 2)
                                       for k, v in agg["pat_calls"].items()},
            "pattern_share_of_kernel_time_pct": {
                k: round(100 * (v / n) / (kus or 1), 4)
                for k, v in agg["pat_us"].items()},
        }
    out["matched_kernel_names"] = {k: sorted(v) for k, v in names.items()}
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
