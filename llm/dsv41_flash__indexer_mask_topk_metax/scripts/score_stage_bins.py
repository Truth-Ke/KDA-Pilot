#!/usr/bin/env python3
"""Per-bin (per verify step) score-stage kernel times from the 0.5.22 trace.

Reuses the launch-correlation attribution of scripts/analyze_trace.py, but
keeps per-bin records so the steady state can be separated from the first bin.
"""
import bisect
import gzip
import json
import re
import statistics as st
import sys

STEP_RE = re.compile(r"^step\[([A-Za-z0-9_]+)([^\]]*)\]$")

def open_trace(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.load(open(path))

def is_kernel(e):
    return str(e.get("cat", "")) in ("kernel", "gpu_kernel", "Kernel", "kernel_gpu")

def is_step_annotation(e):
    return str(e.get("name", "")).startswith("step[") and str(e.get("cat",""))=="user_annotation"

def tag_of(name):
    if "paged_mqa_logits_flat_walk" in name:
        return "logits_store" if "MqaStore)1" in name else "logits_nostore"
    if "build_paged_mqa_logits" in name:
        return "schedule"
    if "topk_transform_kernel" in name:
        return "topk_v1"
    if "topk_main_kernel" in name:
        return "topk_v2"
    if "mbtopk" in name:
        return "mbtopk"
    if "q_indexer_rope_hadamard_quant" in name:
        return "qquant"
    if "gather_int8_index_k" in name:
        return "kgather"
    return None

def main():
    path = sys.argv[1]
    events = open_trace(path).get("traceEvents") or []
    kernels = [e for e in events if is_kernel(e)]
    anns = sorted([e for e in events if str(e.get("name","")).startswith("step[")], key=lambda e: e["ts"])
    cpu_anns = [a for a in anns if "gpu" not in str(a.get("cat", "")).lower()]
    rt_by_corr = {}
    for e in events:
        if str(e.get("cat", "")) != "cuda_runtime":
            continue
        c = (e.get("args") or {}).get("correlation")
        if c is not None:
            rt_by_corr.setdefault(c, []).append(e)
    use = sorted(cpu_anns if (rt_by_corr and cpu_anns) else anns, key=lambda e: e["ts"])
    for i, a in enumerate(use):
        if (a.get("dur") or 0) <= 0:
            nxt = use[i+1]["ts"] if i+1 < len(use) else None
            a["dur"] = max(0.0, (nxt - a["ts"]) if nxt is not None else 0.0)
    starts = [a["ts"] for a in use]
    per = [[] for _ in use]
    for k in kernels:
        c = (k.get("args") or {}).get("correlation")
        launch = max(rt_by_corr[c], key=lambda e: e.get("dur") or 0) if (c is not None and c in rt_by_corr) else None
        if launch is not None:
            i = bisect.bisect_right(starts, launch["ts"]) - 1
            if i >= 0 and launch["ts"] <= use[i]["ts"] + (use[i].get("dur") or 0) + 1.0:
                per[i].append(k)
            continue
        i = bisect.bisect_right(starts, k["ts"]) - 1
        if i >= 0 and k["ts"] <= use[i]["ts"] + (use[i].get("dur") or 0) + 1.0:
            per[i].append(k)
    bins = []
    for a, kl in zip(use, per):
        m = STEP_RE.match(a["name"])
        if not m or m.group(1).upper() != "VERIFY":
            continue
        rec = {"span_us": float(a.get("dur") or 0), "tags": {}}
        for k in kl:
            t = tag_of(str(k.get("name", "")))
            if t:
                rec["tags"][t] = rec["tags"].get(t, 0.0) + float(k.get("dur") or 0)
        bins.append(rec)
    out = {"trace": path, "verify_bins": len(bins), "bins": bins}
    keys = sorted({t for b in bins for t in b["tags"]})
    summary = {}
    for t in keys:
        vals = [b["tags"].get(t, 0.0) for b in bins]
        first, steady = vals[0], vals[1:]
        summary[t] = {"bin0": first, "steady_median": st.median(steady),
                      "steady_mean": st.mean(steady), "steady_min": min(steady),
                      "steady_max": max(steady), "all_mean": st.mean(vals)}
    spans = [b["span_us"] for b in bins]
    out["summary"] = summary
    out["span"] = {"bin0": spans[0], "steady_median": st.median(spans[1:]),
                   "steady_mean": st.mean(spans[1:]), "steady_max": max(spans[1:])}
    name = "runs/run_dev_gate0/score_stage_bins.json"
    json.dump(out, open(name, "w"), indent=1)
    print("verify bins:", len(bins))
    print(f"{'tag':16s} {'bin0':>9s} {'med(1..)':>9s} {'mean':>9s} {'min':>9s} {'max':>9s}")
    for t, s in sorted(summary.items(), key=lambda kv: -kv[1]["steady_median"]):
        print(f"{t:16s} {s['bin0']:9.1f} {s['steady_median']:9.1f} {s['steady_mean']:9.1f} "
              f"{s['steady_min']:9.1f} {s['steady_max']:9.1f}")
    print("span_us:", {k: round(v, 1) for k, v in out["span"].items()})

if __name__ == "__main__":
    main()
