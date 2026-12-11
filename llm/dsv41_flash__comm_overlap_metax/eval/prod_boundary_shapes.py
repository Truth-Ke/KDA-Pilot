#!/usr/bin/env python3
"""Per-call boundary chain at VERIFY bs=1 vs bs=15 in the production trace.

Reproduces analysis/prod_boundary_shapes.json, used by docs/c7_gate01.md
§1.1b. Kernels are assigned to step windows by midpoint; per-call medians are
taken across windows, which normalizes annotation truncation.

Usage: python3 -I prod_boundary_shapes.py <trace.json.gz> [--json-out out.json]
"""
import bisect
import gzip
import json
import re
import statistics as st
import sys
from collections import defaultdict

NAMES = [
    "mcclKernel_AllReduce_FC8_Sum",
    "mcclKernel_AllReduce_FC8_LL_Sum",
    "mhc_post_tilelang_split_hidden_kernel",
    "_stats_kernel",
    "_fuse_kernel",
    "_per_token_quant_int8",
]


def main():
    path = sys.argv[1]
    out = None
    if "--json-out" in sys.argv:
        out = sys.argv[sys.argv.index("--json-out") + 1]
    ev = json.load(gzip.open(path, "rt"))
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    ann = [e for e in ev if e.get("ph") == "X"
           and e.get("name", "").startswith("step[") and e.get("dur")]
    ann.sort(key=lambda e: e["ts"])
    k = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel" and e.get("dur")]
    k.sort(key=lambda e: e["ts"])
    starts = [e["ts"] for e in k]
    groups = defaultdict(list)
    for a, b in zip(ann, ann[1:]):
        lo, hi = a["ts"], b["ts"]
        i, j = bisect.bisect_left(starts, lo), bisect.bisect_left(starts, hi)
        agg, calls = defaultdict(float), defaultdict(int)
        for e in k[i:j]:
            mid = e["ts"] + e["dur"] / 2
            if not (lo <= mid < hi):
                continue
            for n in NAMES:
                if n in e["name"]:
                    agg[n] += e["dur"]
                    calls[n] += 1
                    break
        m = re.match(r"step\[([A-Z]+) bs=(\d+)", a["name"])
        if not m:
            continue
        key = (m.group(1), int(m.group(2)))
        per = {n: (agg[n] / calls[n] if calls[n] else None) for n in NAMES}
        groups[key].append({"span_ms": (hi - lo) / 1000, "calls": dict(calls),
                            "sum_ms": {n: agg[n] / 1000 for n in NAMES},
                            "per_call_us": per})

    result = {}
    for key, wins in groups.items():
        if key[0] != "VERIFY":
            continue
        full = max(wins, key=lambda w: w["span_ms"])
        med = {}
        for n in NAMES:
            vals = [w["per_call_us"][n] for w in wins if w["per_call_us"][n] is not None]
            med[n] = round(st.median(vals), 2) if vals else None
        result[f"VERIFY_bs{key[1]}"] = {
            "windows": len(wins),
            "full_window_span_ms": round(full["span_ms"], 2),
            "full_window_calls": full["calls"],
            "median_per_call_us": med,
            "full_window_sum_ms": {n: round(v, 3) for n, v in full["sum_ms"].items()},
        }
    print(json.dumps(result, indent=1))
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
