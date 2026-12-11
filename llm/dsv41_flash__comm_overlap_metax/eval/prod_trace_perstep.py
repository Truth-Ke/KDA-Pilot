#!/usr/bin/env python3
"""Per-step kernel costs in the bs=15 VERIFY windows of the production trace.

Reproduces the table quoted in docs/quant_fusion_analysis.md and STATUS.md:
AllReduce vs the dependent mHC post / HC-pre / norm / int8-quant chain.

Usage: python3 -I prod_trace_perstep.py <trace.json.gz> [--json-out out.json]
"""
import bisect
import gzip
import json
import statistics as st
import sys
from collections import defaultdict

NAMES = [
    "mcclKernel_AllReduce_FC8_LL_Sum",
    "mcclKernel_AllReduce_FC8_Sum",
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

    ann = [e for e in ev if e.get("ph") == "X" and "step" in e.get("name", "").lower() and e.get("dur")]
    ann.sort(key=lambda e: e["ts"])
    k = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel" and e.get("dur")]
    k.sort(key=lambda e: e["ts"])
    starts = [e["ts"] for e in k]

    # The trace ends with the bs=15 decode steps; take the last 10 annotations
    # and aggregate kernels whose midpoint falls in [start_i, start_i+1).
    windows = []
    for a, b in zip(ann[-10:], ann[-9:]):
        lo, hi = a["ts"], b["ts"]
        i, j = bisect.bisect_left(starts, lo), bisect.bisect_left(starts, hi)
        agg = defaultdict(float)
        calls = defaultdict(int)
        for e in k[i:j]:
            mid = e["ts"] + e["dur"] / 2
            if not (lo <= mid < hi):
                continue
            for n in NAMES:
                if n in e["name"]:
                    agg[n] += e["dur"]
                    calls[n] += 1
                    break
        windows.append({"label": a["name"], "span_ms": (hi - lo) / 1000,
                        "calls": dict(calls), "ms": {n: agg[n] / 1000 for n in NAMES}})

    # The largest window is the full VERIFY bs=15 step (the others are partial
    # annotation slices); report it and the median across full-size windows.
    full = max(windows, key=lambda w: w["span_ms"])
    # Only the quant that follows _fuse_kernel belongs to this chain (measured:
    # 1659/1659 _fuse_kernel calls are followed by _per_token_quant_int8). The
    # window also contains unrelated quant calls (before GEMMs), so scale the
    # quant cost by the attributable share.
    n_quant = full["calls"].get("_per_token_quant_int8", 0)
    n_fuse = full["calls"].get("_fuse_kernel", 0)
    quant_att = full["ms"]["_per_token_quant_int8"] * (n_fuse / n_quant) if n_quant else 0.0
    chain = (full["ms"]["mhc_post_tilelang_split_hidden_kernel"]
             + full["ms"]["_stats_kernel"]
             + full["ms"]["_fuse_kernel"]
             + quant_att)
    print(f"full VERIFY bs=15 window: span {full['span_ms']:.2f} ms")
    for n in NAMES:
        print(f"  {full['ms'][n]:8.3f} ms  {full['calls'].get(n,0):4d} calls  {n}")
    print(f"  attributable chain (post+stats+fuse+{n_fuse}/{n_quant} quant) {chain:.3f} ms "
          f"vs AllReduce FC8 {full['ms']['mcclKernel_AllReduce_FC8_Sum']:.3f} ms "
          f"= {chain/full['ms']['mcclKernel_AllReduce_FC8_Sum']:.2f}x")

    if out:
        payload = {"trace": path, "windows": windows, "full_verify_bs15": full,
                   "quant_attributable_ms": quant_att,
                   "dependent_chain_ms": chain,
                   "ratio_chain_over_fc8": chain / full["ms"]["mcclKernel_AllReduce_FC8_Sum"],
                   "note": "quant cost scaled by n_fuse/n_quant; measured 1659/1659 _fuse_kernel calls are followed by _per_token_quant_int8"}
        with open(out, "w") as f:
            json.dump(payload, f, indent=1)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
