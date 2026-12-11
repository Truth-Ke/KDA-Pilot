"""Dump full args for RMSNorm/quant kernel launches and runtime event arg keys."""

from __future__ import annotations

import gzip
import json
import sys

TRACE = sys.argv[1] if len(sys.argv) > 1 else (
    "/tmp/dsv41-0522/profile-stage-cand/1796883584.064799-TP-0-EXTEND.trace.json.gz"
)

doc = json.load(gzip.open(TRACE, "rt"))
ev = doc["traceEvents"]

rt = [e for e in ev if e.get("cat") == "cuda_runtime" and e.get("ph") == "X"]
print("runtime events:", len(rt))
for e in rt[:3]:
    print("RT", e.get("name"), "args keys:", sorted((e.get("args") or {}).keys()))
    print("   args preview:", json.dumps(e.get("args", {}))[:500])

kern = [e for e in ev if e.get("cat") == "kernel" and e.get("ph") == "X"]
names = {}
for e in kern:
    n = e["name"]
    if "RMSNorm" in n or "rms_norm" in n or "norm_rope" in n:
        names[n] = names.get(n, 0) + 1
print("--- rmsnorm-family kernel names ---")
for n, c in sorted(names.items(), key=lambda x: -x[1]):
    print(c, n)

shown = 0
for e in kern:
    n = e["name"]
    if ("RMSNorm" in n or "rms_norm" in n) and "norm_rope" not in n:
        print("KERNEL", e["ts"], e.get("dur"), n)
        print("   args:", json.dumps(e.get("args", {})))
        shown += 1
        if shown >= 3:
            break
