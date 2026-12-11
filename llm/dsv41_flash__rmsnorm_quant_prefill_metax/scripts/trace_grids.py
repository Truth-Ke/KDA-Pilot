"""Histogram launch grid/block and step annotations for norm/quant kernels."""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict

TRACE = sys.argv[1]
doc = json.load(gzip.open(TRACE, "rt"))
ev = doc["traceEvents"]
kern = [e for e in ev if e.get("cat") == "kernel" and e.get("ph") == "X"]

FAM = {
    "rmsnorm": lambda n: "RMSNorm" in n and "norm_rope" not in n,
    "quant": lambda n: n.startswith("_per_token_quant_int8"),
    "quant_multirow": lambda n: n.startswith("_per_token_quant_int8_multirow"),
}
for fam, pred in FAM.items():
    sel = [e for e in kern if pred(e["name"])]
    if not sel:
        continue
    h = Counter()
    for e in sel:
        a = e.get("args", {})
        g = tuple(a.get("grid", (-1,)))
        b = tuple(a.get("block", (-1,)))
        h[(g, b)] += 1
    print(f"--- {fam}: n={len(sel)} distinct launches ---")
    for (g, b), c in h.most_common(15):
        print(f"  grid={g} block={b} count={c}")

ann = [e for e in ev if e.get("cat") == "user_annotation" and e.get("ph") == "X"]
steps = Counter(e["name"].split("[")[0] for e in ann)
print("--- annotations (top prefix) ---", steps.most_common(10))
for e in ann[:10]:
    print("  ", e["name"][:110], e.get("dur"))
