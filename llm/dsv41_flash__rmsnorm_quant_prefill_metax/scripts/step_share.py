"""Per-step operator share f for the attention-input RMSNorm+quant pair.

Uses the production TP0 EXTEND trace (current deployment, both fused-norm envs
off). For each step annotation, sums kernel device time and identifies the
attention-input RMSNorm launches (the 40 layer norms at the step's token grid)
paired with the immediately following _per_token_quant_int8 launch on the same
stream. Evidence only; no performance claims.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict

TRACE = sys.argv[1] if len(sys.argv) > 1 else (
    "/tmp/dsv41-0522/profile-stage-cand/1796883584.064799-TP-0-EXTEND.trace.json.gz"
)

doc = json.load(gzip.open(TRACE, "rt"))
ev = doc["traceEvents"]

kern = [e for e in ev if e.get("cat") == "kernel" and e.get("ph") == "X"]
kern.sort(key=lambda e: e["ts"])
steps = [e for e in ev if e.get("cat") == "user_annotation" and e.get("ph") == "X"
         and e.get("name", "").startswith("step")]
print("step annotations:", [(e["name"], e["ts"], e.get("dur")) for e in steps])

# Split kernels by step interval (largest first).
ints = sorted(((e["ts"], e["ts"] + e.get("dur", 0)) for e in steps))
for si, (a, b) in enumerate(ints):
    ks = [e for e in kern if a <= e["ts"] < b]
    total = sum(e.get("dur", 0) for e in ks)
    rms = [e for e in ks if "RMSNorm" in e["name"]]
    quant = [e for e in ks if e["name"].startswith("_per_token_quant_int8")]
    # attention-input norm: RMSNorm launches at grid >= 16 (the token grid of
    # this step), then the next quant within 40 us on the same stream.
    att = []
    for r in rms:
        g = (r.get("args", {}).get("grid") or [0])[0]
        if g < 16:
            continue
        nxt = None
        for q in quant:
            if q["ts"] > r["ts"] and q["ts"] - r["ts"] < 40000 and \
               q.get("args", {}).get("stream") == r.get("args", {}).get("stream"):
                nxt = q
                break
        att.append((r, nxt))
    t_norm = sum(r.get("dur", 0) for r, _ in att)
    t_quant = sum(q.get("dur", 0) for _, q in att if q is not None)
    paired = sum(1 for _, q in att if q is not None)
    print(f"step {si}: tokens_grid={max(((e.get('args',{}).get('grid') or [0])[0] for e in rms), default=0)} "
          f"kernels={len(ks)} total_ms={total/1000:.3f} rmsnorm_launches={len(rms)} "
          f"quant_launches={len(quant)} attn_pairs={paired}")
    print(f"   t_norm_ms={t_norm/1000:.3f} t_quant_ms={t_quant/1000:.3f} "
          f"pair_ms={(t_norm+t_quant)/1000:.3f} f={(t_norm+t_quant)/total:.5f}")
    if att:
        print(f"   example pair: norm {att[0][0]['name'][:60]} dur={att[0][0]['dur']:.2f}us -> "
              f"quant dur={att[0][1]['dur']:.2f}us" if att[0][1] else "   no pair")
