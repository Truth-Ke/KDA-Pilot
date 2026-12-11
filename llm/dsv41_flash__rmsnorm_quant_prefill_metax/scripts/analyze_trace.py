"""Analyze production TP0 EXTEND/DECODE traces for the RMSNorm(+quant) prefill path.

Reports kernel-name inventory for rms/norm/quant kernels, plus per-launch
durations and (where available) grid/block metadata. Shape inference maps a
kernel launch to the nearest preceding aten/cuda_runtime event on the same
thread with Concrete Inputs, following the method used in the sibling task
(evidence-oriented only; no performance claims).
"""

from __future__ import annotations

import bisect
import gzip
import json
import sys
from collections import Counter, defaultdict

TRACE = sys.argv[1] if len(sys.argv) > 1 else (
    "/tmp/dsv41-0522/profile-stage-cand/1796883584.064799-TP-0-EXTEND.trace.json.gz"
)
PATTERN = sys.argv[2] if len(sys.argv) > 2 else ""


def parse_shape(v):
    if not isinstance(v, str) or not (v.startswith("[") and v.endswith("]")):
        return None
    try:
        return json.loads(v.replace(" ", ""))
    except Exception:
        return None


def iter_args(e):
    a = e.get("args", {})
    for key in ("Concrete Inputs",):
        for v in a.get(key) or []:
            s = parse_shape(v)
            if isinstance(s, list):
                yield s
    for key in ("grid", "block", "shared memory", "registers per thread"):
        if key in a:
            yield (key, a[key])


def main():
    doc = json.load(gzip.open(TRACE, "rt"))
    ev = doc["traceEvents"]
    ks = [e for e in ev if e.get("cat") == "kernel" and e.get("ph") == "X"]
    c = Counter(e["name"] for e in ks)
    dur = defaultdict(float)
    durs = defaultdict(list)
    for e in ks:
        dur[e["name"]] += e.get("dur", 0)
        durs[e["name"]].append(e.get("dur", 0))

    def interesting(n):
        ln = n.lower()
        return ("rms" in ln or "norm" in ln or "quant" in ln) and PATTERN.lower() in ln

    print(f"trace={TRACE}")
    print(f"kernel events={len(ks)}  distinct={len(c)}")
    print("--- rms/norm/quant kernels (count, total, p50) ---")
    for n, k in sorted(c.items(), key=lambda x: -dur[x[0]]):
        if interesting(n):
            ds = sorted(durs[n])
            print(f"{n[:78]:80s} n={k:6d} total_ms={dur[n]/1000:10.3f} "
                  f"p50_us={ds[len(ds)//2]:9.2f} min_us={ds[0]:9.2f} max_us={ds[-1]:9.2f}")

    # Infer launch thread + args for the rmsnorm-family kernels.
    by_thread = defaultdict(list)
    for e in ev:
        if e.get("ph") == "X" and ("tid" in e and "pid" in e):
            by_thread[(e["pid"], e["tid"])].append(e)
    ts_by_thread = {}
    for key, lst in by_thread.items():
        lst.sort(key=lambda e: e["ts"])
        ts_by_thread[key] = [e["ts"] for e in lst]

    print("--- per-launch detail (first 40 launches of rms/norm/quant) ---")
    shown = 0
    for e in ks:
        if not interesting(e["name"]):
            continue
        key = (e["pid"], e["tid"])
        lst = by_thread.get(key, [])
        tss = ts_by_thread.get(key, [])
        idx = bisect.bisect_right(tss, e["ts"])
        inferred = []
        for prev in reversed(lst[max(0, idx - 80): idx]):
            if e["ts"] - prev["ts"] > 150:
                break
            for s in iter_args(prev):
                if isinstance(s, list) and len(s) == 2 and s[1] >= 64:
                    inferred.append((s, prev["name"]))
        a = e.get("args", {})
        gb = " ".join(f"{k}={v}" for k, v in a.items()
                      if k in ("grid", "block", "registers per thread", "shared memory"))
        print(f"ts={e['ts']:.1f} dur_us={e.get('dur',0):9.2f} name={e['name'][:60]:62s} "
              f"{gb[:60]:60s} shapes={inferred[:2]}")
        shown += 1
        if shown >= 40:
            break


if __name__ == "__main__":
    main()
