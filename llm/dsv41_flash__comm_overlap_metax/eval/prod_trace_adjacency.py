#!/usr/bin/env python3
"""Kernel adjacency around MCCL AllReduce in the production DECODE trace.

Answers: at the 153,600 B serving shape, which GPU kernels run immediately
before/after each MCCL collective, and how long do they take? This bounds the
maximum saving from fusing a collective epilogue (AR + HC post/combine + norm
(+quant)) into one kernel.

Usage: python3 -I prod_trace_adjacency.py <trace.json.gz> [--json-out out.json]
"""
import gzip
import json
import sys
from collections import Counter, defaultdict


def load_events(path):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    # torch.profiler chrome trace: {"traceEvents": [...]} or a bare list
    ev = d.get("traceEvents", d) if isinstance(d, dict) else d
    return ev


def main():
    path = sys.argv[1]
    out_json = None
    if "--json-out" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json-out") + 1]
    ev = load_events(path)
    print(f"events: {len(ev)}")

    cats = Counter(e.get("cat") for e in ev if e.get("ph") == "X")
    print("categories:", dict(cats.most_common(12)))

    kernels = [
        e
        for e in ev
        if e.get("ph") == "X"
        and e.get("cat") == "kernel"
        and e.get("dur") is not None
    ]
    kernels.sort(key=lambda e: e["ts"])
    total_kernel_us = sum(e["dur"] for e in kernels)
    print(f"kernels: {len(kernels)}  total {total_kernel_us/1000:.1f} ms")

    mccl = [e for e in kernels if "mccl" in e["name"].lower()]
    print(f"MCCL kernels: {len(mccl)}")
    names = Counter(e["name"] for e in mccl)
    for n, c in names.most_common(10):
        print(f"  {c:5d}  {n}")

    # per-call duration stats, skipping the first 3 calls (attach/first-replay)
    durs = sorted(e["dur"] for e in mccl[3:]) if len(mccl) > 3 else []
    if durs:
        n = len(durs)
        print(
            f"MCCL per-call us: median {durs[n//2]:.2f}  p25 {durs[n//4]:.2f} "
            f"p75 {durs[3*n//4]:.2f}  mean {sum(durs)/n:.2f}  min {durs[0]:.2f} max {durs[-1]:.2f}"
        )

    # adjacency: index of each MCCL kernel in the globally sorted kernel list
    idx = {id(e): i for i, e in enumerate(kernels)}
    next_names = Counter()
    next_durs = defaultdict(list)
    prev_names = Counter()
    prev_durs = defaultdict(list)
    same_stream_next = Counter()
    for e in mccl:
        i = idx[id(e)]
        if i + 1 < len(kernels):
            nx = kernels[i + 1]
            # same-stream check when stream info exists
            s1 = (e.get("args") or {}).get("stream")
            s2 = (nx.get("args") or {}).get("stream")
            if s1 is not None and s2 is not None and s1 == s2:
                same_stream_next[nx["name"]] += 1
            next_names[nx["name"]] += 1
            next_durs[nx["name"]].append(nx["dur"])
        if i > 0:
            pv = kernels[i - 1]
            prev_names[pv["name"]] += 1
            prev_durs[pv["name"]].append(pv["dur"])

    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2]

    print("\n=== kernel immediately AFTER each MCCL (time order) ===")
    for name, c in next_names.most_common(12):
        ds = next_durs[name]
        print(f"  {c:5d}  med {med(ds):8.2f} us  sum {sum(ds)/1000:8.3f} ms  {name[:90]}")
    print("\n=== same-stream next (if stream known) ===")
    for name, c in same_stream_next.most_common(8):
        print(f"  {c:5d}  {name[:90]}")
    print("\n=== kernel immediately BEFORE each MCCL ===")
    for name, c in prev_names.most_common(12):
        ds = prev_durs[name]
        print(f"  {c:5d}  med {med(ds):8.2f} us  sum {sum(ds)/1000:8.3f} ms  {name[:90]}")

    # Non-MCCL top kernels by total time (to see the HC/norm budget)
    agg = defaultdict(lambda: [0, 0.0])
    for e in kernels:
        a = agg[e["name"]]
        a[0] += 1
        a[1] += e["dur"]
    print("\n=== top kernels by total time (sum over trace) ===")
    for name, (c, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:25]:
        print(f"  {t/1000:9.3f} ms  {c:6d}  med {t/c:8.2f} us  {name[:90]}")

    if out_json:
        payload = {
            "trace": path,
            "n_kernels": len(kernels),
            "n_mccl": len(mccl),
            "mccl_names": dict(names),
            "mccl_median_us": med(durs) if durs else None,
            "next": {
                n: {"count": c, "median_us": med(next_durs[n]), "sum_ms": sum(next_durs[n]) / 1000}
                for n, c in next_names.most_common(20)
            },
            "prev": {
                n: {"count": c, "median_us": med(prev_durs[n]), "sum_ms": sum(prev_durs[n]) / 1000}
                for n, c in prev_names.most_common(20)
            },
            "top_kernels": [
                {"name": n, "count": c, "total_ms": t / 1000, "median_us": t / c}
                for n, (c, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:30]
            ],
        }
        with open(out_json, "w") as f:
            json.dump(payload, f, indent=1)
        print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
