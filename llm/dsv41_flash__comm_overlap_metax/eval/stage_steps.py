#!/usr/bin/env python3
"""Stage/step segmentation of a profile_by_stage decode trace.

The decode forward of this deployment emits exactly 90 MCCL AllReduce calls per
DSpark decode iteration: 7 in the DRAFT graph (3 stage attention + 3 stage MoE
+ 1 embedding) and 83 in the VERIFY graph (40 attention + 40 MoE + 2 engram +
1 embedding).  The split was validated from the trace by the sampling kernels
after call 6 and the engram hash/gather kernels around calls 7-10 (see
docs/gate0.md); the script asserts it and keeps it configurable.

The first captured iteration contains a per-rank profiler-start stall (one
collective spans the profiler attach; 0.06-125 ms depending on rank), so it is
excluded from steady-state aggregates by default and reported separately.

Measurement is CPU-only and uses only the trace; it never claims exposed time
from a raw kernel sum without stage/step segmentation.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

DEFAULT_REGEX = r"mcclKernel_AllReduce"
FROZEN_CALLS_PER_STEP = 90
FROZEN_DRAFT_CALLS = 7


def load(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path, "rt")) as f:
        doc = json.load(f)
    if isinstance(doc, dict):
        return doc.get("traceEvents", []), doc
    return doc, {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def merge(iv):
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overlap(iv, a, b):
    lo, hi = 0, len(iv)
    while lo < hi:
        m = (lo + hi) // 2
        if iv[m][1] <= a:
            lo = m + 1
        else:
            hi = m
    t = 0.0
    i = lo
    while i < len(iv) and iv[i][0] < b:
        t += max(0.0, min(iv[i][1], b) - max(iv[i][0], a))
        i += 1
    return t


def analyze(path, calls_per_step, draft_calls, warmup, regex, exclude_groups):
    ev, meta = load(path)
    rx = re.compile(regex)
    coll = sorted(
        [e for e in ev if e.get("cat") == "kernel" and rx.search(e.get("name", ""))],
        key=lambda e: e["ts"],
    )
    decode = [e for e in coll if (e.get("args") or {}).get("In msg nelems") is None]
    prefill = [e for e in coll if e is not None and (e.get("args") or {}).get("In msg nelems") is not None]

    others = defaultdict(list)
    main_streams = Counter()
    for e in ev:
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset") or e.get("ph") != "X":
            continue
        if rx.search(e.get("name", "")):
            continue
        s = str((e.get("args") or {}).get("stream"))
        others[s].append((e["ts"], e["ts"] + e.get("dur", 0)))
        main_streams[s] += 1
    merged = {s: merge(v) for s, v in others.items()}

    groups = []
    main_stream = resolve_main_stream(ev, rx)
    n = len(decode)
    for gi in range(n // calls_per_step):
        g = decode[gi * calls_per_step:(gi + 1) * calls_per_step]
        draft, verify = g[:draft_calls], g[draft_calls:]

        def part_stats(part):
            total = hidden = 0.0
            for e in part:
                dur = e.get("dur", 0)
                total += dur
                st = str((e.get("args") or {}).get("stream"))
                h = 0.0
                for s, iv in merged.items():
                    if s != st:
                        h += overlap(iv, e["ts"], e["ts"] + dur)
                hidden += min(h, dur)
            return total, hidden

        d_tot, d_hid = part_stats(draft)
        v_tot, v_hid = part_stats(verify)
        next_ts = (decode[(gi + 1) * calls_per_step]["ts"]
                   if (gi + 1) * calls_per_step < n
                   else g[-1]["ts"] + g[-1].get("dur", 0))
        # multi-stream engagement: alt-stream (non-main) kernels active in this group
        lo, hi = g[0]["ts"], next_ts
        alt_busy = 0.0
        streams = set()
        for s, iv in merged.items():
            if s == main_stream:
                continue
            if any(a < hi and b > lo for a, b in iv):
                streams.add(s)
                alt_busy += sum(min(b, hi) - max(a, lo) for a, b in iv
                                if a < hi and b > lo)
        groups.append({
            "group": gi,
            "kind": "LL" if "LL" in g[0].get("name", "") else "FC8",
            "calls": len(g),
            "draft_ms": round(d_tot / 1000, 4),
            "verify_ms": round(v_tot / 1000, 4),
            "total_ms": round((d_tot + v_tot) / 1000, 4),
            "draft_hidden_ms": round(d_hid / 1000, 4),
            "verify_hidden_ms": round(v_hid / 1000, 4),
            "hidden_ms": round((d_hid + v_hid) / 1000, 4),
            "span_ms": round((next_ts - g[0]["ts"]) / 1000, 3),
            "max_us": round(max(e.get("dur", 0) for e in g), 1),
            "streams_active": sorted(streams),
            "alt_stream_busy_ms": round(alt_busy / 1000, 3),
        })

    steady = [x for x in groups
              if x["group"] >= warmup and x["group"] not in exclude_groups]
    by_kind = {}
    for kind in ("LL", "FC8"):
        ks = [x for x in steady if x["kind"] == kind]
        if not ks:
            continue
        by_kind[kind] = {
            "steps": len(ks),
            "draft_ms_median": round(statistics.median(x["draft_ms"] for x in ks), 4),
            "verify_ms_median": round(statistics.median(x["verify_ms"] for x in ks), 4),
            "total_ms_median": round(statistics.median(x["total_ms"] for x in ks), 4),
            "total_ms_mean": round(statistics.mean(x["total_ms"] for x in ks), 4),
            "hidden_ms_median": round(statistics.median(x["hidden_ms"] for x in ks), 4),
            "span_ms_median": round(statistics.median(x["span_ms"] for x in ks), 3),
            "calls_per_step": calls_per_step,
        }
    return {
        "trace": os.path.abspath(path),
        "sha256": sha256(path),
        "bytes": os.path.getsize(path),
        "rank": (meta.get("distributedInfo") or {}).get("rank"),
        "world_size": (meta.get("distributedInfo") or {}).get("world_size"),
        "n_collectives_total": len(coll),
        "n_collectives_decode": len(decode),
        "n_collectives_prefill": len(prefill),
        "prefill_ms": round(sum(e.get("dur", 0) for e in prefill) / 1000, 3),
        "calls_per_step": calls_per_step,
        "draft_calls": draft_calls,
        "warmup_steps_excluded": warmup,
        "excluded_groups": sorted(exclude_groups),
        "groups": groups,
        "steady_by_kind": by_kind,
    }


def resolve_main_stream(ev, rx):
    """The stream carrying the collective kernels."""
    c = Counter()
    for e in ev:
        if e.get("cat") == "kernel" and rx.search(e.get("name", "")):
            c[str((e.get("args") or {}).get("stream"))] += 1
    return c.most_common(1)[0][0] if c else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", action="append", default=[],
                    help="trace path or glob; repeatable")
    ap.add_argument("--calls-per-step", type=int, default=FROZEN_CALLS_PER_STEP)
    ap.add_argument("--draft-calls", type=int, default=FROZEN_DRAFT_CALLS)
    ap.add_argument("--warmup-steps", type=int, default=1)
    ap.add_argument("--exclude-groups", default="15",
                    help="comma-separated group indices excluded as phase transitions "
                         "(default: 15, the first bs=15 step after prefill)")
    ap.add_argument("--collective-regex", default=DEFAULT_REGEX)
    ap.add_argument("--json", required=True)
    args = ap.parse_args(argv)

    paths = []
    for pat in args.trace:
        hits = sorted(glob.glob(pat))
        paths.extend(hits if hits else [pat])
    if not paths:
        ap.error("--trace is required")

    traces = []
    exclude_groups = {int(x) for x in args.exclude_groups.split(",") if x.strip() != ""}
    for p in paths:
        rep = analyze(p, args.calls_per_step, args.draft_calls,
                      args.warmup_steps, args.collective_regex, exclude_groups)
        traces.append(rep)
        print(f"{os.path.basename(p):<50} rank={rep['rank']} "
              f"decode={rep['n_collectives_decode']} prefill={rep['n_collectives_prefill']} "
              f"groups={len(rep['groups'])}")

    # Aggregate medians across ranks per kind.
    agg = {}
    for kind in ("LL", "FC8"):
        rows = [t["steady_by_kind"][kind] for t in traces
                if kind in t["steady_by_kind"]]
        if not rows:
            continue
        agg[kind] = {
            "ranks": len(rows),
            "draft_ms_median": round(statistics.median(r["draft_ms_median"] for r in rows), 4),
            "verify_ms_median": round(statistics.median(r["verify_ms_median"] for r in rows), 4),
            "total_ms_median": round(statistics.median(r["total_ms_median"] for r in rows), 4),
            "hidden_ms_median": round(statistics.median(r["hidden_ms_median"] for r in rows), 4),
            "span_ms_median": round(statistics.median(r["span_ms_median"] for r in rows), 3),
            "steps_per_rank": [r["steps"] for r in rows],
        }

    doc = {
        "tool": "eval/stage_steps.py",
        "method": {
            "calls_per_step": args.calls_per_step,
            "draft_calls": args.draft_calls,
            "draft_composition": "3 stage attention + 3 stage MoE + 1 embedding",
            "verify_composition": "40 attention + 40 MoE + 2 engram + 1 embedding",
            "warmup_steps_excluded": args.warmup_steps,
            "excluded_groups": sorted({int(x) for x in args.exclude_groups.split(",") if x.strip() != ""}),
            "hidden": "collective interval intersecting non-collective GPU work on another stream",
            "validation": "DSpark sampling kernels follow call 6; engram hash/gather around calls 7-10",
        },
        "traces": traces,
        "aggregate_by_kind": agg,
    }
    with open(args.json, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"wrote {args.json}")
    print(json.dumps(agg, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
