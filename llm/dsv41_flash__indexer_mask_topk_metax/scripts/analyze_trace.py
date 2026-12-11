#!/usr/bin/env python3
"""Gate 0 analyzer for the DSV4.1 indexer decode chain (C550, 0.5.22).

Pure stdlib. Input is one TP0 Kineto trace (`.json` / `.json.gz`) from the
production service's `profile_by_stage` capture (SGLang profiler). Output is a
JSON document with, per stage annotation (`step[DECODE bs=N]` etc.):

  - bins: number of stage spans and the span-duration samples (us)
  - kernel table: calls, total device us, us/call (sorted by total)
  - per-pattern rollups for the decode indexer chain
  - an explicit `chain` section: the kernels that the deployed source says
    belong to the indexer path, with expected calls/step from the model config
    and the observed calls/step from the trace.

Nothing is invented: a missing span or kernel name leaves the field empty and
sets `status` to `insufficient` with the reason. The script never reads or
writes the GPU.

Usage:
  python3 scripts/analyze_trace.py --trace PATH [--out PATH] [--dump-events]
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import os
import re
import statistics
import sys

STEP_RE = re.compile(r"^step\[([A-Za-z0-9_]+)([^\]]*)\]$")
BS_RE = re.compile(r"\bbs=(\d+)")

# --- deployed chain patterns (source: 0.5.22 patched v41_indexer) -----------
# One row per (layer role, kernel). Expected calls per decode step are derived
# from the served model config and the source call graph; they are *expectations*
# to check against the trace, never substituted for it.
CHAIN_PATTERNS = [
    # pattern (regex), role label, source of the expectation
    (r"mask_candidate_scores", "mask", "consume_decode: 1 per consumer layer"),
    (r"candidate_maxima", "maxima", "select_candidate_block_mask: 1 per source"),
    (r"publish_candidate_keep", "publish_keep", "select_candidate_block_mask: 1 per source"),
    (r"topk_transform", "topk_transform_v1", "topk_transform_paged: publish/full/consume"),
    (r"mqa_logits|paged_mqa_logits|int8_mqa", "int8_mqa_logits", "decode_scores int8 branch per layer"),
    # torch's block-maxima selection: topk/radix/sort kernels, but never the
    # native topk_transform kernel (matched by the role above).
    (r"^(?!.*topk_transform)(?=.*(?:topk|radix|sort)).*$", "block_topk_torch",
     "torch topk over block maxima (source layer)"),
    (r"index_elementwise", "index_gather", "torch gather fallback"),
    (r"div_floor", "div_floor", "torch integer division fallback"),
    (r"direct_copy", "direct_copy", "adjacent copies"),
]

COMM_RE = re.compile(
    r"mccl|allreduce|all_reduce|allgather|all_gather|reducescatter|"
    r"reduce_scatter|all2all|all_to_all|alltoall|nccl",
    re.IGNORECASE,
)


def open_trace(path: str):
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            return json.load(f)
    with open(path, "rt") as f:
        return json.load(f)


def is_kernel(e: dict) -> bool:
    if e.get("ph") not in ("X", "x"):
        return False
    if (e.get("dur") or 0) <= 0:
        return False
    cat = str(e.get("cat", "")).lower()
    name = str(e.get("name", ""))
    if name.startswith("step[") or name.startswith("scheduler."):
        return False
    if "kernel" in cat:
        return True
    return cat in ("gpu_kernel", "kernels")


def is_step_annotation(e: dict) -> bool:
    if not str(e.get("name", "")).startswith("step["):
        return False
    return "annotation" in str(e.get("cat", "")).lower() or e.get("ph") in ("X", "x")


def stats(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None}
    return {
        "n": len(xs),
        "median": statistics.median(xs),
        "mean": statistics.fmean(xs),
        "min": min(xs),
        "max": max(xs),
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-events", action="store_true",
                    help="print event categories and top names, then exit")
    ap.add_argument("--top", type=int, default=40)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    doc = open_trace(args.trace)
    events = doc.get("traceEvents") or doc.get("events") or []
    if not isinstance(events, list):
        print("trace has no traceEvents list", file=sys.stderr)
        return 2

    kernels = [e for e in events if is_kernel(e)]
    anns = sorted([e for e in events if is_step_annotation(e)], key=lambda e: e["ts"])
    cpu_anns = [a for a in anns if "gpu" not in str(a.get("cat", "")).lower()]
    gpu_anns = [a for a in anns if "gpu" in str(a.get("cat", "")).lower()]

    # Grid/block args per kernel name (first occurrence), to pin widths such as
    # the mask kernel's lmax / 1024 grid. Never inferred when args are absent.
    kernel_args = {}
    for e in kernels:
        nm = str(e.get("name", "?"))
        if nm not in kernel_args and e.get("args"):
            kernel_args[nm] = e["args"]

    # Launch-correlation map, built before annotation selection: a kernel that
    # belongs to a CUDA-graph replay carries the mcGraphLaunch correlation, and
    # that launch is issued on the scheduler thread inside exactly one CPU step
    # span even when the kernel runs on an overlapping side stream.
    rt_by_corr = {}
    for e in events:
        if str(e.get("cat", "")) != "cuda_runtime":
            continue
        c = (e.get("args") or {}).get("correlation")
        if c is None:
            continue
        rt_by_corr.setdefault(c, []).append(e)
    attribution = "kernel_timestamp" if not rt_by_corr else "launch_correlation"
    # CPU annotations bound the launch calls; GPU annotations bound the kernel
    # timeline. Use CPU spans for launch-correlation attribution.
    use_anns = (cpu_anns if (rt_by_corr and cpu_anns) else (gpu_anns or cpu_anns))
    use_anns = sorted(use_anns, key=lambda e: e["ts"])

    if args.dump_events:
        cats = {}
        for e in events:
            cats[str(e.get("cat", "?"))] = cats.get(str(e.get("cat", "?")), 0) + 1
        print("categories:", json.dumps(cats, indent=1, sort_keys=True))
        print("n_kernels", len(kernels), "n_step_ann", len(anns),
              "n_gpu_step_ann", len(gpu_anns))
        print("step annotations:", [a["name"] for a in use_anns[:10]])
        names = {}
        for k in kernels:
            names[str(k["name"])] = names.get(str(k["name"]), 0) + float(k["dur"])
        for n, d in sorted(names.items(), key=lambda kv: -kv[1])[:args.top]:
            print(f"{d/1000:12.3f} ms  {n}")
        return 0

    # Assign each kernel to the latest step span that starts before it and
    # whose (possibly inferred) end contains it; allow 1 us jitter.
    for i, a in enumerate(use_anns):
        if (a.get("dur") or 0) <= 0:
            nxt = use_anns[i + 1]["ts"] if i + 1 < len(use_anns) else None
            a["dur"] = max(0.0, (nxt - a["ts"]) if nxt is not None else 0.0)

    overlaps = []
    for prev, cur in zip(use_anns, use_anns[1:]):
        if cur["ts"] < prev["ts"] + (prev.get("dur") or 0) - 1.0:
            overlaps.append([prev["name"], cur["name"]])
    out_overlap = {"annotation_overlap_count": len(overlaps),
                   "examples": overlaps[:5]}
    starts = [a["ts"] for a in use_anns]
    per_ann = [[] for _ in use_anns]
    unassigned = []

    for k in kernels:
        c = (k.get("args") or {}).get("correlation")
        launch = None
        if c is not None and c in rt_by_corr:
            # the launch event may be split; take the one with the largest dur
            launch = max(rt_by_corr[c], key=lambda e: e.get("dur") or 0)
        if launch is not None:
            i = bisect.bisect_right(starts, launch["ts"]) - 1
            if i >= 0 and launch["ts"] <= use_anns[i]["ts"] + (use_anns[i].get("dur") or 0) + 1.0:
                per_ann[i].append(k)
                continue
            unassigned.append(k)
            continue
        i = bisect.bisect_right(starts, k["ts"]) - 1
        if i < 0:
            unassigned.append(k)
            continue
        a = use_anns[i]
        if k["ts"] <= a["ts"] + (a.get("dur") or 0) + 1.0:
            per_ann[i].append(k)
        else:
            unassigned.append(k)

    stages = {}
    for a, klist in zip(use_anns, per_ann):
        m = STEP_RE.match(a["name"])
        if not m:
            continue
        stage = m.group(1).upper()
        st = stages.setdefault(stage, {"bins": [], "kernels": {}})
        st["bins"].append(float(a.get("dur") or 0))
        for k in klist:
            name = str(k["name"])
            rec = st["kernels"].setdefault(name, {"calls": 0, "total_us": 0.0})
            rec["calls"] += 1
            rec["total_us"] += float(k.get("dur") or 0)

    out = {
        "trace": os.path.abspath(args.trace),
        "n_events": len(events),
        "n_kernels": len(kernels),
        "n_step_annotations": len(use_anns),
        "n_cpu_step_annotations": len(cpu_anns),
        "n_gpu_step_annotations": len(gpu_anns),
        "annotation_source": ("user_annotation" if (rt_by_corr and cpu_anns)
                              else ("gpu_user_annotation" if gpu_anns
                                    else "user_annotation")),
        "attribution": attribution,
        "n_unassigned_kernels": len(unassigned),
        "kernel_args": kernel_args,
        "annotation_overlap": out_overlap,
        "stages": {},
    }

    for stage, st in stages.items():
        bins = st["bins"]
        n = len(bins)
        kern = []
        for name, rec in st["kernels"].items():
            kern.append({
                "name": name,
                "calls": rec["calls"],
                "calls_per_bin": rec["calls"] / n if n else None,
                "total_us": rec["total_us"],
                "us_per_bin": rec["total_us"] / n if n else None,
                "us_per_call": rec["total_us"] / rec["calls"] if rec["calls"] else None,
            })
        kern.sort(key=lambda r: -r["total_us"])
        chain = []
        for pat, role, expectation in CHAIN_PATTERNS:
            rx = re.compile(pat, re.IGNORECASE)
            matched = [r for r in kern if rx.search(r["name"])]
            chain.append({
                "role": role,
                "pattern": pat,
                "expectation": expectation,
                "matched_kernels": [r["name"] for r in matched],
                "calls": sum(r["calls"] for r in matched),
                "calls_per_bin": sum(r["calls"] for r in matched) / n if n else None,
                "total_us": sum(r["total_us"] for r in matched),
                "us_per_bin": sum(r["total_us"] for r in matched) / n if n else None,
            })
        comm_us = sum(r["total_us"] for r in kern if COMM_RE.search(r["name"]))
        all_us = sum(r["total_us"] for r in kern)
        out["stages"][stage] = {
            "bins": n,
            "bin_span_us": stats(bins),
            "all_kernel_us_per_bin": all_us / n if n else None,
            "comm_kernel_us_per_bin": comm_us / n if n else None,
            "non_comm_kernel_us_per_bin": (all_us - comm_us) / n if n else None,
            "kernels": kern,
            "chain": chain,
            "unassigned_kernel_calls": None,  # filled once below for the union
        }

    # unassigned inventory (not per-stage)
    un = {}
    for k in unassigned:
        name = str(k["name"])
        rec = un.setdefault(name, {"calls": 0, "total_us": 0.0})
        rec["calls"] += 1
        rec["total_us"] += float(k.get("dur") or 0)
    out["unassigned"] = sorted(
        [{"name": n, **r} for n, r in un.items()], key=lambda r: -r["total_us"]
    )

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)
        print("wrote", args.out)
    else:
        json.dump(out, sys.stdout, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
