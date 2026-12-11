#!/usr/bin/env python3
"""Measure exposed vs hidden MCCL AllReduce time in a torch-profiler trace.

Definitions (frozen for this task, see docs/plan.md):

* GPU work event: chrome-trace event with ph == "X" and cat in
  {"kernel", "gpu_memcpy", "gpu_memset"}.  Its interval is [ts, ts + dur).
* MCCL collective: a GPU work event whose name matches --collective-regex
  (default: mcclKernel_AllReduce) or whose "Collective name" arg is
  allreduce / all_reduce / allreduce_coalesced.
* hidden time of one collective = length of its interval that intersects
  non-collective GPU work on a *different* stream.  Same-stream overlap is
  reported separately (it should be zero; a non-zero value is a profiler
  artifact and is treated as exposed).
* exposed time = duration - hidden time.  Sum over collectives, divide by the
  number of decode steps, gives exposed_us_step used by Gate 0 / Gate 1.

The tool never invents a step count: --steps must come from the
profile_by_stage request (num_steps), or from step annotations that exist in
the trace.  Without either, per-step fields are null and the run is marked
"steps": null.

Usage:
  python3 eval/trace_exposure.py --trace TP-0-DECODE.trace.json.gz --steps 10 \
      --json out.json
  python3 eval/trace_exposure.py --trace-dir /path/to/profile --steps 10 \
      --json out.json          # all *-TP-*-DECODE.trace.json.gz files
"""

from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

VERSION = 1
DEFAULT_COLLECTIVE_REGEX = r"mcclKernel_AllReduce"
GPU_CATS = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
COLLECTIVE_NAMES = frozenset({"allreduce", "all_reduce", "allreduce_coalesced"})


def open_trace(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


def load_events(path):
    with open_trace(path) as f:
        doc = json.load(f)
    if isinstance(doc, dict):
        return doc.get("traceEvents", []), doc
    return doc, {}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def merge_intervals(intervals):
    """Merge [start, end) intervals; returns sorted disjoint list."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def overlap_len(intervals, start, end):
    """Total overlap of [start, end) with a merged interval list."""
    lo, hi = 0, len(intervals)
    # binary search for the first interval whose end > start
    while lo < hi:
        mid = (lo + hi) // 2
        if intervals[mid][1] <= start:
            lo = mid + 1
        else:
            hi = mid
    total = 0.0
    i = lo
    while i < len(intervals) and intervals[i][0] < end:
        a = max(intervals[i][0], start)
        b = min(intervals[i][1], end)
        if b > a:
            total += b - a
        i += 1
    return total


def stream_of(event):
    args = event.get("args") or {}
    stream = args.get("stream")
    if stream is not None:
        return stream
    return event.get("tid")


def event_name(event):
    return event.get("name") or ""


def is_collective(event, regex):
    name = event_name(event)
    args = event.get("args") or {}
    if event.get("cat") != "kernel":
        # memcpy/memset are GPU work but never a collective kernel
        return bool(regex.search(name)) and "AllReduce" in name
    if regex.search(name):
        return True
    coll = str(args.get("Collective name") or "").lower()
    return coll in COLLECTIVE_NAMES


def classify_stack(frames):
    """Map a python stack (innermost first) to a task-level bucket."""
    text = " ".join(frames)
    # Order matters: more specific buckets first.
    if "deepseek_v4_dspark.py" in text or "dspark" in text.lower():
        return "draft"
    if "engram" in text:
        return "engram"
    if "vocab_parallel_embedding" in text or "embed_tokens" in text:
        return "embedding"
    if "deepseek_v4_mhc" in text or "mhc." in text or "hc_post" in text:
        return "mhc"
    if "_project_wo_b" in text or "wo_b" in text:
        return "attention"
    if "deepseek_v2.py" in text or "moe" in text.lower() or "reduce_moe_output" in text:
        return "moe"
    return "other"


def stack_frames(event):
    """Extract python frame strings from a torch-profiler cpu_op event."""
    args = event.get("args") or {}
    stack = args.get("stack")
    if not stack:
        return []
    frames = []
    if isinstance(stack, list):
        for item in stack:
            if isinstance(item, dict):
                name = item.get("name") or ""
                filename = item.get("filename") or ""
                line = item.get("line")
                frames.append(f"{filename}:{line} {name}".strip())
            elif isinstance(item, str):
                frames.append(item)
    elif isinstance(stack, str):
        frames = [ln.strip() for ln in stack.splitlines() if ln.strip()]
    return frames


def analyze_events(events, regex, steps, nelems_max=None):
    kernels = [
        e for e in events
        if e.get("ph") == "X" and e.get("cat") in GPU_CATS and e.get("ts") is not None
    ]

    colls = []
    other_by_stream = defaultdict(list)
    n_kernels = 0
    n_gpu_events = len(kernels)
    n_excluded_by_nelems = 0
    for e in kernels:
        ts = float(e["ts"])
        dur = float(e.get("dur") or 0.0)
        if dur <= 0:
            continue
        stream = str(stream_of(e))
        if is_collective(e, regex):
            if nelems_max is not None:
                nelems = (e.get("args") or {}).get("In msg nelems")
                if nelems is not None and nelems > nelems_max:
                    n_excluded_by_nelems += 1
                    continue
            colls.append((ts, ts + dur, dur, stream, e))
        else:
            n_kernels += 1
            other_by_stream[stream].append((ts, ts + dur))

    merged_other = {s: merge_intervals(v) for s, v in other_by_stream.items()}
    merged_all_other = merge_intervals(
        [iv for v in other_by_stream.values() for iv in v]
    )
    merged_coll = merge_intervals([(a, b) for a, b, _, _, _ in colls])

    # External-id -> cpu record_param_comms / c10d op for attribution.
    ext_to_cpu = {}
    for e in events:
        if e.get("cat") not in ("cpu_op", "cuda_runtime", "user_annotation"):
            continue
        args = e.get("args") or {}
        ext = args.get("External id")
        if ext is None:
            continue
        name = event_name(e)
        if "record_param_comms" in name or "allreduce" in name.lower() or "all_reduce" in name.lower():
            ext_to_cpu.setdefault(ext, e)

    per_name = Counter()
    per_name_ms = Counter()
    per_size = Counter()
    per_size_ms = Counter()
    per_group = Counter()
    per_bucket = Counter()
    per_bucket_ms = Counter()
    per_bucket_steps = Counter()
    exposed_by_stream_peer = Counter()
    launch_waits = []
    same_stream_overlaps = 0
    total_us = 0.0
    total_exposed_us = 0.0
    total_hidden_us = 0.0
    total_overlap_other_coll_us = 0.0
    durs = []
    records = []

    for ts, te, dur, stream, e in colls:
        args = e.get("args") or {}
        name = event_name(e).split("(")[0]
        # hidden: overlap with non-collective work on a different stream
        hidden = 0.0
        for s, intervals in merged_other.items():
            if s == stream:
                continue
            ov = overlap_len(intervals, ts, te)
            if ov:
                hidden += ov
                exposed_by_stream_peer[s] += ov
        hidden = min(hidden, dur)
        # same-stream overlap (should be impossible; counted as exposed)
        same = overlap_len(merged_other.get(stream, []), ts, te)
        if same > 1e-6:
            same_stream_overlaps += 1
        # overlap with other collective intervals
        coll_other = overlap_len(merged_coll, ts, te) - dur  # removes self
        coll_other = max(0.0, coll_other)
        exposed = max(0.0, dur - hidden)

        total_us += dur
        total_hidden_us += hidden
        total_exposed_us += exposed
        total_overlap_other_coll_us += coll_other
        durs.append(dur)

        nelems = args.get("In msg nelems")
        group = args.get("Process Group Description") or args.get("Process Group Name")
        per_name[name] += 1
        per_name_ms[name] += dur / 1000.0
        per_size[nelems] += 1
        per_size_ms[nelems] += dur / 1000.0
        per_group[str(group)] += 1

        bucket = "other"
        wait = None
        ext = args.get("External id")
        cpu = ext_to_cpu.get(ext)
        if cpu is not None:
            bucket = classify_stack(stack_frames(cpu))
            cts = cpu.get("ts")
            if cts is not None:
                wait = ts - float(cts)
                launch_waits.append(wait)
        per_bucket[bucket] += 1
        per_bucket_ms[bucket] += dur / 1000.0
        per_bucket_steps[bucket] += dur

        records.append({
            "name": name,
            "stream": stream,
            "ts_us": round(ts, 3),
            "dur_us": round(dur, 3),
            "exposed_us": round(exposed, 3),
            "hidden_us": round(hidden, 3),
            "in_msg_nelems": nelems,
            "group": str(group),
            "bucket": bucket,
            "launch_wait_us": None if wait is None else round(wait, 3),
        })

    # Step count: only from caller or explicit step annotations.
    annotation_steps = set()
    for e in events:
        if e.get("cat") == "user_annotation" and re.match(r"step\[", event_name(e)):
            annotation_steps.add((event_name(e), e.get("ts")))
    step_annotations = len(annotation_steps)

    inferred = steps
    if inferred is None and step_annotations:
        inferred = step_annotations

    span = 0.0
    if kernels:
        lo = min(float(e["ts"]) for e in kernels)
        hi = max(float(e["ts"]) + float(e.get("dur") or 0.0) for e in kernels)
        span = (hi - lo) / 1000.0

    out = {
        "tool": "eval/trace_exposure.py",
        "tool_version": VERSION,
        "definitions": {
            "gpu_cats": sorted(GPU_CATS),
            "collective_regex": regex.pattern,
            "collective_nelems_max": nelems_max,
            "hidden": "collective interval length intersecting non-collective GPU work on another stream",
            "exposed": "duration - hidden; same-stream overlap classified as exposed",
            "steps_source": (
                "argument --steps" if steps is not None
                else ("step annotations" if step_annotations else None)
            ),
        },
        "n_gpu_events": n_gpu_events,
        "n_compute_kernels": n_kernels,
        "n_collectives": len(colls),
        "n_excluded_by_nelems": n_excluded_by_nelems,
        "collective_nelems_max": nelems_max,
        "n_collectives_by_name": dict(per_name),
        "collective_total_ms": round(total_us / 1000.0, 3),
        "collective_exposed_ms": round(total_exposed_us / 1000.0, 3),
        "collective_hidden_ms": round(total_hidden_us / 1000.0, 3),
        "collective_other_overlap_ms": round(total_overlap_other_coll_us / 1000.0, 3),
        "hidden_pct": round(100.0 * total_hidden_us / total_us, 3) if total_us else None,
        "same_stream_overlap_calls": same_stream_overlaps,
        "span_ms": round(span, 3),
        "steps": inferred,
        "steps_from_annotations": step_annotations,
        "per_step": None if not inferred else {
            "collective_calls": round(len(colls) / inferred, 3),
            "collective_ms": round(total_us / 1000.0 / inferred, 3),
            "exposed_ms": round(total_exposed_us / 1000.0 / inferred, 3),
            "hidden_ms": round(total_hidden_us / 1000.0 / inferred, 3),
            "span_ms": round(span / inferred, 3),
        },
        "collective_dur_us": {
            "n": len(durs),
            "median": round(sorted(durs)[len(durs) // 2], 3) if durs else None,
            "mean": round(sum(durs) / len(durs), 3) if durs else None,
            "p90": round(sorted(durs)[int(0.9 * (len(durs) - 1))], 3) if durs else None,
            "max": round(max(durs), 3) if durs else None,
        },
        "launch_wait_us": {
            "n": len(launch_waits),
            "median": round(sorted(launch_waits)[len(launch_waits) // 2], 3) if launch_waits else None,
            "mean": round(sum(launch_waits) / len(launch_waits), 3) if launch_waits else None,
        } if launch_waits else None,
        "by_name": {
            k: {"calls": per_name[k], "gpu_ms": round(per_name_ms[k], 3)}
            for k in sorted(per_name)
        },
        "by_msg_nelems": {
            str(k): {"calls": per_size[k], "gpu_ms": round(per_size_ms[k], 3)}
            for k in sorted(per_size, key=lambda x: (x is None, x))
        },
        "by_group": dict(per_group),
        "by_bucket": {
            k: {
                "calls": per_bucket[k],
                "gpu_ms": round(per_bucket_ms[k], 3),
                "exposed_ms": round(per_bucket_steps[k] / 1000.0, 3),
            }
            for k in sorted(per_bucket)
        },
        "hidden_by_peer_stream_ms": {
            k: round(v / 1000.0, 3) for k, v in exposed_by_stream_peer.items()
        },
        "records": records,
    }
    return out


def collect_traces(trace, trace_dir):
    if trace:
        return [trace]
    if not trace_dir:
        raise SystemExit("one of --trace / --trace-dir is required")
    pats = [
        os.path.join(trace_dir, "*-TP-*-DECODE.trace.json.gz"),
        os.path.join(trace_dir, "*-decode*.trace.json.gz"),
    ]
    files = sorted({p for pat in pats for p in glob.glob(pat)})
    if not files:
        files = sorted(glob.glob(os.path.join(trace_dir, "*.trace.json.gz")))
    if not files:
        raise SystemExit(f"no trace files under {trace_dir}")
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", help="single chrome trace (.json or .json.gz)")
    ap.add_argument("--trace-dir", help="directory with per-rank stage traces")
    ap.add_argument("--steps", type=int, default=None,
                    help="decode steps captured (profile_by_stage num_steps)")
    ap.add_argument("--collective-regex", default=DEFAULT_COLLECTIVE_REGEX)
    ap.add_argument("--collective-nelems-max", type=int, default=None,
                    help="only count collective kernels with In msg nelems <= N "
                         "(missing nelems always counted); used to separate "
                         "decode-sized calls from prefill-sized calls")
    ap.add_argument("--json", help="write the full report here")
    ap.add_argument("--rank-label", default=None, help="label for a single trace")
    args = ap.parse_args(argv)

    regex = re.compile(args.collective_regex)
    files = collect_traces(args.trace, args.trace_dir)
    reports = []
    for path in files:
        try:
            events, meta = load_events(path)
            rep = analyze_events(events, regex, args.steps, args.collective_nelems_max)
        except Exception as exc:  # never fabricate: record the failure
            rep = {
                "trace": path,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        else:
            rep["status"] = "ok"
            rep["trace"] = os.path.abspath(path)
            rep["trace_sha256"] = sha256_file(path)
            rep["trace_bytes"] = os.path.getsize(path)
            rep["distributed_info"] = meta.get("distributedInfo")
            rep["rank_label"] = args.rank_label
            # Rank from distributedInfo when available.
            di = meta.get("distributedInfo") or {}
            rep["rank"] = di.get("rank")
            rep["world_size"] = di.get("world_size")
            reports.append(rep)
            continue
        rep["trace"] = os.path.abspath(path)
        rep["trace_sha256"] = sha256_file(path)
        rep["trace_bytes"] = os.path.getsize(path)
        rep["rank_label"] = args.rank_label
        reports.append(rep)

        if len(files) == 1:
            summary = rep
        else:
            summary = None

    doc = {
        "tool": "eval/trace_exposure.py",
        "tool_version": VERSION,
        "steps": args.steps,
        "collective_regex": args.collective_regex,
        "traces": reports,
    }
    if len(reports) == 1 and reports[0].get("status") == "ok":
        doc.update({k: reports[0][k] for k in (
            "n_collectives", "collective_total_ms", "collective_exposed_ms",
            "collective_hidden_ms", "hidden_pct", "steps", "per_step",
            "by_name", "by_msg_nelems", "by_bucket", "collective_dur_us",
            "launch_wait_us", "span_ms", "rank", "world_size",
        )})

    if args.json:
        with open(args.json, "w") as f:
            json.dump(doc, f, indent=2)
        print(f"wrote {args.json}")

    # Human table
    print(f"{'trace':<48} {'calls':>6} {'gpu_ms':>10} {'exposed_ms':>11} "
          f"{'hidden%':>8} {'exposed/step':>13}")
    for rep in reports:
        if rep.get("status") != "ok":
            print(f"{os.path.basename(rep['trace']):<48} FAILED {rep.get('error')}")
            continue
        ps = rep.get("per_step") or {}
        print(f"{os.path.basename(rep['trace']):<48} {rep['n_collectives']:>6} "
              f"{rep['collective_total_ms']:>10.3f} {rep['collective_exposed_ms']:>11.3f} "
              f"{rep['hidden_pct']:>8.2f} {ps.get('exposed_ms', float('nan')):>13.3f}")
    return 0 if all(r.get("status") == "ok" for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
