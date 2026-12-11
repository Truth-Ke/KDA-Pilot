#!/usr/bin/env python3
"""Analyze a production profile_by_stage decode trace.

Reads a torch-profiler Chrome trace (.json or .json.gz), segments it into
decode steps and tables the attention-family GPU kernels by calls/step and
us/step. Emits the Gate-0 table and the Gate-1 Amdahl upper bound.

No numbers are invented: if a step marker or a kernel cannot be found the
script says so and exits non-zero.
"""

import gzip
import json
import re
import sys
from collections import defaultdict

ATTN_PATTERNS = [
    r"flash_mla",
    r"flashmla",
    r"sparse_decode",
    r"sparse_mla",
    r"splitkv_fwd_sparse",
    r"fmha",
    r"flash_attn",
    r"\bmla\b",
    r"mqa_logits",
    r"attention",
]
ATTN_RE = re.compile("|".join(ATTN_PATTERNS), re.IGNORECASE)


def load_events(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            obj = json.load(f)
    else:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    if isinstance(obj, dict):
        return obj.get("traceEvents", [])
    return obj


def is_gpu_kernel(ev):
    if ev.get("ph") != "X":
        return False
    cat = (ev.get("cat") or "").lower()
    if cat in ("kernel", "gpu_memcpy", "gpu_memset", "gpu_kernel"):
        return True
    args = ev.get("args") or {}
    # MetaX torch profiler may label device work differently; stream is a hint.
    if cat == "" and ("stream" in args or "External id" in args):
        name = ev.get("name") or ""
        return bool(name) and "python" not in name.lower()
    return False


def main():
    if len(sys.argv) < 2:
        print("usage: analyze_profile.py <trace.json[.gz]> [--json-out PATH]",
              file=sys.stderr)
        return 2
    path = sys.argv[1]
    out_path = None
    if "--json-out" in sys.argv:
        out_path = sys.argv[sys.argv.index("--json-out") + 1]

    events = load_events(path)
    kernels = [e for e in events if is_gpu_kernel(e) and e.get("dur", 0) > 0]
    if not kernels:
        print("ERROR: no GPU kernel events found", file=sys.stderr)
        print("event categories:",
              sorted({(e.get("cat") or "") for e in events}), file=sys.stderr)
        return 3

    # Step segmentation: SGLang emits a CPU op per scheduler step.
    step_events = [
        e for e in events
        if e.get("ph") == "X"
        and re.search(r"run_batch|run_batch_overlap|scheduler\.run",
                      (e.get("name") or ""), re.IGNORECASE)
        and (e.get("cat") or "").lower() in
        ("cpu_op", "user_annotation", "python_function")
    ]
    step_source = "scheduler.run_batch CPU op"
    if not step_events:
        # fallback: SGLang user annotations like "decode_step" / "step"
        step_events = [
            e for e in events
            if e.get("ph") == "X"
            and re.search(r"decode[ _-]?step|step[ _-]?span|\bstep\b",
                          (e.get("name") or ""), re.IGNORECASE)
            and (e.get("cat") or "").lower() in
            ("user_annotation", "python_function")
        ]
        step_source = "step annotation"
    if not step_events:
        print("ERROR: no per-step marker found; cannot compute per-step "
              "shares without inventing a denominator", file=sys.stderr)
        names = defaultdict(int)
        for e in events:
            if e.get("ph") == "X" and (e.get("cat") or "") in (
                    "cpu_op", "user_annotation"):
                names[e.get("name")] += 1
        for n, c in sorted(names.items(), key=lambda kv: -kv[1])[:40]:
            print(f"  cpu op {c:6d}  {n}", file=sys.stderr)
        return 4

    step_events.sort(key=lambda e: e["ts"])
    # A step span ends at the next step marker; the last one is dropped
    # because its end is unknown.
    spans = []
    for a, b in zip(step_events, step_events[1:]):
        span_us = b["ts"] - a["ts"]
        if span_us > 0:
            spans.append((a["ts"], b["ts"], span_us))

    kernels.sort(key=lambda e: e["ts"])
    per_step = defaultdict(lambda: [0, 0.0])
    step_totals = []
    for ts0, ts1, span_us in spans:
        total = 0.0
        for k in kernels:
            if ts0 <= k["ts"] < ts1:
                name = k["name"]
                per_step[name][0] += 1
                per_step[name][1] += k["dur"]
                total += k["dur"]
        step_totals.append((span_us, total))
    n = len(spans)
    if n == 0:
        print("ERROR: no complete step spans", file=sys.stderr)
        return 5

    # Aggregate
    rows = []
    for name, (calls, dur) in per_step.items():
        rows.append({
            "name": name,
            "calls": calls,
            "calls_per_step": calls / n,
            "us_per_step": dur / n,
        })
    rows.sort(key=lambda r: -r["us_per_step"])

    attn = [r for r in rows if ATTN_RE.search(r["name"])]
    attn_us_per_step = sum(r["us_per_step"] for r in attn)
    all_us_per_step = sum(r["us_per_step"] for r in rows)
    step_wall_us = sum(s for s, _ in step_totals) / n
    total_kernel_us = sum(t for _, t in step_totals) / n

    f_wall = attn_us_per_step / step_wall_us if step_wall_us else 0.0
    f_kernel = attn_us_per_step / total_kernel_us if total_kernel_us else 0.0

    def amdahl(f, s):
        return 1.0 - 1.0 / ((1.0 - f) + f / s)

    result = {
        "trace": path,
        "steps": n,
        "step_source": step_source,
        "step_wall_us_per_step": step_wall_us,
        "kernel_us_per_step": total_kernel_us,
        "attention_us_per_step": attn_us_per_step,
        "attention_share_of_step_wall_pct": 100.0 * f_wall,
        "attention_share_of_kernel_time_pct": 100.0 * f_kernel,
        "amdahl_upper_bound_pct": {
            f"S={s}": 100.0 * amdahl(f_wall, s) for s in (1.2, 1.5, 2.0, 4.0)
        },
        "attention_kernels": attn,
        "top_kernels": rows[:25],
    }
    print(f"trace: {path}")
    print(f"steps: {n}  (segmented by {step_source})")
    print(f"step wall: {step_wall_us:.1f} us/step   "
          f"kernel total: {total_kernel_us:.1f} us/step")
    print(f"attention family: {attn_us_per_step:.1f} us/step  "
          f"= {100.0 * f_wall:.2f}% of step wall, "
          f"{100.0 * f_kernel:.2f}% of kernel time")
    print("attention kernels (calls/step, us/step):")
    for r in attn:
        print(f"  {r['calls_per_step']:8.1f}  {r['us_per_step']:10.1f}  {r['name']}")
    print("Amdahl upper bound (decode TPOT):")
    for s in (1.2, 1.5, 2.0, 4.0):
        print(f"  S={s:<4}  delta <= {100.0 * amdahl(f_wall, s):.2f}%")
    print("top kernels by us/step:")
    for r in rows[:25]:
        print(f"  {r['calls_per_step']:8.1f}  {r['us_per_step']:10.1f}  {r['name']}")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
