#!/usr/bin/env python3
"""Run the same-script GSP e2e benchmark N rounds and parse the results.

The script is a client only: it never starts/stops/signals the service.  Run it
in a coordinator window.  All rounds use identical arguments (the coordinator's
baseline: 60 prompts, c15, 8K GSP, output 64, warmup 15).

Output JSON:
  {"rounds": [{metrics, log}], "summary": {...}, "baseline": {...},
   "speedup_tpot": ..., "speedup_throughput": ...}
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

BENCH_ARGS = [
    "--backend", "sglang",
    "--base-url", "http://127.0.0.1:30000",
    "--dataset-name", "generated-shared-prefix",
    "--model", "DeepSeek-V4.1-Flash",
    "--max-concurrency", "15",
    "--gsp-system-prompt-len", "7782",
    "--gsp-question-len", "410",
    "--gsp-output-len", "64",
    "--seed", "0",
    "--temperature", "0.0",
    "--disable-ignore-eos",
]

KEYS = [
    "Successful requests",
    "Benchmark duration (s)",
    "Request throughput (req/s)",
    "Output token throughput (tok/s)",
    "Total token throughput (tok/s)",
    "Total generated tokens",
    "Mean TTFT (ms)",
    "Median TTFT (ms)",
    "Mean TPOT (ms)",
    "Median TPOT (ms)",
    "P90 TPOT (ms)",
    "P99 TPOT (ms)",
]


def parse_metrics(log_text):
    out = {}
    for key in KEYS:
        m = re.search(rf"^\s*{re.escape(key)}:\s*([0-9.]+)\s*$", log_text, re.M)
        if m:
            out[key] = float(m.group(1))
    return out


def run_round(outdir, tag, num_prompts, warmup, timeout, output_len=64,
              save_requests=False):
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / f"{tag}.log"
    bench_args = list(BENCH_ARGS)
    idx = bench_args.index("--gsp-output-len")
    bench_args[idx + 1] = str(output_len)
    cmd = [sys.executable, "-m", "sglang.benchmark.serving", *bench_args,
           "--num-prompts", str(num_prompts), "--warmup-requests", str(warmup)]
    if save_requests:
        # policy §7.5: per-request records including failures/truncations.
        # Flags follow the bench args Namespace (output_file/output_details);
        # the Gate 3 preflight checks them in --help before first use.
        cmd += ["--output-file", str(outdir / f"{tag}-requests.jsonl"),
                "--output-details"]
    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    text = log_path.read_text(errors="replace")
    metrics = parse_metrics(text)
    metrics["exit_code"] = proc.returncode
    metrics["log"] = str(log_path.resolve())
    if proc.returncode != 0 or "Successful requests" not in metrics:
        metrics["ok"] = 0
    else:
        metrics["ok"] = 1 if metrics["Successful requests"] >= num_prompts else 0
    return metrics


def summarize(rounds):
    ok = [r for r in rounds if r.get("ok")]
    if not ok:
        return {"ok_rounds": 0}
    keys = ["Output token throughput (tok/s)", "Median TPOT (ms)",
            "Median TTFT (ms)", "Mean TPOT (ms)", "Total generated tokens"]
    summary = {"ok_rounds": len(ok), "rounds": len(rounds)}
    for key in keys:
        vals = [r[key] for r in ok if key in r]
        if vals:
            summary[key] = {
                "median": statistics.median(vals),
                "min": min(vals),
                "max": max(vals),
                "values": vals,
            }
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--num-prompts", type=int, default=60)
    ap.add_argument("--warmup-requests", type=int, default=15)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--baseline", help="baseline summary/runs JSON (from a prior run)")
    ap.add_argument("--tag", default="e2e")
    ap.add_argument("--output-len", type=int, default=64,
                    help="generated tokens per request; use 1 to neutralize speculative acceptance-length / token-trajectory effects")
    ap.add_argument("--save-requests", action="store_true",
                    help="save per-request records (policy 7.5): passes "
                         "--output-file <out>/<tag>-requests.jsonl --output-details")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rounds = []
    for i in range(args.rounds):
        t0 = time.time()
        m = run_round(out, f"{args.tag}-r{i + 1}", args.num_prompts,
                      args.warmup_requests, args.timeout, args.output_len,
                      args.save_requests)
        m["round"] = i + 1
        m["wall_s"] = round(time.time() - t0, 3)
        rounds.append(m)
        print(f"round {i + 1}: ok={m['ok']} tpot={m.get('Median TPOT (ms)')} "
              f"out_tok/s={m.get('Output token throughput (tok/s)')}")

    summary = summarize(rounds)
    doc = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "bench_args": BENCH_ARGS,
        "num_prompts": args.num_prompts,
        "warmup_requests": args.warmup_requests,
        "output_len": args.output_len,
        "save_requests": args.save_requests,
        "rounds": rounds,
        "summary": summary,
        "baseline": None,
    }
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text())
        doc["baseline"] = baseline
        base_tpot = None
        base_tput = None
        if "summary" in baseline:
            s = baseline["summary"]
            base_tpot = (s.get("Median TPOT (ms)") or {}).get("median")
            base_tput = (s.get("Output token throughput (tok/s)") or {}).get("median")
        if base_tpot and "Median TPOT (ms)" in summary:
            doc["speedup_tpot"] = base_tpot / summary["Median TPOT (ms)"]["median"]
        if base_tput and "Output token throughput (tok/s)" in summary:
            doc["speedup_throughput"] = (
                summary["Output token throughput (tok/s)"]["median"] / base_tput
            )
        base_tokens = (s.get("Total generated tokens") or {}).get("median")
        cur_tokens = (summary.get("Total generated tokens") or {}).get("median")
        if base_tokens is not None and cur_tokens is not None:
            doc["token_count_match"] = (base_tokens == cur_tokens)
            if not doc["token_count_match"]:
                print(f"WARNING: generated-token counts differ "
                      f"(baseline {base_tokens}, candidate {cur_tokens}); "
                      f"throughput comparison is invalid without a paired, "
                      f"token-identical trajectory or --output-len 1")
    (out / "bench_e2e.json").write_text(json.dumps(doc, indent=2))
    print("summary:", json.dumps(summary, indent=2))
    if "speedup_tpot" in doc:
        print(f"TPOT speedup vs baseline: {doc['speedup_tpot']:.4f}x")
    return 0 if summary.get("ok_rounds", 0) == args.rounds else 1


if __name__ == "__main__":
    sys.exit(main())
