#!/usr/bin/env python3
"""Build per-request records + a normalized result row (policy 7).

Reads the last JSON object from <run-dir>/<scenario>_<tag>.jsonl (the
sglang.benchmark.serving --output-details row), segments the flat `itls`
by per-request output length, writes per-request JSONL + a normalized JSON
row, and optionally merges a frozen-config JSON and an extra JSON (spec /
cache / MHC dump counts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys


def load_last(path: str):
    with open(path) as f:
        lines = [l for l in f if l.strip()]
    return json.loads(lines[-1]) if lines else None


def q(vals, p: float):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[i]


def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--scenario", default="8k", choices=["8k", "bs1"])
    ap.add_argument("--candidate", default="unknown")
    ap.add_argument("--status", default="ok")
    ap.add_argument("--config", default=None,
                    help="frozen-config JSON (framework/hardware/workload/...)")
    ap.add_argument("--extra", default=None,
                    help="extra JSON (spec_decode/cache/mhc_ext_hits)")
    ap.add_argument("--server-log", default="")
    ap.add_argument("--benchmark-command", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    raw_path = os.path.join(args.run_dir, f"{args.scenario}_{args.tag}.jsonl")
    d = load_last(raw_path)
    if d is None:
        print(f"missing/empty {raw_path}", file=sys.stderr)
        return 2
    cfg = json.load(open(args.config)) if args.config else {}
    extra = json.load(open(args.extra)) if args.extra else {}

    texts = d.get("generated_texts", [])
    ttfts = d.get("ttfts", [])
    out_lens = d.get("output_lens", [])
    in_lens = d.get("input_lens", [])
    errors = d.get("errors", [])
    raw_itls = d.get("itls", [])
    n = len(texts)
    nested = bool(raw_itls) and isinstance(raw_itls[0], (list, tuple))
    if nested:
        segmented = len(raw_itls) == n and all(
            len(raw_itls[i]) == max(0, (out_lens[i] or 0) - 1)
            for i in range(n)
        )
    else:
        expected_itls = sum(max(0, (out_lens[i] or 0) - 1) for i in range(n))
        segmented = len(raw_itls) == expected_itls
    pos = 0
    rows = []
    for i in range(n):
        out_len = out_lens[i] if i < len(out_lens) else None
        ttft = ttfts[i] if i < len(ttfts) else None
        err = errors[i] if i < len(errors) else ""
        seg = []
        if segmented and nested:
            seg = raw_itls[i]
        elif segmented:
            k = max(0, (out_len or 0) - 1)
            seg = raw_itls[pos:pos + k]
            pos += k
        tpot = mean(seg) * 1000.0 if seg else None  # itls are seconds
        e2e = None
        if ttft is not None:
            e2e = ttft + (sum(seg) * 1000.0 if seg else 0.0)
        w = cfg.get("workload", {})
        req_out = w.get("gsp_output_len") if args.scenario == "8k" else w.get("bs1_output_len")
        rows.append({
            "index": i,
            "input_len": in_lens[i] if i < len(in_lens) else None,
            "output_len": out_len,
            "ttft_ms": ttft,
            "tpot_ms": tpot,
            "e2e_ms": e2e,
            "success": not bool(err),
            "error": err,
            "truncated": bool(req_out and out_len is not None and out_len < req_out),
            "output_sha256": hashlib.sha256(texts[i].encode()).hexdigest(),
        })

    ok = [r for r in rows if r["success"]]
    success_rate = len(ok) / n if n else 0.0
    metrics = {
        "output_token_throughput": d.get("output_throughput"),
        "duration_s": d.get("duration"),
        "completed": d.get("completed"),
        "num_requests": n,
        "success_rate": success_rate,
        "p50_ttft_ms": d.get("p50_ttft_ms", d.get("median_ttft_ms")),
        "mean_ttft_ms": d.get("mean_ttft_ms"),
        "p99_ttft_ms": d.get("p99_ttft_ms"),
        "p50_tpot_ms": d.get("median_tpot_ms"),
        "mean_tpot_ms": d.get("mean_tpot_ms"),
        "p99_tpot_ms": d.get("p99_tpot_ms"),
        "p50_e2e_ms": d.get("median_e2e_latency_ms"),
        "mean_e2e_ms": d.get("mean_e2e_latency_ms"),
        "p99_e2e_ms": d.get("p99_e2e_latency_ms"),
        "itl_p99_ms": d.get("p99_itl_ms"),
        "concurrency": d.get("concurrency"),
        "max_concurrent_requests": d.get("max_concurrent_requests"),
    }
    # per-request medians/p99 (where the flat itls allow segmentation)
    metrics["per_request_p50_tpot_ms"] = q([r["tpot_ms"] for r in rows], 0.50)
    metrics["per_request_p99_tpot_ms"] = q([r["tpot_ms"] for r in rows], 0.99)
    spec = {
        "enabled": True,
        "algorithm": "DSPARK",
        "num_steps": cfg.get("spec_decode", {}).get("num_steps"),
        "num_draft_tokens": cfg.get("spec_decode", {}).get("num_draft_tokens"),
        "mean_accept_length": d.get("accept_length"),
        "mean_accept_length_source": d.get("accept_length_source"),
        "num_spec_requests": d.get("num_spec_requests"),
        "spec_verify_ct": d.get("spec_verify_ct"),
        "acceptance_rate": extra.get("spec_decode", {}).get("acceptance_rate"),
    }
    cache = d.get("cache_report", {}) or cfg.get("cache", {})
    per_path = os.path.join(args.run_dir, f"per_request_{args.scenario}_{args.tag}.jsonl")
    with open(per_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    workload = dict(cfg.get("workload", {}), scenario=args.scenario,
                    endpoint="127.0.0.1:30000", request_rate="inf",
                    seed=cfg.get("seed", 0))
    workload.update({
        "input_len_p50": q([r["input_len"] for r in rows], 0.50),
        "input_len_p95": q([r["input_len"] for r in rows], 0.95),
        "output_len_p50": q([r["output_len"] for r in rows], 0.50),
        "output_len_p95": q([r["output_len"] for r in rows], 0.95),
    })
    row = {
        "framework_version": cfg.get("framework_version"),
        "framework_commit": cfg.get("framework_commit"),
        "framework_git_status": cfg.get("framework_git_status"),
        "start_script_sha256": cfg.get("start_script_sha256"),
        "patch_manifest": cfg.get("patch_manifest"),
        "versions": cfg.get("versions"),
        "candidate_id": args.candidate,
        "model": cfg.get("model"),
        "status": args.status,
        "measurement_kind": "e2e-serving",
        "hardware": cfg.get("hardware"),
        "workload": workload,
        "sla": {
            "max_p50_ttft_ms": cfg.get("sla", {}).get("max_p50_ttft_ms", 1500),
            "max_p50_tpot_ms": cfg.get("sla", {}).get("max_p50_tpot_ms", 30),
            "min_success_rate": cfg.get("sla", {}).get("min_success_rate", 0.99),
            "passed": bool(
                (metrics["p50_ttft_ms"] or 1e9) <= cfg.get("sla", {}).get("max_p50_ttft_ms", 1500)
                and (metrics["p50_tpot_ms"] or 1e9) <= cfg.get("sla", {}).get("max_p50_tpot_ms", 30)
                and success_rate >= cfg.get("sla", {}).get("min_success_rate", 0.99)
            ),
        },
        "metrics": metrics,
        "spec_decode": spec,
        "cache": cache,
        "mhc_ext": extra.get("mhc_ext"),
        "server_command": cfg.get("server_command"),
        "benchmark_command": args.benchmark_command,
        "artifacts": {
            "server_log": args.server_log,
            "raw_result": raw_path,
            "per_request": per_path,
            "hashes": raw_path + ".hashes.json",
            "help_snapshot": cfg.get("help_snapshot"),
        },
    }
    out = args.out or os.path.join(args.run_dir, f"normalized_{args.scenario}_{args.tag}.json")
    json.dump(row, open(out, "w"), indent=2)
    print(json.dumps(row, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
