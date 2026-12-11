"""Build the normalized per-arm/round result rows (evidence contract §7.2).

Reads the raw bench JSONs (``<group>_<arm>_<mark><n>.json``) plus the frozen
manifest (``freeze.json``) and writes one JSONL line per round:

  framework_version/commit, candidate_id, model, status, measurement_kind,
  hardware{}, workload{}, sla{}, metrics{}, spec_decode{}, cache{},
  server_command, benchmark_command, artifacts{}.

Per-request arrays are present when the bench ran with ``--output-details``
(and ``--cache-report``); older rounds without details are recorded with
``per_request: null`` and a note rather than silently omitted.

Usage:
  python3 scripts/gate3_record.py runs/gate3c \
      --freeze runs/gate3c/freeze.json \
      --out runs/gate3c/records.jsonl \
      [--failed failed_arms.json] [--configs configs.json]
"""
import argparse
import glob
import json
import math
import os
import statistics


ARM_FLAGS = {
    "aa1": {"SGLANG_OPT_DSV4_CAND_TOPK_JIT": 0,
             "SGLANG_OPT_DSV4_TOKEN_TOPK_V2": 0},
    "aa2": {"SGLANG_OPT_DSV4_CAND_TOPK_JIT": 0,
             "SGLANG_OPT_DSV4_TOKEN_TOPK_V2": 0},
    "s1": {"SGLANG_OPT_DSV4_CAND_TOPK_JIT": 1,
            "SGLANG_OPT_DSV4_TOKEN_TOPK_V2": 0},
    "s2": {"SGLANG_OPT_DSV4_CAND_TOPK_JIT": 0,
            "SGLANG_OPT_DSV4_TOKEN_TOPK_V2": 1},
    "s12": {"SGLANG_OPT_DSV4_CAND_TOPK_JIT": 1,
             "SGLANG_OPT_DSV4_TOKEN_TOPK_V2": 1},
    "fused": {"SGLANG_OPT_DSV4_CAND_TOPK_JIT": 0,
               "SGLANG_OPT_DSV4_TOKEN_TOPK_V2": 0,
               "SGLANG_OPT_DSV4_FUSED_BLOCK_SELECT": 1},
}


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return values[idx]


def parse_name(path):
    base = os.path.basename(path)
    stem = base[:-5] if base.endswith(".json") else base
    parts = stem.split("_")
    group = parts[0]
    arm = parts[1]
    mark = parts[2]
    return group, arm, mark


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--failed", default=None,
                    help="JSON list of {arm, round, reason} failed arms")
    ap.add_argument("--configs", default=None,
                    help="JSON {arm: {flag: value}} overrides")
    ap.add_argument("--num-prompts", type=int, default=None,
                    help="fallback when per-request details are absent")
    ap.add_argument("--candidate", default=None,
                    help="JSON {arm: candidate_id}")
    args = ap.parse_args()

    out_path = args.out or os.path.join(args.outdir, "records.jsonl")
    freeze = load_json(args.freeze) if args.freeze else {}
    overrides = load_json(args.configs) if args.configs else {}
    candidates = load_json(args.candidate) if args.candidate else {}
    server_info = {}
    files = sorted(glob.glob(os.path.join(args.outdir, "*.json")))
    rows = []
    for path in files:
        name = os.path.basename(path)
        if name in ("freeze.json", "records.jsonl", "configs.json"):
            continue
        if "_w" not in name and "_r" not in name:
            continue
        data = load_json(path)
        if not data:
            continue
        group, arm, mark = parse_name(path)
        si = data.get("server_info") or {}
        server_info = si or server_info
        details = data.get("input_lens") is not None
        input_lens = data.get("input_lens") or []
        output_lens = data.get("output_lens") or []
        errors = data.get("errors") or []
        cached = data.get("cached_tokens") or []
        num_prompts = (len(input_lens) if details else
                       args.num_prompts or data.get("completed"))
        completed = data.get("completed") or 0
        success = (completed / num_prompts) if num_prompts else None
        if details:
            failed_req = sum(1 for e in errors if e)
        else:
            failed_req = None
        hit_rate = None
        if details and cached and sum(input_lens):
            hit_rate = round(sum(cached) / sum(input_lens), 4)
        metrics = {
            "output_token_throughput": data.get("output_throughput"),
            "p50_ttft_ms": data.get("median_ttft_ms"),
            "mean_ttft_ms": data.get("mean_ttft_ms"),
            "p99_ttft_ms": data.get("p99_ttft_ms"),
            "p50_tpot_ms": data.get("median_tpot_ms"),
            "mean_tpot_ms": data.get("mean_tpot_ms"),
            "p99_tpot_ms": data.get("p99_tpot_ms"),
            "p50_e2e_latency_ms": data.get("median_e2e_latency_ms"),
            "mean_e2e_latency_ms": data.get("mean_e2e_latency_ms"),
            "p99_e2e_latency_ms": data.get("p99_e2e_latency_ms"),
            "success_rate": None if success is None else round(success, 4),
        }
        log_path = path[:-5] + ".log"
        bench_cmd = None
        if os.path.exists(log_path):
            with open(log_path, errors="replace") as f:
                for line in f:
                    if line.startswith("+ ") and "benchmark.serving" in line:
                        bench_cmd = line[2:].strip()
                        break
        spec_enabled = False
        if freeze.get("server_command"):
            spec_enabled = "speculative" in freeze["server_command"]
        row = {
            "record_version": "policy7-v2",
            "window": os.path.basename(os.path.normpath(args.outdir)),
            "group": group,
            "round": mark,
            "framework_version": (
                freeze.get("launch_log_versions", {}).get("sglang")
                or freeze.get("sglang_version")),
            "commit": (freeze.get("git") or {}).get("rev", {}).get("out")
            if freeze.get("git_available") else None,
            "commit_note": None if freeze.get("git_available") else
            "git unavailable; use freeze.tree_files sha256 as source identity",
            "candidate_id": candidates.get(arm),
            "model": si.get("model_path"),
            "status": "ok" if success == 1.0 else
            ("partial" if success else "failed"),
            "measurement_kind": (
                "e2e_%s_gsp_%s" % ("warm" if "_w" in name else "cold",
                                   "8k" if group == "8k" else "long")),
            "hardware": {
                "gpu_model": "MXC550-PL",
                "gpu_count": 8,
                "visible_devices": "TP8 (all 8 GPUs)",
            },
            "workload": {
                "scenario": data.get("dataset_name"),
                "num_prompts": num_prompts,
                "request_rate": ("inf" if data.get("request_rate") == math.inf
                                 else data.get("request_rate")),
                "max_concurrency": data.get("max_concurrency"),
                "endpoint": "127.0.0.1:30000",
                "input_len_p50": pct(input_lens, 0.50) if details else None,
                "input_len_p95": pct(input_lens, 0.95) if details else None,
                "output_len_p50": pct(output_lens, 0.50) if details else None,
            },
            "sla": {
                "max_p50_ttft_ms": None,
                "max_p50_tpot_ms": None,
                "min_success_rate": 1.0,
                "passed": success == 1.0,
            },
            "metrics": metrics,
            "spec_decode": {
                "enabled": spec_enabled,
                "algorithm": "DSPARK" if spec_enabled else None,
                "num_steps": 3 if spec_enabled else None,
                "num_draft_tokens": None,
                "mean_accept_length": data.get("accept_length"),
                "mean_accept_length_source": data.get("accept_length_source"),
                "acceptance_rate": None,
            },
            "cache": {
                "prefix_cache_enabled": not bool(
                    si.get("disable_radix_cache", False)),
                "hit_rate": hit_rate,
                "kv_cache_tokens": None,
                "utilization": None,
            },
            "per_request": {
                "present": bool(details),
                "failed_requests": failed_req,
                "arrays_in_raw_json": (
                    ["input_lens", "output_lens", "ttfts", "itls", "errors",
                     "cached_tokens"] if details else None),
            },
            "server_command": freeze.get("server_command"),
            "benchmark_command": bench_cmd,
            "flags": overrides.get(arm, ARM_FLAGS.get(arm, {})),
            "artifacts": {
                "server_log": freeze.get("launch_log"),
                "raw_result": path,
                "bench_log": log_path if os.path.exists(log_path) else None,
                "freeze": args.freeze,
            },
        }
        rows.append(row)

    failed = load_json(args.failed) if args.failed else None
    for item in failed or []:
        rows.append({
            "record_version": "policy7-v2",
            "window": os.path.basename(os.path.normpath(args.outdir)),
            "group": item.get("group"),
            "round": item.get("round"),
            "candidate_id": item.get("candidate_id"),
            "status": "failed",
            "failure_reason": item.get("reason"),
            "flags": overrides.get(item.get("arm"), ARM_FLAGS.get(
                item.get("arm"), {})),
            "artifacts": item.get("artifacts"),
        })

    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    print(out_path, len(rows))


if __name__ == "__main__":
    main()
