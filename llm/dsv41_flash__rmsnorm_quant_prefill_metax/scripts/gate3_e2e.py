"""Gate 3 e2e client with the policy-12 §7 evidence contract (fallback client).

Primary benchmark for a Gate 3 window is `python -m sglang.benchmark.serving`
(available at /root/metax_sglang/python/sglang/benchmark/serving.py, version
0.5.22+detached.dc2f7dfc49...). This script is the fallback when the window
owner wants a small deterministic paired workload; it records the same
normalized fields plus per-request records (including failures/truncations).

It never starts/stops/signals the service. Streaming by default so TTFT/TPOT
are measured; `--no-stream` records whole-request latency only.

Evidence fields recorded per round (policy 12 §7.2): framework_version,
candidate_id, model, status, measurement_kind, hardware, workload, sla,
metrics, spec_decode, cache, server_command, benchmark_command, artifacts.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

FILLER = ("The quick brown fox jumps over the lazy dog. "
          "Quantization and normalization kernels need exact contracts. ")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def make_prompt(ntok: int, tag: str) -> str:
    body = (FILLER * ((ntok // 10) + 2))[: max(64, ntok * 4)]
    return f"[{tag}] {body}\nReply with a numbered list."


def prompt_set(args):
    nonce = os.urandom(4).hex() if args.nonce else "fixed"
    return [make_prompt(args.prompt_tokens, f"{nonce}-{k}")
            for k in range(args.requests)]


def flush_cache(base_url):
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/flush_cache",
                                     data=b"{}",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 200
    except Exception:
        return False


def percentile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def request_streaming(args, prompt):
    body = {"model": args.model, "prompt": prompt,
            "max_tokens": args.max_tokens, "temperature": 0.0,
            "ignore_eos": True, "stream": True}
    if args.seed is not None:
        body["seed"] = args.seed
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    ntok = 0
    text = []
    finish = None
    meta = {}
    usage = {}
    err = None
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    doc = json.loads(payload)
                except Exception:
                    continue
                ch = (doc.get("choices") or [{}])[0]
                piece = ch.get("text") or ""
                if piece:
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    last_t = now
                    ntok += 1
                    text.append(piece)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                mi = ch.get("meta_info")
                if isinstance(mi, dict):
                    meta.update(mi)
                if isinstance(doc.get("usage"), dict):
                    usage.update(doc["usage"])
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    end = time.perf_counter()
    ttft = (first_t - t0) if first_t else None
    if first_t and last_t and ntok >= 2:
        tpot = (last_t - first_t) / (ntok - 1)
    else:
        tpot = None
    return {
        "prompt_sha": sha(prompt),
        "response_sha": sha("".join(text)),
        "ttft_s": ttft,
        "tpot_s": tpot,
        "e2e_s": end - t0,
        "chunk_tokens": ntok,
        "output_tokens": int(usage.get("completion_tokens", ntok) or ntok),
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "finish_reason": finish,
        "truncated": finish == "length",
        "error": err,
        "success": err is None,
        "meta_info": {k: meta[k] for k in (
            "spec_accept_length", "spec_block_accept_length",
            "spec_verify_ct", "spec_accepted_tokens") if k in meta},
        "cache": {k: v for k, v in meta.items() if "cache" in k.lower()},
    }


def request_nonstreaming(args, prompt):
    body = {"model": args.model, "prompt": prompt,
            "max_tokens": args.max_tokens, "temperature": 0.0,
            "ignore_eos": True, "stream": False}
    if args.seed is not None:
        body["seed"] = args.seed
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    err = None
    doc = {}
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            doc = json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    dt = time.perf_counter() - t0
    ch = (doc.get("choices") or [{}])[0]
    usage = doc.get("usage", {}) or {}
    meta = ch.get("meta_info") or {}
    return {
        "prompt_sha": sha(prompt),
        "response_sha": sha(ch.get("text") or ""),
        "ttft_s": None, "tpot_s": None, "e2e_s": dt,
        "chunk_tokens": 0,
        "output_tokens": int(usage.get("completion_tokens", 0) or 0),
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "finish_reason": ch.get("finish_reason"),
        "truncated": ch.get("finish_reason") == "length",
        "error": err, "success": err is None,
        "meta_info": {k: meta[k] for k in (
            "spec_accept_length", "spec_block_accept_length",
            "spec_verify_ct", "spec_accepted_tokens") if k in meta},
        "cache": {k: v for k, v in meta.items() if "cache" in k.lower()},
    }


def one_round(args, rnd):
    prompts = prompt_set(args)
    flushed = flush_cache(args.base_url) if args.flush_cache else None
    t0 = time.perf_counter()
    fn = request_nonstreaming if args.no_stream else request_streaming
    out = []
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(fn, args, p) for p in prompts]
        for f in cf.as_completed(futs):
            out.append(f.result())
    wall = time.perf_counter() - t0
    out.sort(key=lambda o: o["prompt_sha"])
    ok = [o for o in out if o["success"]]
    toks = sum(o["output_tokens"] for o in ok)
    ttfts = [o["ttft_s"] for o in ok if o["ttft_s"] is not None]
    tpots = [o["tpot_s"] for o in ok if o["tpot_s"] is not None]
    e2es = [o["e2e_s"] for o in ok]
    acc = [o["meta_info"]["spec_accept_length"] for o in ok
           if "spec_accept_length" in o["meta_info"]]
    return {
        "round": rnd,
        "flush_cache_ok": flushed,
        "wall_s": wall,
        "requests": len(out),
        "successes": len(ok),
        "success_rate": len(ok) / len(out) if out else 0.0,
        "output_tokens": toks,
        "output_tps": toks / wall if wall else 0.0,
        "metrics": {
            "ttft_p50_s": statistics.median(ttfts) if ttfts else None,
            "ttft_mean_s": statistics.mean(ttfts) if ttfts else None,
            "ttft_p99_s": percentile(ttfts, 0.99),
            "tpot_p50_s": statistics.median(tpots) if tpots else None,
            "tpot_mean_s": statistics.mean(tpots) if tpots else None,
            "tpot_p99_s": percentile(tpots, 0.99),
            "e2e_p50_s": statistics.median(e2es) if e2es else None,
            "e2e_p99_s": percentile(e2es, 0.99),
        },
        "spec_accept_length_real": (statistics.mean(acc) if acc else None),
        "responses": out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--candidate-id", default="candidate_001")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--requests", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--nonce", action="store_true")
    ap.add_argument("--flush-cache", action="store_true")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--server-command", default="")
    ap.add_argument("--server-log", default="")
    ap.add_argument("--sla-ttft-ms", type=float, default=None)
    ap.add_argument("--sla-tpot-ms", type=float, default=None)
    ap.add_argument("--min-success-rate", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    health = urllib.request.urlopen(args.base_url.rstrip("/") + "/health",
                                    timeout=30).status
    print("health", health, "label", args.label, "stream",
          not args.no_stream, flush=True)
    for w in range(args.warmup):
        one_round(args, -1 - w)
    rounds = [one_round(args, i) for i in range(args.rounds)]

    tps = [r["output_tps"] for r in rounds if r["success_rate"] > 0]
    med_tps = statistics.median(tps) if tps else 0.0
    med_ttft = statistics.median(
        [r["metrics"]["ttft_p50_s"] for r in rounds
         if r["metrics"]["ttft_p50_s"] is not None] or [0.0])
    med_tpot = statistics.median(
        [r["metrics"]["tpot_p50_s"] for r in rounds
         if r["metrics"]["tpot_p50_s"] is not None] or [0.0])
    all_requests = [o for r in rounds for o in r["responses"]]
    ok = [o for o in all_requests if o["success"]]
    status = ("ok" if len(ok) == len(all_requests) and all_requests
              else "partial" if ok else "failed")
    acc = [r["spec_accept_length_real"] for r in rounds
           if r["spec_accept_length_real"] is not None]
    spec_enabled = bool(args.server_command and "DSPARK" in args.server_command
                        or "speculative" in args.server_command)
    sla_passed = (med_ttft * 1e3 <= args.sla_ttft_ms
                  if args.sla_ttft_ms is not None else None)
    if sla_passed is not None and args.sla_tpot_ms is not None:
        sla_passed = sla_passed and (med_tpot * 1e3 <= args.sla_tpot_ms)
    normalized = {
        "framework_version": "sglang 0.5.22+detached.dc2f7dfc49.maca3.10.0.8.dsv41",
        "candidate_id": args.candidate_id,
        "arm": args.label,
        "model": args.model,
        "status": status,
        "measurement_kind": "serving_e2e_streaming" if not args.no_stream
                            else "serving_e2e_nonstreaming",
        "hardware": {"gpu_model": "MetaX C550-PL", "gpu_count": 8,
                     "visible_devices": "0-7"},
        "workload": {"scenario": args.label,
                     "input_len": args.prompt_tokens,
                     "output_len": args.max_tokens,
                     "num_prompts": args.requests,
                     "request_rate": 0.0,
                     "max_concurrency": args.concurrency,
                     "endpoint": "/v1/completions"},
        "sla": {"max_p50_ttft_ms": args.sla_ttft_ms,
                "max_p50_tpot_ms": args.sla_tpot_ms,
                "min_success_rate": args.min_success_rate,
                "passed": sla_passed},
        "metrics": {"output_token_throughput": med_tps,
                    "p50_ttft_s": med_ttft,
                    "p50_tpot_s": med_tpot,
                    "success_rate": len(ok) / len(all_requests) if all_requests else 0.0},
        "spec_decode": {"enabled": spec_enabled,
                        "algorithm": "DSPARK" if spec_enabled else "none",
                        "num_steps": None,
                        "num_draft_tokens": None,
                        "mean_accept_length": (statistics.mean(acc) if acc else None),
                        "mean_accept_length_source": ("real_meta_info" if acc
                                                      else "unavailable"),
                        "acceptance_rate": None},
        "cache": {"prefix_cache_enabled": not args.nonce,
                  "hit_rate": None, "kv_cache_tokens": None,
                  "utilization": None},
        "server_command": args.server_command,
        "benchmark_command": " ".join(sys.argv),
        "artifacts": {"server_log": args.server_log,
                      "raw_result": os.path.abspath(args.out),
                      "help_snapshot": None},
    }
    doc = {"label": args.label, "base_url": args.base_url, "args": vars(args),
           "rounds": rounds, "median_output_tps": med_tps,
           "median_latency_p50_s": med_tpot if med_tpot else med_ttft,
           "normalized": normalized,
           "prompt_set_sha": [r["responses"][0]["prompt_sha"] for r in rounds],
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"{args.label}: status={status} output_tps={med_tps:.2f} "
          f"ttft_p50={med_ttft*1e3:.1f}ms tpot_p50={med_tpot*1e3:.3f}ms "
          f"accept={normalized['spec_decode']['mean_accept_length']} -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
