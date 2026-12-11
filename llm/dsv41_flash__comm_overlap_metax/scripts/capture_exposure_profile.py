#!/usr/bin/env python3
"""Capture a production profile_by_stage trace from the running TP8 service.

This adds load to the shared 0.5.22 service.  Run it ONLY in a stop window
announced by the coordinator; the script refuses to start otherwise
(--i-have-window is required).  It never starts, stops or signals the service.

Flow
----
1. health + /server_info snapshot
2. one GSP warm wave (same parameters as the coordinator's baseline), sleep 15 s
3. POST /start_profile with profile_by_stage=true
4. one GSP measured wave (same script/params as the coordinator baseline)
5. wait for the auto-stop traces, POST /stop_profile as a no-op safety
6. write manifest.json with hashes, bench logs, server args subset

Output directory layout:
  <out>/profile/          traces (8 ranks, *-DECODE.trace.json.gz + prefill)
  <out>/bench_capture/    bench_serving stdout for the profiled wave
  <out>/bench_warm/       warm-wave stdout
  <out>/server_info.json
  <out>/manifest.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SEQ_LEN = {
    "gsp_system_prompt_len": 7782,
    "gsp_question_len": 410,
    "gsp_output_len": 64,
}

BENCH_ARGS = [
    "--backend", "sglang",
    "--base-url", "http://127.0.0.1:30000",
    "--dataset-name", "generated-shared-prefix",
    "--model", "DeepSeek-V4.1-Flash",
    "--max-concurrency", "15",
    "--gsp-system-prompt-len", str(SEQ_LEN["gsp_system_prompt_len"]),
    "--gsp-question-len", str(SEQ_LEN["gsp_question_len"]),
    "--gsp-output-len", str(SEQ_LEN["gsp_output_len"]),
    "--seed", "0",
    "--temperature", "0.0",
    "--disable-ignore-eos",
]


def log(msg):
    print(f"[capture {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def http_json(url, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bench_cmd(num_prompts, warmup):
    return [
        sys.executable, "-m", "sglang.benchmark.serving",
        *BENCH_ARGS,
        "--num-prompts", str(num_prompts),
        "--warmup-requests", str(warmup),
    ]


def run_bench(outdir, tag, num_prompts, warmup, timeout):
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / f"{tag}.log"
    cmd = bench_cmd(num_prompts, warmup)
    log(f"bench {tag}: {' '.join(cmd)}")
    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                              timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"bench {tag} exited {proc.returncode}; see {log_path}")
    return log_path


def wait_for_decode_traces(profile_dir, expect_ranks, deadline_s):
    """Wait until every TP rank has a *-DECODE.trace.json.gz file."""
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        found = {}
        for rank in range(expect_ranks):
            hits = glob.glob(str(profile_dir / f"*-TP-{rank}-DECODE.trace.json.gz"))
            if hits:
                found[rank] = max(hits, key=os.path.getmtime)
        if len(found) == expect_ranks:
            # let exporters finish writing
            sizes = [os.path.getsize(p) for p in found.values()]
            time.sleep(3)
            sizes2 = [os.path.getsize(p) for p in found.values()]
            if sizes == sizes2:
                return found
        time.sleep(2)
    return {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-steps", type=int, default=10,
                    help="decode steps to capture (profile_by_stage)")
    ap.add_argument("--prefill-steps", type=int, default=2,
                    help="prefill steps captured before decode (keep small)")
    ap.add_argument("--with-stack", action="store_true",
                    help="capture python stacks (short runs only)")
    ap.add_argument("--warmup-requests", type=int, default=15)
    ap.add_argument("--num-prompts", type=int, default=60)
    ap.add_argument("--warm-sleep", type=float, default=15.0)
    ap.add_argument("--profile-timeout", type=float, default=180.0)
    ap.add_argument("--bench-timeout", type=float, default=600.0)
    ap.add_argument("--api", default="http://127.0.0.1:30000")
    ap.add_argument("--pythonpath", default="/root/metax_sglang/python")
    ap.add_argument("--i-have-window", action="store_true",
                    help="required: a coordinator-announced stop window is open")
    args = ap.parse_args(argv)

    if not args.i_have_window:
        print("REFUSING: this script profiles the shared TP8 service.\n"
              "It only runs inside a coordinator-announced stop window; pass "
              "--i-have-window when that window is open.", file=sys.stderr)
        return 2

    os.environ.setdefault("PYTHONPATH", args.pythonpath)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    profile_dir = out / "profile"
    profile_dir.mkdir(exist_ok=True)

    health = http_json(args.api + "/health")
    log(f"health ok: {health}")
    server_info = http_json(args.api + "/server_info")
    (out / "server_info.json").write_text(json.dumps(server_info, indent=2))

    # Warm wave: same script/params as the coordinator baseline.
    t0 = time.time()
    warm_log = run_bench(out / "bench_warm", "gsp_warm", args.num_prompts,
                         args.warmup_requests, args.bench_timeout)
    log(f"warm wave done in {time.time() - t0:.1f}s; sleep {args.warm_sleep}s")
    time.sleep(args.warm_sleep)

    body = {
        "output_dir": str(profile_dir.resolve()),
        "num_steps": args.num_steps,
        "activities": ["CPU", "GPU"],
        "profile_by_stage": True,
        "with_stack": bool(args.with_stack),
        "record_shapes": False,
        "profile_prefix": "commoverlap",
    }
    req_dir = profile_dir
    resp = http_json(args.api + "/start_profile", body, timeout=120)
    log(f"start_profile: {resp}")

    t1 = time.time()
    cap_log = run_bench(out / "bench_capture", "gsp_capture", args.num_prompts,
                        0, args.bench_timeout)
    log(f"capture wave done in {time.time() - t1:.1f}s")

    traces = wait_for_decode_traces(profile_dir, 8, args.profile_timeout)
    try:
        http_json(args.api + "/stop_profile", {}, timeout=120)
    except Exception as exc:  # auto-stop already happened: not a failure
        log(f"stop_profile no-op: {exc}")

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "api": args.api,
        "out": str(out.resolve()),
        "profile_dir": str(profile_dir.resolve()),
        "num_steps_requested": args.num_steps,
        "prefill_steps_requested": args.prefill_steps,
        "with_stack": bool(args.with_stack),
        "bench_args": BENCH_ARGS,
        "num_prompts": args.num_prompts,
        "warmup_requests": args.warmup_requests,
        "server_info_sha256": sha256_file(out / "server_info.json"),
        "bench_warm_log": str(warm_log.resolve()),
        "bench_capture_log": str(cap_log.resolve()),
        "health": health,
        "decode_traces": {},
        "all_traces": {},
        "status": "ok" if len(traces) == 8 else "incomplete",
    }
    for rank, path in sorted(traces.items()):
        manifest["decode_traces"][rank] = {
            "path": str(Path(path).resolve()),
            "sha256": sha256_file(path),
            "bytes": os.path.getsize(path),
        }
    for path in sorted(glob.glob(str(profile_dir / "*.trace.json.gz"))):
        manifest["all_traces"][os.path.basename(path)] = {
            "path": path,
            "sha256": sha256_file(path),
            "bytes": os.path.getsize(path),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"manifest: {out / 'manifest.json'} status={manifest['status']}")
    return 0 if manifest["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
