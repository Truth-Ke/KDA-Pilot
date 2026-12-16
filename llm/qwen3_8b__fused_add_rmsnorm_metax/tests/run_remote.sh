#!/usr/bin/env bash
# Task-owned remote runner. Usage (inside the container):
#   bash tests/run_remote.sh correctness|bench|aa|summarize|tune|envelope|probe|arbiter
# Physical GPU 6 ONLY. cd is INSIDE the script so `nohup bash ... &` from any
# cwd works. Logs are the caller's responsibility (nohup redirect).
set -euo pipefail
TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_DIR"
export PATH=/opt/conda/bin:$PATH
export CUDA_VISIBLE_DEVICES=6
export MACA_VISIBLE_DEVICES=6
export REMOTE_GPU_ID=6
PY=/opt/conda/bin/python
case "${1:-}" in
  correctness)
    "$PY" bench/correctness.py --device cuda:0 --json docs/correctness_report.json
    ;;
  bench)
    "$PY" bench/benchmark.py --device cuda:0
    ;;
  aa)
    KDA_AA=1 "$PY" bench/benchmark.py --device cuda:0 --out bench/results_aa.jsonl
    ;;
  summarize)
    "$PY" bench/summarize_results.py --self-test
    "$PY" bench/summarize_results.py --floor "${FLOOR:-0.99}" --json docs/verdict.json
    ;;
  tune)
    "$PY" tests/tune_warps.py
    ;;
  envelope)
    "$PY" tests/bench_envelope.py --json docs/envelope.json
    ;;
  probe)
    "$PY" tests/probe_deployed.py
    ;;
  arbiter)
    "$PY" tests/dispatch_arbiter.py --device cuda:0
    ;;
  *)
    echo "unknown stage: ${1:-}" >&2; exit 2
    ;;
esac
