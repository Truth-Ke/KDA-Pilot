#!/usr/bin/env bash
# Task-owned remote runner. Usage (inside the container):
#   bash tests/run_remote.sh correctness|bench|aa|summarize|probe|tune
# Physical GPU 7 ONLY. cd is INSIDE the script so `nohup bash ... &` from any
# cwd works. Logs are the caller's responsibility (nohup redirect).
set -euo pipefail
TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_DIR"
export PATH=/opt/conda/bin:$PATH
export CUDA_VISIBLE_DEVICES=7
export MACA_VISIBLE_DEVICES=7
export REMOTE_GPU_ID=7
PY=/opt/conda/bin/python
case "${1:-}" in
  correctness)
    "$PY" bench/correctness.py --device cuda:0 --json docs/correctness_report.json
    ;;
  bench)
    "$PY" bench/benchmark.py --device cuda:0
    ;;
  bench_final)
    "$PY" bench/benchmark.py --device cuda:0 --out bench/results_final.jsonl
    ;;
  aa)
    KDA_AA=1 "$PY" bench/benchmark.py --device cuda:0 --out bench/results_aa.jsonl
    ;;
  summarize)
    "$PY" bench/summarize_results.py --self-test
    "$PY" bench/summarize_results.py --floor "${FLOOR:-0.96}" --json docs/verdict.json
    ;;
  probe)
    "$PY" tests/probe_deployed.py
    ;;
  tune)
    "$PY" tests/tune_candidates.py
    ;;
  tune2)
    "$PY" tests/tune2.py
    ;;
  probe3)
    "$PY" tests/probe3.py
    ;;
  probe4)
    "$PY" tests/probe4.py
    ;;
  decompose)
    "$PY" tests/decompose.py
    ;;
  cold)
    TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/kda-metax/triton_cache_cold_poc1v2}" "$PY" tests/cold_start.py
    ;;
  *)
    echo "unknown stage: ${1:-}" >&2; exit 2
    ;;
esac
