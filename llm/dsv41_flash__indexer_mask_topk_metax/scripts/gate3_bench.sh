#!/bin/bash
# Gate 3 e2e bench for indexer-mask-topk-c550.
# Runs two generated-shared-prefix groups (8K context and ~120K context)
# against an ALREADY-RUNNING sglang service. Never starts/stops/signals it.
# Usage: bash scripts/gate3_bench.sh <outdir> [tag]
#   env: HOST (default 127.0.0.1), PORT (default 30000),
#        BENCH_GROUPS (default "8k long")
set -euo pipefail
OUT=${1:?usage: gate3_bench.sh <outdir> [tag]}
TAG=${2:-run}
BENCH_GROUPS=${BENCH_GROUPS:-"8k long"}   # subset of "8k long"
CACHE_FLUSH=${CACHE_FLUSH:-1}             # 1=cold-cache rounds, 0=warm shared-prefix
FLUSH_ARGS=()
[ "$CACHE_FLUSH" = "1" ] && FLUSH_ARGS+=(--flush-cache)
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-30000}
mkdir -p "$OUT"
export MACA_PATH=${MACA_PATH:-/opt/maca-3.10.0}
export CUCC_PATH=${CUCC_PATH:-/opt/maca-3.10.0/tools/cu-bridge}
export LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=/opt/conda/bin:$PATH
export PYTHONPATH=/root/metax_sglang/python${PYTHONPATH:+:$PYTHONPATH}

if [[ " $BENCH_GROUPS " == *" 8k "* ]]; then
# 8K group: the report's GSP shape (system 7782 + question 410, output 64,
# concurrency 15, warmup 15).  --output-details saves per-request lens /
# ttft / itl / errors; --cache-report saves per-request cached-token counts
# (evidence contract §7.5: per-request records incl. failures/truncation).
{
  echo "+ python3 -m sglang.benchmark.serving --backend sglang --host $HOST --port $PORT --dataset-name generated-shared-prefix --gsp-num-groups 8 --gsp-prompts-per-group 8 --gsp-system-prompt-len 7782 --gsp-question-len 410 --gsp-output-len 64 --num-prompts 64 --max-concurrency 15 --warmup-requests 15 ${FLUSH_ARGS[*]:-} --output-details --cache-report --output-file $OUT/8k_${TAG}.json"
  python3 -m sglang.benchmark.serving --backend sglang \
    --host "$HOST" --port "$PORT" --dataset-name generated-shared-prefix \
    --gsp-num-groups 8 --gsp-prompts-per-group 8 \
    --gsp-system-prompt-len 7782 --gsp-question-len 410 --gsp-output-len 64 \
    --num-prompts 64 --max-concurrency 15 --warmup-requests 15 \
    "${FLUSH_ARGS[@]}" --output-details --cache-report \
    --output-file "$OUT/8k_${TAG}.json"
} 2>&1 | tee "$OUT/8k_${TAG}.log"
fi

if [[ " $BENCH_GROUPS " == *" long "* ]]; then
# Long-context group: 120K system prompt, same question/output, c4.
{
  echo "+ python3 -m sglang.benchmark.serving --backend sglang --host $HOST --port $PORT --dataset-name generated-shared-prefix --gsp-num-groups 1 --gsp-prompts-per-group 8 --gsp-system-prompt-len 120000 --gsp-question-len 410 --gsp-output-len 64 --num-prompts 8 --max-concurrency 4 --warmup-requests 2 ${FLUSH_ARGS[*]:-} --output-details --cache-report --output-file $OUT/long_${TAG}.json"
  python3 -m sglang.benchmark.serving --backend sglang \
    --host "$HOST" --port "$PORT" --dataset-name generated-shared-prefix \
    --gsp-num-groups 1 --gsp-prompts-per-group 8 \
    --gsp-system-prompt-len 120000 --gsp-question-len 410 --gsp-output-len 64 \
    --num-prompts 8 --max-concurrency 4 --warmup-requests 2 \
    "${FLUSH_ARGS[@]}" --output-details --cache-report \
    --output-file "$OUT/long_${TAG}.json"
} 2>&1 | tee "$OUT/long_${TAG}.log"
fi

python3 - "$OUT" "$TAG" <<'PY'
import json
import sys

out, tag = sys.argv[1], sys.argv[2]
keys = ("completed", "output_throughput", "median_tpot_ms", "mean_tpot_ms",
        "median_ttft_ms", "mean_ttft_ms")
import glob
for path in sorted(glob.glob(f"{out}/*_{tag}.json")):
    d = json.load(open(path))
    print(path.rsplit("/", 1)[-1], {k: d.get(k) for k in keys})
PY
