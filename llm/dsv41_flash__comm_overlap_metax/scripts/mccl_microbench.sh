#!/bin/bash
# MCCL all-reduce microbenchmark for decode-sized messages (bf16, TP8).
#
# Runs the MACA SDK nccl-tests-style all_reduce_perf over 8 ranks.  This needs
# all 8 GPUs and must run ONLY in a coordinator-announced stop window, with the
# 0.5.22 service already stopped by the coordinator (this script never touches
# the service).  It is a development measurement: run_dev* only.
#
# Usage:
#   bash scripts/mccl_microbench.sh /tmp/comm-bench/base
#   bash scripts/mccl_microbench.sh /tmp/comm-bench/ll --env MCCL_PROTO=LL
#   bash scripts/mccl_microbench.sh /tmp/comm-bench/g8 --gpus 8 --taskset 176-191
#
# Sizes cover the real decode all-reduce payloads:
#   bs 1..15 x hidden 5120 x 2B = 10 KiB .. 150 KiB; sweep 8 KiB .. 1 MiB.
set -euo pipefail

OUT=${1:?usage: mccl_microbench.sh <outdir> [--env K=V]... [--gpus N] [--taskset RANGE] [--tag NAME]}
shift || true

MACA_PATH=${MACA_PATH:-/opt/maca-3.10.0}
BIN="$MACA_PATH/samples/mccl_tests/perf/mccl_perf/all_reduce_perf"
GPUS=8
TASKSET=""
TAG="mccl"
ENVS=()
GRAPH=0
MIN_BYTES=8192
MAX_BYTES=1048576
STEP_BYTES=0
ITERS=50
WARMUP=10
CHECK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) ENVS+=("$2"); shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --taskset) TASKSET=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --graph) GRAPH=$2; shift 2 ;;
    --min-bytes) MIN_BYTES=$2; shift 2 ;;
    --max-bytes) MAX_BYTES=$2; shift 2 ;;
    --step-bytes) STEP_BYTES=$2; shift 2 ;;
    --iters) ITERS=$2; shift 2 ;;
    --warmup) WARMUP=$2; shift 2 ;;
    --check) CHECK=$2; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN" ] || { echo "missing $BIN" >&2; exit 3; }
mkdir -p "$OUT"
LOG="$OUT/${TAG}.log"

export MACA_PATH
export LD_LIBRARY_PATH="$MACA_PATH/ompi/lib:$MACA_PATH/lib:$MACA_PATH/tools/cu-bridge/lib:$MACA_PATH/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$MACA_PATH/bin:$PATH"

# Match the deployed service's MCCL settings.
export MCCL_IB_DISABLE=${MCCL_IB_DISABLE:-1}
export MCCL_PCIE_BUFFER_MODE=${MCCL_PCIE_BUFFER_MODE:-0}

# Candidate env bundle last so it can override the service defaults.
for kv in ${ENVS[@]+"${ENVS[@]}"}; do
  export "$kv"
done

GRAPH_ARGS=()
if [[ "$GRAPH" != "0" ]]; then
  GRAPH_ARGS=(-G "$GRAPH")
fi

PREFIX=()
if [[ -n "$TASKSET" ]]; then
  PREFIX=(taskset -c "$TASKSET")
fi

STEP_ARGS=(-f 2)
if [[ "$STEP_BYTES" != "0" ]]; then
  STEP_ARGS=(-i "$STEP_BYTES")
fi

CMD=("${PREFIX[@]}" "$MACA_PATH/ompi/bin/mpirun" -np "$GPUS" --allow-run-as-root \
  -mca pml ^ucx -mca osc ^ucx -mca btl ^openib \
  "$BIN" -b "$MIN_BYTES" -e "$MAX_BYTES" "${STEP_ARGS[@]}" -d bfloat16 -n "$ITERS" -w "$WARMUP" -c "$CHECK" \
  ${GRAPH_ARGS[@]+"${GRAPH_ARGS[@]}"})

echo "== $TAG env: $(env | grep -E '^MCCL_' | sort | tr '\n' ' ')" | tee "$LOG"
printf 'CMD:'; printf ' %q' "${CMD[@]}" | tee -a "$LOG"; echo | tee -a "$LOG"
"${CMD[@]}" 2>&1 | tee -a "$LOG"
echo "== wrote $LOG"
