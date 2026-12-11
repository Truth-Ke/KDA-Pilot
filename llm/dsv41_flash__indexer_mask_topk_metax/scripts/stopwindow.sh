#!/bin/bash
# Stop-window development runner (GPU4, taskset 144-159).
# Syncs the workspace, runs src/bench_chain.py check|bench on the C550 host.
# NEVER starts/stops/signals the service; only used in an announced window.
# Usage: bash scripts/stopwindow.sh check|bench <out_name> [extra args...]
set -euo pipefail
MODE=${1:?usage: stopwindow.sh check|bench <out_name> [args]}
OUT_NAME=${2:?usage: stopwindow.sh check|bench <out_name> [args]}
shift 2 || true
TASK="$(basename "$PWD")"
DEVICE=${DEVICE:-4}
TASKSET=${TASKSET:-144-159}
REMOTE=root@10.140.158.130
REMOTE_DIR="/root/kda-tasks/$TASK"
SSH_KEY=/home/tk/.ssh/id_rsa_metax
SSH=(ssh -i "$SSH_KEY" -p 49152 -o StrictHostKeyChecking=no)

echo "== sync $TASK -> $REMOTE_DIR =="
tar --exclude=runs --exclude=.git --exclude='__pycache__' --exclude='*.pyc' \
    -czf - -C "$PWD" . \
  | "${SSH[@]}" "$REMOTE" "mkdir -p '$REMOTE_DIR' && tar -xzf - -C '$REMOTE_DIR'"

# Binding GPU-ownership gate: abort unless GPU4 is exclusively free.
"${SSH[@]}" "$REMOTE" "cd '$REMOTE_DIR' && DEVICE=$DEVICE bash scripts/gpu_preflight.sh"

RUN_ID=${RUN_ID:-run_dev_stopwindow}
REMOTE_CMD="cd '$REMOTE_DIR' && mkdir -p runs/$RUN_ID && \
export PATH=/opt/conda/bin:\$PATH \
  MACA_PATH=/opt/maca-3.10.0 \
  CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge \
  LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib \
  PYTHONPATH=/root/metax_sglang/python:'$REMOTE_DIR' \
  CUDA_VISIBLE_DEVICES=$DEVICE MACA_VISIBLE_DEVICES=$DEVICE KDA_DEVICE=$DEVICE && \
flock -n -E 3 /tmp/kda_gpu4.lock taskset -c $TASKSET /opt/conda/bin/python -m src.bench_chain \
  --mode '$MODE' --out 'runs/$RUN_ID/$OUT_NAME' $* "

echo "== remote $MODE $OUT_NAME (GPU$DEVICE, taskset $TASKSET) =="
"${SSH[@]}" "$REMOTE" "$REMOTE_CMD"
