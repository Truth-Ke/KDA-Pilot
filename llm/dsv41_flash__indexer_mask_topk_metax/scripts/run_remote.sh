#!/bin/bash
# Sync this task to the C550 host and run one python module on GPU4 under the
# binding GPU-ownership gate (mx-smi preflight + cooperative flock).
# NEVER starts/stops/signals the service.
# Usage: bash scripts/run_remote.sh <module> [args...]
set -euo pipefail
MODULE=${1:?usage: run_remote.sh <module> [args...]}
shift || true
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
flock -n -E 3 /tmp/kda_gpu4.lock taskset -c $TASKSET /opt/conda/bin/python -m '$MODULE' $*"

echo "== remote $MODULE (GPU$DEVICE, taskset $TASKSET) =="
"${SSH[@]}" "$REMOTE" "$REMOTE_CMD"
