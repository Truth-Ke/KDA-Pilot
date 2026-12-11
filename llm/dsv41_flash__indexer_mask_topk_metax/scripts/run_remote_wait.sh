#!/bin/bash
# Sync the task, then on the GPU host wait for the binding preflight to pass
# (mx-smi shows GPU4 free + our cooperative lock is free) and immediately run
# one python module under the same lock.  This closes the race between a
# separate preflight and the workload start when another tenant cycles short
# processes on GPU4.  NEVER starts/stops/signals the service.
# Usage: bash scripts/run_remote_wait.sh <module> [args...]
set -euo pipefail
MODULE=${1:?usage: run_remote_wait.sh <module> [args...]}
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

REMOTE_CMD="cd '$REMOTE_DIR' && mkdir -p runs/${RUN_ID:-run_dev_stopwindow} && \
export PATH=/opt/conda/bin:\$PATH \
  MACA_PATH=/opt/maca-3.10.0 \
  CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge \
  LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib \
  PYTHONPATH=/root/metax_sglang/python:'$REMOTE_DIR' \
  CUDA_VISIBLE_DEVICES=$DEVICE MACA_VISIBLE_DEVICES=$DEVICE KDA_DEVICE=$DEVICE && \
ok=0; for i in \$(seq 1 60); do \
  if DEVICE=$DEVICE bash scripts/gpu_preflight.sh; then ok=1; break; fi; \
  sleep 8; \
done; \
if [ \"\$ok\" != 1 ]; then echo WAIT_TIMEOUT; exit 3; fi; \
flock -n -E 3 /tmp/kda_gpu4.lock taskset -c $TASKSET /opt/conda/bin/python -m '$MODULE' $*"

echo "== remote(waited) $MODULE (GPU$DEVICE, taskset $TASKSET) =="
"${SSH[@]}" "$REMOTE" "$REMOTE_CMD"
