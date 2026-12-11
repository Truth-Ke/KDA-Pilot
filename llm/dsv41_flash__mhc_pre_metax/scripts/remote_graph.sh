#!/bin/bash
# Sync this workspace (CPU-only; no runs/evidence) and run a GPU command on the
# assigned GPU with the production-like env. Never starts/stops the service.
# Usage: bash scripts/remote_graph.sh "<command line>"
set -euo pipefail

CMD=${1:?usage: remote_graph.sh "<command line>"}
TASK="$(basename "$PWD")"
DEVICE=${DEVICE:-1}
TASKSET=${TASKSET:-96-111}
REMOTE=root@10.140.158.130
REMOTE_DIR="/root/kda-tasks/$TASK"
SSH_KEY=/home/tk/.ssh/id_rsa_metax
SSH=(ssh -i "$SSH_KEY" -p 49152 -o StrictHostKeyChecking=no)

echo "== sync $TASK -> $REMOTE_DIR (CPU-only; runs/evidence excluded) =="
tar --exclude=runs --exclude=evidence --exclude=.git --exclude='__pycache__' \
    --exclude='*.pyc' -czf - -C "$PWD" . \
  | "${SSH[@]}" "$REMOTE" "mkdir -p '$REMOTE_DIR' && tar -xzf - -C '$REMOTE_DIR'"

REMOTE_CMD="cd '$REMOTE_DIR' && \
export PATH=/opt/conda/bin:\$PATH \
  MACA_PATH=/opt/maca-3.10.0 \
  CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge \
  LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib \
  PYTHONPATH=/root/metax_sglang/python/sglang/kernels/aot/python:/root/metax_sglang/python:'$REMOTE_DIR' \
  CUDA_PATH=/opt/maca-3.10.0/tools/cu-bridge \
  CUDA_HOME=/opt/maca-3.10.0/tools/cu-bridge \
  CPATH=/opt/maca-3.10.0/tools/cu-bridge/include \
  CUDA_VISIBLE_DEVICES='$DEVICE' \
  MX_ENABLE_FUSE_MHC_PRE=1 \
  SGLANG_OPT_DEEPGEMM_HC_PRENORM=1 \
  && echo '--- GPU state before ---' && /usr/bin/mx-smi | sed -n '/GPU   Persist-M/,\$p' | grep -A2 '| $DEVICE ' \
  && taskset -c '$TASKSET' bash -lc '$CMD' \
  && echo '--- GPU state after ---' && /usr/bin/mx-smi | sed -n '/GPU   Persist-M/,\$p' | grep -A2 '| $DEVICE '"

"${SSH[@]}" "$REMOTE" "$REMOTE_CMD"
