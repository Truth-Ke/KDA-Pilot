#!/bin/bash
# One-sync stop-window sequence: check + production bench + full shape sweep.
# Service must already be stopped by the coordinator. GPU4, taskset 144-159.
# Sweep: decode graph buckets (rows = 4*bs for bs in the served bucket list)
# at 8K lens, plus lens boundary cases; prefill chunks and the draft model are
# out of scope for these decode-only kernels (dispatch guard in docs/results).
set -euo pipefail
TASK="$(basename "$PWD")"
DEVICE=${DEVICE:-4}
TASKSET=${TASKSET:-144-159}
REMOTE=root@10.140.158.130
REMOTE_DIR="/root/kda-tasks/$TASK"
SSH_KEY=/home/tk/.ssh/id_rsa_metax
SSH=(ssh -i "$SSH_KEY" -p 49152 -o StrictHostKeyChecking=no)

echo "== sync $TASK =="
tar --exclude=runs --exclude=.git --exclude='__pycache__' --exclude='*.pyc' \
    -czf - -C "$PWD" . \
  | "${SSH[@]}" "$REMOTE" "mkdir -p '$REMOTE_DIR' && tar -xzf - -C '$REMOTE_DIR'"

REMOTE_ENV="export PATH=/opt/conda/bin:\$PATH \
  MACA_PATH=/opt/maca-3.10.0 \
  CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge \
  LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib \
  PYTHONPATH=/root/metax_sglang/python:'$REMOTE_DIR' \
  CUDA_VISIBLE_DEVICES=$DEVICE MACA_VISIBLE_DEVICES=$DEVICE KDA_DEVICE=$DEVICE"

REMOTE_SCRIPT="cd '$REMOTE_DIR'; mkdir -p runs/run_dev_stopwindow; $REMOTE_ENV; \
  run() { taskset -c $TASKSET /opt/conda/bin/python -m src.bench_chain \"\$@\"; }; \
  run --mode check --out runs/run_dev_stopwindow/check.json; \
  run --mode bench --out runs/run_dev_stopwindow/bench_rows60_lens8192.json --rows 60 --lens 8192; \
  for r in 4 8 12 16 20 24 28 32 40 48 56; do \
    run --mode bench --out runs/run_dev_stopwindow/bench_rows\${r}_lens8192.json --rows \$r --lens 8192; done; \
  for lc in 512 4096 16376 16384 65536 131072; do \
    run --mode bench --out runs/run_dev_stopwindow/bench_rows60_lens\${lc}.json --rows 60 --lens \$lc; done; \
  echo MATRIX_DONE"

echo "== remote matrix (GPU$DEVICE, taskset $TASKSET) =="
"${SSH[@]}" "$REMOTE" "$REMOTE_SCRIPT"
