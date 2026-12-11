#!/bin/bash
# Union-KV Triton prototype vs deployed flash_mla (GPU5 / taskset 160-175).
# Never starts/stops/signals the 0.5.22 service. Aborts if /health answers.
set -euo pipefail

DEVICE=${DEVICE:-5}
TASKSET=${TASKSET:-160-175}
RUN_ID=${RUN_ID:-triton_proto}
TASK_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$TASK_DIR"
mkdir -p "runs/$RUN_ID"

export PATH=/opt/conda/bin:$PATH
export MACA_PATH=/opt/maca-3.10.0
export CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge
export CUDA_PATH=$CUCC_PATH
export CUDA_HOME=$CUDA_PATH
export LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib
export PYTHONPATH=/root/metax_sglang/python
export SGLANG_USE_MCOPLIB=1

if /opt/conda/bin/python - <<'PY'
import sys, urllib.request
try:
    urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=2)
    sys.exit(0)
except Exception:
    sys.exit(1)
PY
then
  echo "ABORT: service still answers /health; not a stop window" >&2
  exit 9
fi

echo "== triton_sparse_mla prototype (DEVICE=$DEVICE TASKSET=$TASKSET) =="
CUDA_VISIBLE_DEVICES=$DEVICE timeout 2400 taskset -c "$TASKSET" \
  /opt/conda/bin/python -u src/triton_sparse_mla.py "runs/$RUN_ID/ab.json" \
  2>&1 | tee "runs/$RUN_ID/stdout.log"
