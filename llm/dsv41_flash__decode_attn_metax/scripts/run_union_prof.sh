#!/bin/bash
set -eo pipefail
TASK_DIR=$(cd "$(dirname "$0")/.." && pwd); cd "$TASK_DIR"
mkdir -p runs/mctlass_union/prof
export PATH=/opt/conda/bin:$PATH
export MACA_PATH=/opt/maca-3.10.0
export CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge
export CUDA_PATH=/opt/maca-3.10.0/tools/cu-bridge
export CUDA_HOME=/opt/maca-3.10.0/tools/cu-bridge
export LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib
if /opt/conda/bin/python - <<'PY'
import sys, urllib.request
try:
    urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=2); sys.exit(0)
except Exception:
    sys.exit(1)
PY
then echo "ABORT: service answers /health" >&2; exit 9; fi
PYTHONPATH=$TASK_DIR/mctlass-src/mcFlashMLA:/root/metax_sglang/python \
  CUDA_VISIBLE_DEVICES=5 timeout 600 taskset -c 160-175 \
  /opt/conda/bin/python -u src/profile_union.py --mode ours --splits 4 \
  2>&1 | tee runs/mctlass_union/prof/ours.log
PYTHONPATH=/root/metax_sglang/python \
  CUDA_VISIBLE_DEVICES=5 timeout 600 taskset -c 160-175 \
  /opt/conda/bin/python -u src/profile_union.py --mode deployed \
  2>&1 | tee runs/mctlass_union/prof/deployed.log
