#!/bin/bash
# C2 stop-window run (coordinator-announced window only; GPU5 / taskset 160-175).
# Never starts/stops/signals the 0.5.22 service. Aborts if the service still
# answers /health, so it can only run in a real stop window.
set -euo pipefail

DEVICE=${DEVICE:-5}
TASKSET=${TASKSET:-160-175}
RUN_ID=${RUN_ID:-run_dev_schedmeta_20261210}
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

# Refuse to run while the production service answers /health.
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

echo "== probe (device $DEVICE) =="
timeout 120 /opt/conda/bin/python /root/kda/scripts/kda.py probe --platform metax \
  --device "$DEVICE" --output "runs/$RUN_ID/environment.json" || \
  echo "probe failed; continuing (recorded as unavailable)"

echo "== sched_meta_ab (DEVICE=$DEVICE TASKSET=$TASKSET) =="
CUDA_VISIBLE_DEVICES=$DEVICE timeout 2400 taskset -c "$TASKSET" \
  /opt/conda/bin/python -u src/sched_meta_ab.py \
  --stage all --k 40 --replays 20 --groups 6 --sweep-groups 3 \
  --tag "$RUN_ID" --out "runs/$RUN_ID/sched_meta.json" \
  2>&1 | tee "runs/$RUN_ID/stdout.log"

echo "== done: runs/$RUN_ID/sched_meta.json =="
