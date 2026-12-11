#!/bin/bash
# Sync this task to the C550 host and run one KDA stage.
# Usage: bash scripts/remote_kda.sh build|validate|benchmark run_001
set -euo pipefail

STAGE=${1:?usage: remote_kda.sh <build|validate|benchmark> <run_id>}
RUN_ID=${2:?usage: remote_kda.sh <stage> <run_id>}
TASK="$(basename "$PWD")"
DEVICE=${DEVICE:-3}
TASKSET=${TASKSET:-144-159}
REMOTE=root@10.140.158.130
REMOTE_DIR="/root/kda-tasks/$TASK"
SSH_KEY=/home/tk/.ssh/id_rsa_metax
# The pre-restart container port is dead (2026-12-11 restart). The new
# container is port 49152 (key unchanged); run GPU stages only in a
# coordinator-announced window.
SSH_PORT=${KDA_SSH_PORT:-49152}
SSH=(ssh -i "$SSH_KEY" -p "$SSH_PORT" -o StrictHostKeyChecking=no)

echo "== sync $TASK -> $REMOTE_DIR =="
tar --exclude=runs --exclude=.git --exclude='__pycache__' --exclude='*.pyc' \
    -czf - -C "$PWD" . \
  | "${SSH[@]}" "$REMOTE" "mkdir -p '$REMOTE_DIR' && tar -xzf - -C '$REMOTE_DIR'"

case "$STAGE" in
  build)
    LOG="runs/$RUN_ID/build"
    EXTRA="--expect-json runs/$RUN_ID/build/manifest.json \
      --artifact runs/$RUN_ID/build/source.sha256 \
      --artifact runs/$RUN_ID/build/binary.sha256 \
      --artifact runs/$RUN_ID/build/runner"
    STAGE_PREFIX=""
    ;;
  validate)
    LOG="runs/$RUN_ID/validate"
    EXTRA="--expect-json runs/$RUN_ID/correctness.json"
    STAGE_PREFIX=""
    ;;
  benchmark)
    LOG="runs/$RUN_ID/benchmark_log"
    EXTRA="--expect-json runs/$RUN_ID/benchmark.json --check-benchmark --window-floor-ms 2.0"
    STAGE_PREFIX="taskset -c $TASKSET "
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 2
    ;;
esac

REMOTE_CMD="cd '$REMOTE_DIR' && \
export PATH=/opt/conda/bin:\$PATH \
  MACA_PATH=/opt/maca-3.10.0 \
  CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge \
  LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib \
  PYTHONPATH=/root/metax_sglang/python/sglang/kernels/aot/python:/root/metax_sglang/python:'$REMOTE_DIR' \
  KDA=/root/kda DEVICE='$DEVICE' RUN_ID='$RUN_ID' \
  CANDIDATE_ID='${CANDIDATE_ID:-candidate_000}' && \
/opt/conda/bin/python /root/kda/scripts/kda.py run \
  --platform metax --stage '$STAGE' --device '$DEVICE' \
  --log-dir '$LOG' --timeout 1800 $EXTRA \
  -- ${STAGE_PREFIX}bash scripts/$STAGE.sh '$RUN_ID'"

echo "== remote $STAGE $RUN_ID =="
"${SSH[@]}" "$REMOTE" "$REMOTE_CMD"
