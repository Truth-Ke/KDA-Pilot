#!/bin/bash
# Sync this task to the C550 host and run one KDA stage.
# Stop-window only: the coordinator announces DEVICE/TASKSET and has stopped
# the 0.5.22 service. Never start/stop/signal the service from here.
# Usage: TASKSET=160-175 bash scripts/remote_kda.sh build|validate|benchmark run_001
set -euo pipefail

STAGE=${1:?usage: remote_kda.sh <build|validate|benchmark> <run_id>}
RUN_ID=${2:?usage: remote_kda.sh <stage> <run_id>}
TASK="$(basename "$PWD")"
DEVICE=${DEVICE:-2}                # task.yaml: CUDA_VISIBLE_DEVICES=2
TASKSET=${TASKSET:?set TASKSET to the coordinator-announced core range}
if [ "$DEVICE" != "2" ]; then
  echo "remote_kda.sh: this session owns GPU2 only (DEVICE=2); refusing DEVICE=$DEVICE" >&2
  exit 2
fi
REMOTE=root@10.140.158.130
REMOTE_DIR="/root/kda-tasks/$TASK"
SSH_KEY=/home/tk/.ssh/id_rsa_metax
# 2026-12-11: new container; the SSH port is 49152.
SSH_PORT=${SSH_PORT:-49152}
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

REMOTE_CMD="cd '$REMOTE_DIR' && bash scripts/mem_snapshot.sh && DEVICE='$DEVICE' bash scripts/gpu_guard.sh && \
export PATH=/opt/conda/bin:/opt/maca-3.10.0/bin:/opt/maca-3.10.0/tools/cu-bridge/bin:\$PATH \
  MACA_PATH=/opt/maca-3.10.0 \
  CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge \
  CUDA_PATH=/opt/maca-3.10.0/tools/cu-bridge \
  CUDA_HOME=/opt/maca-3.10.0/tools/cu-bridge \
  LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib:\${LD_LIBRARY_PATH:-} \
  PYTHONPATH=/root/metax_sglang/python:'$REMOTE_DIR' \
  SGLANG_USE_MCOPLIB=1 \
  QK_CAND_NUM_WARPS='${QK_CAND_NUM_WARPS:-}' \
  QK_CAND_QLORA_WARPS='${QK_CAND_QLORA_WARPS:-}' \
  QK_CAND_KV_BM='${QK_CAND_KV_BM:-}' \
  QK_CAND_QLORA_BM='${QK_CAND_QLORA_BM:-}' \
  QK_CAND_KV_TILE_M='${QK_CAND_KV_TILE_M:-}' \
  QK_CAND_KV_TILE_WARPS='${QK_CAND_KV_TILE_WARPS:-}' \
  QK_CAND_KV_IMPL='${QK_CAND_KV_IMPL:-triton}' \
  QK_CAND_ALLOWED_M_KV='${QK_CAND_ALLOWED_M_KV:-}' \
  QK_CAND_ALLOWED_M_QLORA='${QK_CAND_ALLOWED_M_QLORA:-}' \
  QK_CAND_FUSE_Q='${QK_CAND_FUSE_Q:-1}' \
  KDA=/root/kda DEVICE='$DEVICE' RUN_ID='$RUN_ID' \
  CANDIDATE_ID='${CANDIDATE_ID:-candidate_000}' && \
/opt/conda/bin/python /root/kda/scripts/kda.py run \
  --platform metax --stage '$STAGE' --device '$DEVICE' \
  --log-dir '$LOG' --timeout 3600 $EXTRA \
  -- ${STAGE_PREFIX}bash scripts/$STAGE.sh '$RUN_ID'"

echo "== remote $STAGE $RUN_ID =="
"${SSH[@]}" "$REMOTE" "$REMOTE_CMD"
