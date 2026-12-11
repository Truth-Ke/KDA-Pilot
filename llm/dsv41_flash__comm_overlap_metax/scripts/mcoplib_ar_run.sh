#!/usr/bin/env bash
# kda-comm: measure the installed mcoplib official allreduce at the serving
# payload (153,600 B), against the same-day MCCL control.
#
# Requires a coordinator-announced dedicated TP8 slot. Refuses to run without
# --i-have-slot. Never start/stop/signal the 0.5.22 service.
#
#   bash scripts/mcoplib_ar_run.sh --i-have-slot
#
# Runs, in order:
#   1. MCCL control, 153,600 B, graph depth 10 (mccl_microbench.sh)
#   2. mcoplib custom allreduce with the as-deployed PCIe selection
#      (full_nvlink=0): init succeeds, the op is called, no kernel is expected
#   3. mcoplib custom allreduce forced full_nvlink=1: stock 1stage kernel
#      (128 B barrier floor + 153,600 B), graph depth 10. The vendor barrier
#      uses volatile flags with no system fence; our SDK-header port of the
#      same barrier deadlocked on this host, so this step is timeout-guarded.
#
# Logs: runs/run_dev_mccl/mcoplib_ar/*.log

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
HAVE_SLOT=0
TIMEOUT=${TIMEOUT:-180}
for a in "$@"; do
  case "$a" in --i-have-slot) HAVE_SLOT=1 ;; esac
done
if (( HAVE_SLOT != 1 )); then
  cat >&2 <<'EOF'
refusing to run: this needs all 8 GPUs (8-rank collective).
Re-run with --i-have-slot only after the coordinator announces a dedicated
TP8 slot for this task.
EOF
  exit 64
fi

OUT=runs/run_dev_mccl/mcoplib_ar
mkdir -p "$OUT"
export MACA_PATH=${MACA_PATH:-/opt/maca-3.10.0}
export PATH=/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=$MACA_PATH/ompi/lib:$MACA_PATH/lib:$MACA_PATH/tools/cu-bridge/lib:$MACA_PATH/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}

echo "=== mx-smi snapshot (all 8 GPUs must be idle; slot holder verifies)"
mx-smi 2>/dev/null | head -70 || true

run_group() { # tag timeout cmd...
  local tag=$1 tmo=$2
  shift 2
  local log="$OUT/$tag.log"
  echo "== $tag"
  setsid taskset -c 176-191 "$@" >"$log" 2>&1 &
  local pid=$!
  local waited=0
  while kill -0 "$pid" 2>/dev/null; do
    if (( waited >= tmo )); then
      echo "!! TIMEOUT $tag after ${tmo}s; killing process group $pid"
      kill -TERM -- "-$pid" 2>/dev/null || true
      sleep 3
      kill -KILL -- "-$pid" 2>/dev/null || true
      break
    fi
    sleep 2
    waited=$((waited + 2))
  done
  wait "$pid" 2>/dev/null || true
  echo "-- tail $log"
  tail -6 "$log" 2>/dev/null || true
}

# 1) Same-day MCCL control at the serving payload.
run_group mccl_control 300 bash scripts/mccl_microbench.sh "$OUT/mccl_control" \
  --tag mccl_control --taskset 176-191 --graph 10 \
  --min-bytes 153600 --max-bytes 153600

# 2) As-deployed selection (full_nvlink=0): expects NO kernel launched.
run_group stock_nvlink0 120 mpirun -np 8 --allow-run-as-root \
  python3 scripts/mcoplib_ar_probe.py --i-have-slot --full-nvlink 0 \
  --sizes 153600 --iters 5 --warmup 1 --no-graph

# 3) Forced full_nvlink=1: stock 1stage kernel; may deadlock in the barrier.
run_group stock_nvlink1 180 mpirun -np 8 --allow-run-as-root \
  python3 scripts/mcoplib_ar_probe.py --i-have-slot --full-nvlink 1 \
  --sizes 128,153600 --iters 20 --warmup 5 --graph-iters 10

echo "logs in $OUT"
