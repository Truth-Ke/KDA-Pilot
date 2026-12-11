#!/bin/bash
# MCCL knob matrix for the failing 153,600 B decode AllReduce (C550 TP8).
#
# PREPARED FOR A COORDINATOR-ANNOUNCED DEDICATED TP8 SLOT. This script refuses
# to run without --i-have-slot, so it can never collide with other GPU users
# while the coordinator has the microbench on hold. It never starts, stops or
# signals the 0.5.22 service, and it does not touch vendor binaries.
#
# Usage:
#   bash scripts/mccl_knob_matrix.sh --i-have-slot [options]
#
# Options:
#   --only TAG        run a single variant by tag
#   --size BYTES      message size (default 153600)
#   --graph N         CUDA-graph replay depth passed to all_reduce_perf (default 10)
#   --iters N         timed iterations per run (default 50)
#   --check 0|1       all_reduce_perf correctness check (default 0)
#   --timeout SEC     per-variant wall timeout, process-group kill (default 120)
#   --outdir DIR      default runs/run_dev_mccl/knob_matrix
#
# Each variant runs scripts/mccl_microbench.sh with the deployed MCCL env plus
# the variant env, then parses the row into OUTDIR/parsed/<tag>.json using the
# 8.9 us launch floor and the base variant as the operator baseline.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HAVE_SLOT=0
ONLY=""
SIZE=153600
GRAPH=10
ITERS=50
CHECK=0
TIMEOUT=120
OUTDIR="$ROOT/runs/run_dev_mccl/knob_matrix"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --i-have-slot) HAVE_SLOT=1; shift ;;
    --only) ONLY=$2; shift 2 ;;
    --size) SIZE=$2; shift 2 ;;
    --graph) GRAPH=$2; shift 2 ;;
    --iters) ITERS=$2; shift 2 ;;
    --check) CHECK=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    --outdir) OUTDIR=$2; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

if [[ "$HAVE_SLOT" -ne 1 ]]; then
  cat >&2 <<'EOF'
REFUSING TO RUN: the 8-rank MCCL microbench requires a dedicated TP8 slot.
Re-run with --i-have-slot only after the coordinator announces that all 8 GPUs
are parked for this task. (GPU2/GPU4 are currently in active use; an 8-rank
mpirun would collide.)
EOF
  exit 64
fi

mkdir -p "$OUTDIR/parsed"

# tag|env assignments (space-separated). Keep base first: it is the baseline.
VARIANTS=(
  "base|"
  "proto_simple|MCCL_PROTO=Simple"
  "ll_only|MCCL_PROTO=LL"
  "ll_buf256k|MCCL_PROTO=LL MCCL_LL_BUFFSIZE=262144"
  "ll_buf1m|MCCL_PROTO=LL MCCL_LL_BUFFSIZE=1048576"
  "ll_buf256k_p2pll|MCCL_PROTO=LL MCCL_LL_BUFFSIZE=262144 MCCL_P2P_LL_THRESHOLD=262144"
  "ll_buf256k_alloc|MCCL_PROTO=LL MCCL_LL_BUFFSIZE=262144 MCCL_ALLOC_P2P_NET_LL_BUFFERS=1"
  "ll128_force256k|MCCL_PROTO=LL128 MCCL_LL128_BUFFSIZE=262144 MCCL_LL128_FORCE_ENABLE=1"
  "file_default|MCCL_USE_FILE_TUNING=1"
  "file_default_buf256k|MCCL_USE_FILE_TUNING=1 MCCL_LL_BUFFSIZE=262144"
  "file_ll256k|MCCL_USE_FILE_TUNING=1 MCCL_TUNING_FILE=$ROOT/src/tuning/tuning_c550_tp8_ll256k.cfg MCCL_LL_BUFFSIZE=262144"
  "file_ll256k_nobuf|MCCL_USE_FILE_TUNING=1 MCCL_TUNING_FILE=$ROOT/src/tuning/tuning_c550_tp8_ll256k.cfg"
  "file_ll640k|MCCL_USE_FILE_TUNING=1 MCCL_TUNING_FILE=$ROOT/src/tuning/tuning_c550_tp8_ll640k.cfg MCCL_LL_BUFFSIZE=1048576"
  "file_ll2m|MCCL_USE_FILE_TUNING=1 MCCL_TUNING_FILE=$ROOT/src/tuning/tuning_c550_tp8_ll2m.cfg MCCL_LL_BUFFSIZE=2097152"
  "ringtp8_1|MCCL_RING_TP8_MODE=1"
  "ringtp8_2|MCCL_RING_TP8_MODE=2"
  "cacheable_p2p256k|MCCL_THRESHOLD_TO_USE_CACHEABLE_BUFFER_P2P=262144"
  "p2pch8|MCCL_P2P_NCHANNELS=8"
  "p2pch16|MCCL_P2P_NCHANNELS=16"
  "chunk64k|MCCL_CHUNK_SIZE=65536"
  "single_xfer64k|MCCL_TRANSPORT_SINGLE_TRANSFER_SIZE=65536"
  "linksync|MCCL_USE_LINK_SYNC=1"
)

run_one() {
  local tag=$1; shift
  local dir="$OUTDIR/$tag"
  local log="$dir/$tag.log"
  mkdir -p "$dir"
  echo "== $tag :: $*"
  # Own process group so a hung rank set can be killed as a unit.
  setsid bash "$ROOT/scripts/mccl_microbench.sh" "$dir" "$@" &
  local pid=$!
  local waited=0
  while kill -0 "$pid" 2>/dev/null; do
    if (( waited >= TIMEOUT )); then
      echo "!! TIMEOUT $tag after ${TIMEOUT}s; killing process group $pid"
      kill -TERM -- "-$pid" 2>/dev/null || true
      sleep 3
      kill -KILL -- "-$pid" 2>/dev/null || true
      pgrep -af all_reduce_perf || true
      break
    fi
    sleep 2
    waited=$((waited + 2))
  done
  wait "$pid" 2>/dev/null || true
  if [[ -s "$log" ]]; then
    local -a parse_args=(--log "$log" --tag "$tag" --json "$OUTDIR/parsed/$tag.json")
    if [[ -s "$OUTDIR/parsed/base.json" && "$tag" != "base" ]]; then
      parse_args+=(--baseline-json "$OUTDIR/parsed/base.json")
    fi
    python3 "$ROOT/eval/parse_mccl_bench.py" "${parse_args[@]}" || true
  else
    echo "!! no log produced for $tag"
  fi
}

for entry in "${VARIANTS[@]}"; do
  tag=${entry%%|*}
  envs=${entry#*|}
  if [[ -n "$ONLY" && "$tag" != "$ONLY" ]]; then
    continue
  fi
  args=(--tag "$tag" --taskset 176-191 --graph "$GRAPH"
        --min-bytes "$SIZE" --max-bytes "$SIZE"
        --iters "$ITERS" --warmup 10 --check "$CHECK")
  for kv in $envs; do
    args+=(--env "$kv")
  done
  run_one "$tag" "${args[@]}"
done

echo "== summary ($OUTDIR/parsed)"
python3 - "$OUTDIR/parsed" <<'PY'
import glob, json, os, sys
rows = []
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    doc = json.load(open(path))
    for r in doc.get("rows", []):
        rows.append((doc["tag"], r["size_bytes"], r["time_us"], r["util_pct"],
                     r.get("operator_speedup"), r["accept_70"], r["accept_85"]))
print(f"{'tag':>22} {'size':>9} {'us':>8} {'util%':>7} {'speedup':>8} {'70%':>5} {'85%':>5}")
for t, s, us, u, sp, a70, a85 in rows:
    print(f"{t:>22} {s:>9} {us:>8.2f} {u:>7.1f} {str(sp):>8} {str(a70):>5} {str(a85):>5}")
PY
