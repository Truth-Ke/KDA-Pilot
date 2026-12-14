#!/usr/bin/env bash
# Run a task-local python probe on physical GPU7 only (container 49477).
# Read-only service discipline: never starts/stops/signals the service.
#   bash scripts/run_gpu7.sh scripts/gate1_step0_probe.py
set -euo pipefail

GPU=${KDA_GPU_ID:-7}
CPUS=${KDA_GPUSET:-96-111,224-239}
MACA=/opt/maca-3.10.0

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <python-script> [args...]" >&2
  exit 2
fi

# Refuse if GPU7 has a process (fresh precheck; other cards are irrelevant).
CHECK=$(mx-smi -i "$GPU" 2>&1)
if ! printf '%s\n' "$CHECK" | grep -q "no process found"; then
  echo "refusing: GPU$GPU is not idle" >&2
  printf '%s\n' "$CHECK" | tail -20 >&2
  exit 4
fi

export MACA_PATH="$MACA"
export CUDA_VISIBLE_DEVICES="$GPU"
export MACA_VISIBLE_DEVICES="$GPU"
export LD_LIBRARY_PATH="$MACA/ompi/lib:$MACA/lib:$MACA/tools/cu-bridge/lib:$MACA/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/root/metax_sglang/python${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS="${TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS:-0}"

echo "== GPU$GPU precheck: idle; pci=$(mx-smi -i "$GPU" 2>&1 | grep -o '0000:[0-9a-f]*:[0-9a-f]*\.[0-9]' | head -1) cpus=$CPUS" >&2
exec taskset -c "$CPUS" /opt/conda/bin/python "$@"
