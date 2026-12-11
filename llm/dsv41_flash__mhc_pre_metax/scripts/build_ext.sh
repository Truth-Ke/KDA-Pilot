#!/bin/bash
# Build the task-workspace bitwise epilogue shared library with cucc.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/build/mhc_ext"
mkdir -p "$OUT"
CUCC=${CUCC_PATH:-/opt/maca-3.10.0/tools/cu-bridge}/bin/cucc
MACA=${MACA_PATH:-/opt/maca-3.10.0}
export CUDA_PATH=${CUDA_PATH:-/opt/maca-3.10.0/tools/cu-bridge}
export CUDA_HOME=${CUDA_HOME:-$CUDA_PATH}
"$CUCC" -x maca "$ROOT/src/mhc_pre_epilogue.cu" \
  -o "$OUT/mhc_pre_epilogue.so" \
  --maca-path="$MACA" -lmcruntime -shared -Xcompiler -fPIC -O3
echo "BUILT $OUT/mhc_pre_epilogue.so"
ls -la "$OUT"
