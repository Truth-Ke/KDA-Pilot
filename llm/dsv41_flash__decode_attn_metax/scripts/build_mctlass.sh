#!/bin/bash
# Build the pinned mcFlashMLA extension in-place (compile only; no GPU needed).
# The deployed wheel is NOT touched: output stays under mctlass-src/.
set -euo pipefail
TASK_DIR=$(cd "$(dirname "$0")/.." && pwd)
SRC=${SRC:-$TASK_DIR/mctlass-src/mcFlashMLA}
cd "$SRC"

export PATH=/opt/conda/bin:$PATH
export MACA_PATH=/opt/maca-3.10.0
export CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge
export CUDA_PATH=$CUCC_PATH
export CUDA_HOME=$CUDA_PATH
export LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib
export MAX_JOBS=${MAX_JOBS:-16}

echo "== build $(basename "$SRC") at $(date -Is) =="
/opt/conda/bin/python setup.py build_ext --inplace "$@" 2>&1 | tee build.log
echo "== done at $(date -Is) =="
