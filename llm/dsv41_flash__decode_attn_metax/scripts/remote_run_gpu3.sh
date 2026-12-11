#!/bin/bash
# GPU3-only remote runner for the McFlashInfer feasibility Gate 0.
# Enforces: mx-smi shows GPU3 with no process and 0% util before every run.
# Never starts/stops/signals the 0.5.22 service.
# Usage (on remote, from the task dir): bash scripts/remote_run_gpu3.sh <cmd...>
set -euo pipefail
export PATH=/opt/conda/bin:$PATH
export MACA_PATH=/opt/maca-3.10.0
export CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge
export CUDA_PATH=/opt/maca-3.10.0/tools/cu-bridge
export CUDA_HOME=/opt/maca-3.10.0/tools/cu-bridge
export CPATH=/opt/maca-3.10.0/tools/cu-bridge/include
export LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib
export PYTHONPATH=/root/metax_sglang/python/sglang/kernels/aot/build/lib.linux-x86_64-cpython-310:/root/metax_sglang/python/sglang/kernels/aot/python:/root/metax_sglang/python:${PWD}
export CUDA_VISIBLE_DEVICES=3
export TASKSET=${TASKSET:-128-143}

SMI=$(mx-smi)
GPU3_LINE=$(echo "$SMI" | grep -E '^\| 3  ' | head -1 || true)
if [ -z "$GPU3_LINE" ]; then echo "GPU3 row missing" >&2; exit 90; fi
if ! echo "$GPU3_LINE" | grep -q '0%'; then
  echo "GPU3 busy (util != 0%): $GPU3_LINE" >&2; exit 91
fi
if ! echo "$SMI" | grep -q 'no process found'; then
  if echo "$SMI" | awk '/Process:/{f=1} f && /^\| 3 /{found=1} END{exit !found}'; then
    echo "GPU3 has a process; refusing to run" >&2; exit 92
  fi
fi
echo "GPU3 idle check PASS" >&2
exec taskset -c "$TASKSET" "$@"
