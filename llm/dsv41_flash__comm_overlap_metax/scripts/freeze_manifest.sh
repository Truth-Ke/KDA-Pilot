#!/usr/bin/env bash
# Freeze manifest for Gate 3 (policy §7.1). Read-only.
#
# Records the compared objects for one window: sglang commit/cleanliness, start
# script sha256, candidate patch sha256, image/library versions, model config
# and the benchmark client. It never starts/stops/signals the service.
#
# Usage: bash scripts/freeze_manifest.sh [outdir]
#   default outdir: runs/gate3/freeze
set -u
OUT=${1:-runs/gate3/freeze}
mkdir -p "$OUT"
LOG="$OUT/freeze.txt"
{
  echo "== freeze manifest $(date -Is)"
  echo "-- uname"; uname -a
  echo "-- os-release"; (head -6 /etc/os-release 2>/dev/null || true)
  echo "-- container pid1"; (tr '\0' ' ' < /proc/1/cmdline 2>/dev/null; echo)
  echo "-- start script sha256"; sha256sum /root/metax_sglang_start_0522.sh 2>/dev/null || echo "missing"
  echo "-- source-tree copy sha256 (unpatched; record only)"; sha256sum /root/metax_sglang/start_0522.sh 2>/dev/null || echo "missing"
  echo "-- sglang tree HEAD"; git -C /root/metax_sglang rev-parse HEAD 2>/dev/null || echo "not a git repo"
  echo "-- sglang tree status (porcelain)"; git -C /root/metax_sglang status --porcelain 2>/dev/null | head -30
  echo "-- sglang version"; python3 -c "import sglang; print(sglang.__file__); print(getattr(sglang,'__version__','?'))" 2>/dev/null || echo "sglang import failed"
  echo "-- torch version"; python3 -c "import torch; print(torch.__version__)" 2>/dev/null || echo "torch import failed"
  echo "-- mcoplib dist-info"; ls -d /opt/conda/lib/python3.10/site-packages/mcoplib-*.dist-info 2>/dev/null || echo "missing"
  echo "-- mcoplib (pip show)"; pip show mcoplib 2>/dev/null | head -5 || true
  echo "-- mccl version strings"; (strings /opt/maca-3.10.0/lib/libmccl.so 2>/dev/null | grep -m3 -iE "mccl.*version|version.*mccl" || true)
  echo "-- numa hardware"; numactl --hardware 2>/dev/null || echo "numactl missing"
  echo "-- cgroup memory.max"; cat /sys/fs/cgroup/memory.max 2>/dev/null || echo "missing"
  echo "-- free -g"; free -g 2>/dev/null || echo "free missing"
  echo "-- memory pressure"; cat /proc/pressure/memory 2>/dev/null || echo "missing"
  echo "-- numastat -m"; numastat -m 2>/dev/null || echo "numastat missing"
  echo "-- membind scan in our scripts (expect none)"; grep -rn "membind" scripts/ src/ 2>/dev/null | head -5 || true
  echo "-- membind scan in the start script (expect none)"; grep -n "numactl.*membind" /root/metax_sglang_start_0522.sh 2>/dev/null || echo "none"
  echo "-- candidate patch sha256"; sha256sum \
    src/c6/vllm_custom_all_reduce_c550.cuh src/c6/c550_custom_ar.cu \
    scripts/c6_pcie_ar_probe.py scripts/mcoplib_ar_probe.py \
    src/comm_dispatch.py scripts/c3_env_template.sh 2>/dev/null
  echo "-- model dir"; ls -ld /mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel 2>/dev/null || echo "missing"
  echo "-- model config subset"; python3 -c "import json; d=json.load(open('/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel/config.json')); print({k: d.get(k) for k in ('model_type','torch_dtype','max_position_embeddings','quantization_config') if k in d})" 2>/dev/null || echo "config read failed"
  echo "-- benchmark client module"; python3 -c "import sglang.benchmark.serving as s; print(s.__file__)" 2>/dev/null || echo "benchmark module not importable here"
  echo "-- benchmark help snapshot"; python3 -m sglang.benchmark.serving --help 2>&1 | sed -n '1,60p'
} 2>&1 | tee "$LOG"
echo "wrote $LOG"
