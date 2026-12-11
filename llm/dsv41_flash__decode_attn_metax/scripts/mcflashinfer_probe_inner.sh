#!/bin/bash
# Gate 0 evidence: arch and McFlashInfer primitive probes on GPU3.
# Writes logs to runs/mcflashinfer_gate0/. CPU/trivial-GPU only.
set -uo pipefail
P=runs/mcflashinfer_gate0
mkdir -p "$P"
CUCC=$CUCC_PATH/bin/cucc
CC="--maca-path=$MACA_PATH -O2"

{
  echo "== device props"
  python3 -c "import torch; p=torch.cuda.get_device_properties(0); print(p); print('gcnArchName', p.gcnArchName)"
  echo "== smem per SM/block"
  python3 -c "import torch; p=torch.cuda.get_device_properties(0); print('shared_per_block', p.shared_memory_per_block, 'shared_per_sm', p.shared_memory_per_multiprocessor)"
} > "$P/device.log" 2>&1

for arch in default xcore1000 xcore1500; do
  out="$P/arch_${arch}"
  log="$P/arch_${arch}.log"
  if [ "$arch" = default ]; then FLAGS=""; else FLAGS="--offload-arch=$arch"; fi
  {
    echo "== compile $arch"
    $CUCC $CC $FLAGS src/arch_probe.cu -lmcruntime -o "$out" 2>&1 && echo "compile_ok"
    echo "== run $arch"
    "$out" 2>&1 || echo "run_fail"
  } > "$log" 2>&1
done

# multi-arch image: which image does the loader pick?
{
  echo "== compile multi (1000+1500)"
  $CUCC $CC --offload-arch=xcore1000 --offload-arch=xcore1500 src/arch_probe.cu -lmcruntime -o "$P/arch_multi" 2>&1 && echo compile_ok
  echo "== run multi"
  "$P/arch_multi" 2>&1 || echo run_fail
} > "$P/arch_multi.log" 2>&1

# LDS_TRANS probe (expected to be rejected for 1004/1000)
for arch in default xcore1000 xcore1500; do
  if [ "$arch" = default ]; then FLAGS=""; else FLAGS="--offload-arch=$arch"; fi
  {
    echo "== compile trans $arch"
    $CUCC $CC $FLAGS src/primitive_probe.cu -lmcruntime -o "$P/trans_${arch}" 2>&1 && echo compile_ok
    echo "== run trans $arch"
    "$P/trans_${arch}" 2>&1 || echo run_fail
  } > "$P/trans_${arch}.log" 2>&1
done

# BSM probe
for arch in default xcore1000; do
  if [ "$arch" = default ]; then FLAGS=""; else FLAGS="--offload-arch=$arch"; fi
  {
    echo "== compile bsm $arch"
    $CUCC $CC $FLAGS src/primitive_probe_bsm.cu -lmcruntime -o "$P/bsm_${arch}" 2>&1 && echo compile_ok
    echo "== run bsm $arch"
    "$P/bsm_${arch}" 2>&1 || echo run_fail
  } > "$P/bsm_${arch}.log" 2>&1
done

ls -l "$P" | sed -n '1,30p'
