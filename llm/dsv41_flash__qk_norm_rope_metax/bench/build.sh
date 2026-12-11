#!/bin/bash
# Build stage: Triton JIT, so pin the source set and the measured runner.
set -euo pipefail
RUN_ID=${1:?usage: build.sh <run_id>}
source scripts/kda_guard.sh
require_kda_stage build "$RUN_ID"
B="runs/$RUN_ID/build"
mkdir -p "$B"
[ -f "runs/$RUN_ID/candidate.txt" ] || \
  echo "${CANDIDATE_ID:-candidate_000} grid=token_head,warps=4" > "runs/$RUN_ID/candidate.txt"

python3 - "$RUN_ID" "$B" <<'PY'
import hashlib
import json
import os
import shutil
import subprocess
import sys

run_id, b = sys.argv[1], sys.argv[2]
cand, variant = open(f"runs/{run_id}/candidate.txt").read().split()
srcs = [
    "src/candidate.py",
    "eval/cases.py",
    "eval/reference.py",
    "eval/deployed.py",
    "eval/validate.py",
    "eval/benchmark.py",
    "scripts/runner.py",
    "scripts/trace_report.py",
    "csrc/kv_norm_rope_store.cu",
    "csrc/kv_cxx.py",
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

lines = [f"{sha(p)}  {p}" for p in srcs]
open(os.path.join(b, "source.sha256"), "w").write("\n".join(lines) + "\n")
source_sha = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
shutil.copyfile("scripts/runner.py", os.path.join(b, "runner"))
os.chmod(os.path.join(b, "runner"), 0o755)
binary_sha = sha(os.path.join(b, "runner"))
open(os.path.join(b, "binary.sha256"), "w").write(binary_sha + "\n")

import torch
import triton

try:
    maca = os.environ.get("MACA_PATH", "/opt/maca")
    version = subprocess.run(
        [f"{maca}/bin/mx-smi", "--show-version"],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()[-1]
except Exception:
    version = "unknown"

p = torch.cuda.get_device_properties(0)
manifest = {
    "run_id": run_id,
    "candidate_id": cand,
    "variant": variant,
    "source_sha256": source_sha,
    "binary_sha256": binary_sha,
    "build_command": (
        "Triton JIT + csrc/kv_norm_rope_store.cu (torch cpp_extension); "
        "scripts/build.sh pins sources + runner"
        if os.environ.get("QK_CAND_KV_IMPL", "triton") != "triton"
        else "Triton JIT; scripts/build.sh pins sources + runner"),
    "compiler": f"triton {triton.__version__}",
    "sdk_version": version,
    "device": {
        "visibility": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "pci_bus_id": str(getattr(p, "pci_bus_id", "")) or "unknown",
        "name": p.name,
        "multi_processor_count": p.multi_processor_count,
    },
    "torch": torch.__version__,
}
json.dump(manifest, open(os.path.join(b, "manifest.json"), "w"), indent=2)
print("source_sha256", source_sha)
print("binary_sha256", binary_sha)
PY
if [ "${QK_CAND_KV_IMPL:-triton}" != "triton" ]; then
  python3 -c "from csrc.kv_cxx import load; load(); print('cxx kv extension ready')"
fi
echo "BUILD OK $RUN_ID"
