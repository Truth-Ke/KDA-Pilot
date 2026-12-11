#!/bin/bash
# Gate 3 e2e bench for mhc-pre-plain-c550 (standard GSP load, idxmask script
# reused). Runs against an ALREADY-RUNNING sglang service; never starts/stops
# it. Usage: bash scripts/gate3_bench_mhc.sh <outdir> [tag]
#   env: CACHE_FLUSH=1 cold (default) / 0 warm; GSP_GROUPS="8k bs1"; SEED=0.
#   NOTE: do not call this variable GROUPS — bash treats GROUPS as a special
#   variable (group-ID array) and silently ignores assignments to it, which
#   makes the group conditions below never match.
# The 8K GSP request length is 8192; the server token count is 8368.
set -euo pipefail
OUT=${1:?usage: gate3_bench_mhc.sh <outdir> [tag]}
TAG=${2:-run}
GSP_GROUPS=${GSP_GROUPS:-"8k bs1"}
CACHE_FLUSH=${CACHE_FLUSH:-1}
SEED=${SEED:-0}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-30000}
FLUSH_ARGS=()
[ "$CACHE_FLUSH" = "1" ] && FLUSH_ARGS+=(--flush-cache)
mkdir -p "$OUT"
export MACA_PATH=${MACA_PATH:-/opt/maca-3.10.0}
export CUCC_PATH=${CUCC_PATH:-/opt/maca-3.10.0/tools/cu-bridge}
export LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=/opt/conda/bin:$PATH
export PYTHONPATH=/root/metax_sglang/python${PYTHONPATH:+:$PYTHONPATH}

COMMON=(--backend sglang --host "$HOST" --port "$PORT" \
  --dataset-name generated-shared-prefix --seed "$SEED" \
  --temperature 0.0 --output-details --cache-report --disable-tqdm \
  --ready-check-timeout-sec 180 "${FLUSH_ARGS[@]}")

if [[ " $GSP_GROUPS " == *" 8k "* ]]; then
  rm -f "$OUT/8k_${TAG}.jsonl"
  python3 -m sglang.benchmark.serving "${COMMON[@]}" \
    --gsp-num-groups 8 --gsp-prompts-per-group 8 \
    --gsp-system-prompt-len 7782 --gsp-question-len 410 \
    --gsp-output-len 64 --num-prompts 64 --max-concurrency 15 \
    --warmup-requests 15 --output-file "$OUT/8k_${TAG}.jsonl"
fi

if [[ " $GSP_GROUPS " == *" bs1 "* ]]; then
  rm -f "$OUT/bs1_${TAG}.jsonl"
  python3 -m sglang.benchmark.serving "${COMMON[@]}" \
    --gsp-num-groups 8 --gsp-prompts-per-group 1 \
    --gsp-system-prompt-len 7782 --gsp-question-len 410 \
    --gsp-output-len 512 --num-prompts 8 --max-concurrency 1 \
    --warmup-requests 2 --output-file "$OUT/bs1_${TAG}.jsonl"
fi

python3 - "$OUT" "$TAG" <<'PY'
import hashlib
import json
import os
import sys

out, tag = sys.argv[1], sys.argv[2]
keys = ("completed", "output_throughput", "median_tpot_ms", "mean_tpot_ms",
        "median_ttft_ms", "mean_ttft_ms")
for name in ("8k", "bs1"):
    p = os.path.join(out, f"{name}_{tag}.jsonl")
    if not os.path.exists(p):
        continue
    lines = [l for l in open(p) if l.strip()]
    if not lines:
        continue
    d = json.loads(lines[-1])
    texts = d.get("generated_texts", [])
    hashes = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    with open(p + ".hashes.json", "w") as f:
        json.dump({"tag": tag, "n": len(texts), "hashes": hashes,
                   "input_lens": d.get("input_lens"),
                   "output_lens": d.get("output_lens")}, f, indent=2)
    print(name, tag, {k: d.get(k) for k in keys}, "n_texts", len(texts))
PY
