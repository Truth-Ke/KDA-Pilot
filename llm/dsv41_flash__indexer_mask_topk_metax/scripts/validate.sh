#!/bin/bash
# Validate stage: strict fp32 reference, exact int8 xq, negative/invariant checks.
set -euo pipefail
RUN_ID=${1:?usage: validate.sh <run_id>}
source scripts/kda_guard.sh
require_kda_stage validate "$RUN_ID"
B="runs/$RUN_ID/build"
[ -f "$B/source.sha256" ] || { echo "missing build evidence" >&2; exit 5; }
mkdir -p "runs/$RUN_ID/validate"

python3 eval/validate.py --candidate src/candidate.py --run-id "$RUN_ID" \
  --out "runs/$RUN_ID/correctness.json"

python3 - "$RUN_ID" <<'PY'
import hashlib
import json
import sys

run_id = sys.argv[1]
b = f"runs/{run_id}/build"
src = open(f"{b}/source.sha256").read().splitlines()
source_sha = hashlib.sha256(("\n".join(src) + "\n").encode()).hexdigest()
binary_sha = open(f"{b}/binary.sha256").read().strip()
doc = json.load(open(f"runs/{run_id}/correctness.json"))
doc["source_sha256"] = source_sha
doc["binary_sha256"] = binary_sha
json.dump(doc, open(f"runs/{run_id}/correctness.json", "w"), indent=2)

assert len(source_sha) == 64, "source_sha256 is not 64 hex chars"
assert len(binary_sha) == 64, "binary_sha256 is not 64 hex chars"
assert doc.get("pass") is True, "correctness did not pass"
dev = doc.get("device") or {}
assert str(dev.get("visibility", "")).startswith("CUDA_VISIBLE_DEVICES="), \
    "missing device visibility"
assert dev.get("pci_bus_id") is not None, "missing pci_bus_id"
for case in doc.get("cases", []):
    assert case.get("pass") is True, f"case {case.get('name')} did not pass"
    parts = (case.get("candidate") or {}).get("parts") or {}
    assert parts.get("xq", {}).get("pass") is True, "xq exact gate failed"
    assert parts.get("scale", {}).get("pass") is True, "scale tolerance failed"
print("VALIDATE OK", run_id, "pass", doc["pass"],
      "baseline_golden", doc.get("baseline_golden_pass"))
PY
