#!/bin/bash
# Validate stage: independent FP32 reference, negatives, invariants.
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
assert doc.get("pass") is True, "correctness did not pass"
print("VALIDATE OK", run_id, "pass", doc["pass"],
      "baseline_golden", doc.get("baseline_golden_pass"))
PY
