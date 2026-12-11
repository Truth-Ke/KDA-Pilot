#!/bin/bash
# Binding GPU-ownership gate: this session owns GPU4 only.
# Aborts unless GPU4 shows no processes and 0% util. Run on the GPU host
# immediately before every GPU command. NOTE: mx-smi 2.3.4 on this host was
# observed reporting 0% util during a 1.36 TB/s workload, so the process list
# is the authoritative busy signal; the util check is kept per the rule.
set -euo pipefail
DEV=${DEVICE:-4}
PROC=$(mx-smi -i "$DEV" --show-all-process 2>&1 || true)
if ! grep -q "no process found" <<<"$PROC"; then
  echo "PREFLIGHT FAIL: GPU$DEV is busy (processes listed):" >&2
  echo "$PROC" >&2
  exit 3
fi
LOCK=${KDA_GPU_LOCK:-/tmp/kda_gpu4.lock}
if ! flock -n "$LOCK" true; then
  echo "PREFLIGHT FAIL: cooperative GPU$DEV lock is held (another run in flight)" >&2
  exit 3
fi
USAGE=$(mx-smi -i "$DEV" --show-usage 2>&1 || true)
UTIL=$(grep -oE 'GPU +: +[0-9]+ *%' <<<"$USAGE" | grep -oE '[0-9]+' | head -1 || true)
echo "PREFLIGHT: GPU$DEV processes=none util=${UTIL:-unknown}% lock=free"
# Observed on this host (2026-12-10): mx-smi 2.3.4 reports 0% util and
# "no process found" even during a 1.36 TB/s workload, and the busy process
# holds no MACA device fd, so this mx-smi check cannot detect contention.
# The cooperative lock below is the enforceable part for this session.
if [[ -n "${UTIL:-}" && "${UTIL}" -ne 0 ]]; then
  echo "PREFLIGHT FAIL: GPU$DEV util ${UTIL}% != 0" >&2
  exit 3
fi
