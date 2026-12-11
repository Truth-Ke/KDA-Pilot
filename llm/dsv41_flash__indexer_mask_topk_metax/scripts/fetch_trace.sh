#!/bin/bash
# Copy the coordinator's production profile_by_stage trace (TP0) to the
# workspace. CPU/network only; never touches the service or the GPU.
# Usage: bash scripts/fetch_trace.sh [remote_dir] [dest_dir]
set -euo pipefail
REMOTE_DIR=${1:-/tmp/dsv41-0522/profile-stage-cand}
DEST=${2:-runs/run_dev_gate0/trace}
SSH_KEY=/home/tk/.ssh/id_rsa_metax
REMOTE=root@10.140.158.130
mkdir -p "$DEST"

# Pick the rank-0 trace; fall back to any single trace if no rank tag.
LIST=$(ssh -i "$SSH_KEY" -p 49152 -o StrictHostKeyChecking=no "$REMOTE" \
  "ls -1 '$REMOTE_DIR'" 2>/dev/null || true)
if [ -z "$LIST" ]; then
  echo "no trace files under $REMOTE_DIR on the host" >&2
  exit 4
fi
echo "remote files:"; echo "$LIST" | sed 's/^/  /'
PICK=$(echo "$LIST" | grep -E 'TP-?0|rank-?0|rank0' | head -1 || true)
if [ -z "$PICK" ]; then
  PICK=$(echo "$LIST" | grep -E '\.json(\.gz)?$' | head -1 || true)
fi
if [ -z "$PICK" ]; then
  echo "no .json/.json.gz trace file in the listing" >&2
  exit 4
fi
echo "copying $REMOTE_DIR/$PICK -> $DEST/"
ssh -i "$SSH_KEY" -p 49152 -o StrictHostKeyChecking=no "$REMOTE" \
  "tar -C '$REMOTE_DIR' -cf - '$PICK'" | tar -C "$DEST" -xf -
echo "$PICK" > "$DEST/TRACE_FILE"
ls -la "$DEST"
