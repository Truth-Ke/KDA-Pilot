#!/usr/bin/env bash
# Re-stage this task to the current container (49477) after CONTAINER UP.
# LOCAL-side script: run it on the workstation, not on the container.
#
#   bash scripts/resync_after_container.sh --container-up          # stage + verify
#   bash scripts/resync_after_container.sh --container-up --check  # read-only checks only
#
# Discipline: never starts/stops/signals the service, never touches
# /root/metax_sglang, never runs GPU work. Refuses if the remote task dir
# exists and is non-empty unless --overlay is given (fresh-rootfs rebuild).
set -euo pipefail

TASK_DIR=$(cd "$(dirname "$0")/.." && pwd)
TASK=${REMOTE_TASK:-dsv41_flash__indexer_consume_candidate_scan_metax}
HOST=${HOST:-root@10.140.158.130}
SSH_PORT=${SSH_PORT:-49477}
SSH_KEY=${SSH_KEY:-/home/tk/.ssh/id_rsa_metax}
REMOTE_DIR=${REMOTE_DIR:-/root/kda-tasks/$TASK}
SSH=(ssh -i "$SSH_KEY" -p "$SSH_PORT" -o BatchMode=yes -o StrictHostKeyChecking=accept-new)

HAVE_CONTAINER=0
CHECK_ONLY=0
OVERLAY=0
for arg in "$@"; do
  case "$arg" in
    --container-up) HAVE_CONTAINER=1 ;;
    --check) CHECK_ONLY=1 ;;
    --overlay) OVERLAY=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

if [ "$HAVE_CONTAINER" != "1" ] && [ "${CONTAINER_UP:-0}" != "1" ]; then
  echo "refusing: pass --container-up (or CONTAINER_UP=1) only after the coordinator's CONTAINER UP" >&2
  exit 3
fi

echo "== remote identity =="
"${SSH[@]}" "$HOST" "
  hostname; date -Is; uptime
  echo '--- mx-smi -L ---'; mx-smi -L 2>&1 | head -12
  echo '--- mx-smi --show-process ---'; mx-smi --show-process 2>&1 | grep -A4 'Process:' | head -12
  echo '--- service ---'; pgrep -af '^/opt/conda/bin/python -m sglang.launch_server' || echo NO_SERVICE
  echo '--- rootfs ---'; ls -d /root/metax_sglang /root/kda-tasks /mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel 2>&1
  echo '--- task dir ---'; ls -A '$REMOTE_DIR' 2>&1 | head
"

if [ "$CHECK_ONLY" = "1" ]; then
  echo "check-only mode; not staging"
  exit 0
fi

if "${SSH[@]}" "$HOST" "test -d '$REMOTE_DIR' && [ -n \"\$(ls -A '$REMOTE_DIR')\" ]"; then
  if [ "$OVERLAY" != "1" ]; then
    echo "refusing: $REMOTE_DIR exists and is non-empty; pass --overlay to update it deliberately" >&2
    exit 4
  fi
  echo "== overlay mode: updating $REMOTE_DIR (worktree files win) =="
else
  echo "== fresh staging $TASK -> $HOST:$REMOTE_DIR =="
fi

# Task-local files only; never sync .humanize, runs/, caches or VCS metadata.
tar --exclude=.humanize --exclude=.git --exclude=runs --exclude=__pycache__ \
    --exclude='*.pyc' -czf - -C "$TASK_DIR" . \
  | "${SSH[@]}" "$HOST" "mkdir -p '$REMOTE_DIR' && tar -xzf - -C '$REMOTE_DIR'"

echo "== hash manifest (local == remote) =="
MAN=$(mktemp)
trap 'rm -f "$MAN"' EXIT
(
  cd "$TASK_DIR"
  sha256sum prompt.md task.yaml config.toml docs/*.md $(find scripts -maxdepth 1 -type f | sort) 2>/dev/null
) > "$MAN"
scp -i "$SSH_KEY" -P "$SSH_PORT" -o BatchMode=yes "$MAN" \
  "$HOST:$REMOTE_DIR/docs/resync_manifest.txt"
"${SSH[@]}" "$HOST" "cd '$REMOTE_DIR' && sha256sum -c docs/resync_manifest.txt"
"${SSH[@]}" "$HOST" "du -sh '$REMOTE_DIR'; find '$REMOTE_DIR' -maxdepth 2 -type f | sort | head -30"
echo "== re-sync verified =="
echo "Next: mx-smi --show-process precheck, then Gate 1 GPU work on the assigned card only."
