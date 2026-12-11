#!/usr/bin/env bash
# Gate 3 per-arm activation check (policy 12 / e2e_activation_and_coverage.md).
# CPU-only: reads /proc, launch logs and mx-smi; never starts/stops the service.
#
#   scripts/gate3_activation_check.sh --arm baseline|candidate --stage pre|post
#
# Policy 12 §5 (PID/zombie hygiene, 2026-12-11):
#   * the pidfile may point to a Z zombie (container PID 1 = sleep inf, no
#     reaping); a Z pidfile must NOT be probed with kill -0/kill;
#   * run ACTION=status before/after each arm and record the zombie count;
#   * every ACTION=start is preceded by ACTION=stop (window owner);
#   * never restart the container from a KDA session.
set -u
ARM=""; STAGE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --arm) ARM="$2"; shift 2;;
    --stage) STAGE="$2"; shift 2;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
[ -n "$ARM" ] && [ -n "$STAGE" ] || { echo "usage: --arm baseline|candidate --stage pre|post"; exit 2; }

PORT=${PORT:-30000}
PIDFILE=${PIDFILE:-/root/metax_sglang/sglang_0522.${PORT}.pid}
PF_PID=$(cat "$PIDFILE" 2>/dev/null || true)
PF_STATE=""
if [ -n "$PF_PID" ] && [ -r "/proc/$PF_PID/stat" ]; then
  PF_STATE=$(sed 's/^.*) //' "/proc/$PF_PID/stat" 2>/dev/null | cut -d' ' -f1)
fi
ZOMBIES=$(for f in /proc/[0-9]*/stat; do
            sed 's/^.*) //' "$f" 2>/dev/null | cut -d' ' -f1
          done | grep -c '^Z$' || true)

echo "pidfile=$PIDFILE supervisor_pid=${PF_PID:-none} supervisor_state=${PF_STATE:-none} zombies=$ZOMBIES"
if [ "${PF_STATE:-}" = "Z" ]; then
  echo "NOTE: pidfile points to a Z zombie (supervisor); per policy 12 §5/§5.1a do NOT kill -0/kill it;"
  echo "      the window owner must run ACTION=start so the patched script removes"
  echo "      the stale pidfile."
fi

# Policy 12 §5.1a: the pidfile is the subreaper supervisor; the real service
# is its child. Activation (/proc/<pid>/environ, maps) must use the service
# child. GATE3_SERVICE_PID is a self-test override (avoids probing the live
# service).
SERVICE_PID="${GATE3_SERVICE_PID:-}"
if [ -z "$SERVICE_PID" ] && [ -n "$PF_PID" ] && [ -d "/proc/$PF_PID" ] \
   && [ "$PF_STATE" != "Z" ]; then
  SERVICE_PID=$(ps --ppid "$PF_PID" -o pid=,args= 2>/dev/null \
    | grep -F 'python -m sglang.launch_server' | awk '{print $1}' | head -1)
fi
if [ -z "$SERVICE_PID" ]; then
  SERVICE_PID=$(pgrep -f 'python -m sglang.launch_server' | head -1)
fi
if [ -z "$SERVICE_PID" ]; then
  echo "FAIL: no live service child 'python -m sglang.launch_server' (supervisor=${PF_PID:-none} state=${PF_STATE:-none}, zombies=$ZOMBIES)"
  exit 1
fi
PID="$SERVICE_PID"
echo "service_pid=$PID (activation uses the service child, not the supervisor)"
if [ "${PF_STATE:-}" = "Z" ]; then
  echo "WARN: supervisor pidfile is a zombie; service PID found via pgrep; record in gate3_result.md"
fi

ENV=$(tr '\0' '\n' < "/proc/$PID/environ" 2>/dev/null | grep -c '^MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL=1$' || true)
LOG=${GATE3_LOG:-$(ls -t /root/metax_sglang/launch.0522-[0-9]*.log 2>/dev/null | head -1)}
MARK=$(grep -c 'GATE3 candidate_001' "$LOG" 2>/dev/null || true)
ACTIVE=$(grep -c 'GATE3 candidate_001.*installed' "$LOG" 2>/dev/null || true)
HITS=$(grep -o 'GATE3 candidate_001.*hit=[0-9]*' "$LOG" 2>/dev/null | tail -1 | grep -o 'hit=[0-9]*' | cut -d= -f2 || true)
FIRST=$(grep -o 'GATE3 candidate_001.*shape=([0-9]*,[0-9]*)' "$LOG" 2>/dev/null | head -3)
NEW=$(grep -o '#new-token: [0-9]*' "$LOG" 2>/dev/null | sort | uniq -c | sort -nr | head -10)
MAPS=$(grep -c 'sgl_kernel' "/proc/$PID/maps" 2>/dev/null || true)

echo "PID=$PID ARM=$ARM STAGE=$STAGE LOG=$LOG"
echo "env_MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL=$ENV (expect baseline 0 / candidate 1)"
echo "patch_marker_lines=$MARK installed_lines=$ACTIVE last_hits=${HITS:-none}"
echo "maps_sgl_kernel=$MAPS (informational; Python patch, module is loaded in both arms)"
echo "first_hit_shapes:"; echo "$FIRST"
echo "#new-token histogram (top):"; echo "$NEW"
echo "zombies=$ZOMBIES (record start/end zombie counts in gate3_result.md; never kill zombies)"
echo "gpu processes:"; mx-smi --show-process 2>/dev/null | head -20 || mx-smi 2>/dev/null | sed -n '/Process:/,/^$/p' | head -20

if [ "$ARM" = "baseline" ]; then
  if [ "$STAGE" = "pre" ] && [ "$ENV" = "0" ] && [ "${MARK:-0}" = "0" ]; then
    echo "ACTIVATION_baseline_pre=PASS"; exit 0
  fi
  if [ "$STAGE" = "post" ] && [ "$ENV" = "0" ] && [ "${HITS:-0}" = "0" ]; then
    echo "ACTIVATION_baseline_post=PASS"; exit 0
  fi
  echo "ACTIVATION_baseline_${STAGE}=FAIL (env must be OFF and zero candidate hits)"; exit 1
fi

if [ "$ARM" = "candidate" ]; then
  if [ "$STAGE" = "pre" ] && [ "$ENV" = "1" ] && [ "${ACTIVE:-0}" -ge 1 ]; then
    echo "ACTIVATION_candidate_pre=PASS"; exit 0
  fi
  if [ "$STAGE" = "post" ] && [ "$ENV" = "1" ] && [ "${HITS:-0}" -ge 1 ] && [ -n "$FIRST" ]; then
    echo "ACTIVATION_candidate_post=PASS"; exit 0
  fi
  echo "ACTIVATION_candidate_${STAGE}=FAIL (env ON + installed marker / first-hit required)"; exit 1
fi
echo "unknown arm $ARM"; exit 2
