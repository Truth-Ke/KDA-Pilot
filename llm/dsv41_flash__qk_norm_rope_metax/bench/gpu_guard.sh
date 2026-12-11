#!/bin/bash
# GPU2 ownership preflight — binding rule for this session.
#
# This session owns GPU2 only (CUDA_VISIBLE_DEVICES=2, taskset 112-127):
# before every run GPU2 must show 0% utilization and no process, and no
# process from this workspace may already be running (no stacking). The
# 0.5.22 service is never started/stopped/signalled by this task.
#
# Exit codes: 0 free; 2 wrong device requested; 3 busy/unreadable.
set -euo pipefail
DEV=${DEVICE:-2}
if [ "$DEV" != "2" ]; then
  echo "gpu_guard: refusing DEVICE=$DEV; this session owns GPU2 only" >&2
  exit 2
fi

usage=$(mx-smi -i "$DEV" --show-usage 2>/dev/null || true)
util=$(printf '%s\n' "$usage" | awk '/GPU[[:space:]]*:/ {gsub("%", "", $3); print $3; exit}')
if [ -z "${util:-}" ]; then
  echo "gpu_guard: cannot read GPU$DEV utilization from mx-smi" >&2
  exit 3
fi
if [ "$util" != "0" ]; then
  echo "gpu_guard: GPU$DEV busy (util ${util}%)" >&2
  exit 3
fi

proc=$(mx-smi -i "$DEV" --show-process 2>/dev/null || true)
if ! printf '%s\n' "$proc" | grep -q "no process found"; then
  echo "gpu_guard: GPU$DEV has a process:" >&2
  printf '%s\n' "$proc" | grep -E '^\|[[:space:]]+[0-9]' >&2 || true
  exit 3
fi

leftover=""
# Exclude this process's ancestor chain: the ssh wrapper's command line
# contains the stage/probe name and would otherwise match itself.
ancestors=""
p=$$
while [ "${p:-0}" -gt 1 ]; do
  ancestors="$ancestors $p"
  p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  [ -z "${p:-}" ] && break
done
for pid in $(pgrep -f 'kda.py run|eval/(validate|benchmark)\.py|scripts/(probe|profile)_' || true); do
  case "$ancestors " in
    *" $pid "*) continue ;;
  esac
  cwd=$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)
  case "$cwd" in
    /root/kda-tasks/qk-norm-rope-c550*) leftover="$leftover $pid:$cwd" ;;
  esac
done
if [ -n "$leftover" ]; then
  echo "gpu_guard: a task process from this workspace is already running:$leftover" >&2
  exit 3
fi

echo "gpu_guard: GPU$DEV free (util 0%, no process)"
