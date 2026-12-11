#!/bin/bash
# Policy-12 activation pre-check for one arm. Resolve the service child from
# the subreaper supervisor's children only, so a shell whose command text
# contains "sglang.launch_server" can never be mistaken for the server.
# Usage: bash scripts/arm_activation_check.sh [launch-log]
set -u

LOG=${1:-$(ls -t /root/metax_sglang/launch.0522-*.log 2>/dev/null | head -1)}
PIDFILE=/root/metax_sglang/sglang_0522.30000.pid
SUP=$(cat "$PIDFILE" 2>/dev/null || true)
echo "pidfile_supervisor=${SUP:-absent}"
if [ -n "${SUP:-}" ]; then
  ps -o pid=,ppid=,stat=,etime=,cmd= -p "$SUP" 2>/dev/null | cut -c1-200 || true
fi

CHILD=""
if [ -n "${SUP:-}" ] && [ -r "/proc/$SUP/stat" ]; then
  CHILD=$(pgrep -P "$SUP" -f sglang.launch_server 2>/dev/null | head -1 || true)
fi
echo "service_child=${CHILD:-absent}"

if [ -n "${CHILD:-}" ]; then
  echo "== candidate env =="
  tr '\0' '\n' < "/proc/$CHILD/environ" 2>/dev/null \
    | grep -E 'SGLANG_OPT_MHC|MX_ENABLE_FUSE_MHC_PRE' \
    || echo no_matching_env
  echo "so_maps=$(grep -c mhc_pre_epilogue.so "/proc/$CHILD/maps" 2>/dev/null || true)"
  echo "health=$(python3 -c 'import urllib.request;print(urllib.request.urlopen("http://127.0.0.1:30000/health",timeout=5).status)' 2>/dev/null || echo fail)"
fi

echo "hook_grep=$(grep -c 'SGLANG_OPT_MHC_PRE_BITWISE_EXT' /root/metax_sglang/python/sglang/srt/models/deepseek_v4_mhc.py 2>/dev/null || true)"
ls -l /root/metax_sglang/python/sglang/kernels/ops/layernorm/mhc_pre_ext.py 2>/dev/null \
  || echo wrapper_missing
echo "wrapper_marker_hits=$(grep -c '_note_hit\|MHC_EXT_HIT' /root/metax_sglang/python/sglang/kernels/ops/layernorm/mhc_pre_ext.py 2>/dev/null || true)"
test -f "${SGLANG_OPT_MHC_PRE_BITWISE_EXT_LIB:-/root/kda-tasks/mhc-pre-plain-c550/build/mhc_ext/mhc_pre_epilogue.so}" \
  && echo LIB_OK || echo LIB_MISSING

echo "log=$LOG"
echo "== new-token distribution (arm log) =="
grep -o '#new-token: [0-9]*' "$LOG" 2>/dev/null | sort | uniq -c | sort -nr | head -15 || true
echo "hit_count=$(grep -c 'MHC_EXT_HIT\|MHC_FUSED_HIT\|MHC_EXT_FALLBACK\|MHC_FUSED_FALLBACK' "$LOG" 2>/dev/null || true)"
echo "== hit/fallback lines (tail) =="
grep -E 'MHC_EXT_HIT|MHC_EXT_FALLBACK|MHC_FUSED_HIT|MHC_FUSED_FALLBACK' "$LOG" 2>/dev/null | tail -25 || true

echo "zombies=$(ps -eo stat= | grep -c '^Z' || true)"
python3 - <<'PY'
try:
    c = int(open("/sys/fs/cgroup/memory.current").read())
    m = int(open("/sys/fs/cgroup/memory.max").read())
    print(f"cgroup={c/2**30:.1f}/{m/2**30:.1f}GiB {100*c/m:.1f}%")
except Exception as exc:
    print("cgroup_error", exc)
PY
echo "== mx-smi processes =="
mx-smi --show-process 2>/dev/null | tail -12 || true
