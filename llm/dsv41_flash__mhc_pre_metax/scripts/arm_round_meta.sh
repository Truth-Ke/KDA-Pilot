#!/bin/bash
# Per-round environment record (coordinator 17:00): loadavg, NUMA/cgroup,
# GPU power/clocks, JIT compile count. Append-only.
# Usage: bash scripts/arm_round_meta.sh <tag> [launch-log]
set -u

TAG=${1:?usage: arm_round_meta.sh <tag> [launch-log]}
LOG=${2:-}
OUT=/root/kda-tasks/mhc-pre-plain-c550/runs/gate3/meta
mkdir -p "$OUT"
PIDFILE=/root/metax_sglang/sglang_0522.30000.pid
SUP=$(cat "$PIDFILE" 2>/dev/null || true)
CHILD=""
if [ -n "${SUP:-}" ]; then
  CHILD=$(pgrep -P "$SUP" -f sglang.launch_server 2>/dev/null | head -1 || true)
fi

{
  echo "===== $TAG $(date -Is) ====="
  echo "loadavg=$(cat /proc/loadavg)"
  echo "supervisor=${SUP:-absent} service_child=${CHILD:-absent}"
  python3 - <<'PY'
import glob, os
try:
    c = int(open("/sys/fs/cgroup/memory.current").read())
    m = int(open("/sys/fs/cgroup/memory.max").read())
    print(f"cgroup_current={c} cgroup_max={m} pct={100*c/m:.2f}")
except Exception as exc:
    print("cgroup_error", exc)
for d in sorted(glob.glob("/sys/devices/system/node/node[0-7]")):
    n = os.path.basename(d)
    vals = {}
    for line in open(os.path.join(d, "meminfo")):
        k = line.split(":")[0].strip()
        if k in ("MemFree", "MemTotal"):
            vals[k] = int(line.split()[3]) // 1024
    if vals.get("MemTotal"):
        print(f"{n} free_mb={vals.get('MemFree')} total_mb={vals['MemTotal']} "
              f"free_pct={100*vals.get('MemFree',0)/vals['MemTotal']:.1f}")
PY
  if [ -n "${CHILD:-}" ]; then
    echo "-- numastat -p $CHILD --"
    numastat -p "$CHILD" 2>/dev/null | tail -12 || true
  fi
  echo "-- mx-smi summary (power/util/temp) --"
  mx-smi 2>/dev/null | grep -E '^\| [0-7] |^[0-9]+W /|MetaX C550' | head -32 || true
  echo "-- mx-smi --show-clock --"
  mx-smi --show-clock 2>/dev/null | tail -24 || true
  if [ -n "${LOG:-}" ]; then
    echo "jit_compile_count=$(grep -c 'to compile after serving started' "$LOG" 2>/dev/null || true)"
  fi
} | tee -a "$OUT/${TAG}.txt"
