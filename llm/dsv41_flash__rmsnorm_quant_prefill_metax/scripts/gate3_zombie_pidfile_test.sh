#!/usr/bin/env bash
# CPU-only: verify the checker's Z-pidfile branch against a real zombie and
# inspect the live data sources. Read-only; no signals to the service.
set -u
D=/tmp/gate3dry
mkdir -p "$D"
ZK=$(python3 - <<'PY'
import glob
for f in glob.glob('/proc/[0-9]*/stat'):
    try:
        s = open(f).read()
    except Exception:
        continue
    st = s.rsplit(') ', 1)[1].split(' ')[0]
    if st == 'Z':
        print(f.rsplit('/', 2)[1]); break
PY
)
echo "zombie_pid=${ZK:-none}"
if [ -n "${ZK:-}" ]; then echo "$ZK" > "$D/z.pid"; fi
printf '#new-token: 176\n' > "$D/base.log"
if [ -n "${ZK:-}" ]; then
  env PIDFILE="$D/z.pid" GATE3_LOG="$D/base.log" \
    bash scripts/gate3_activation_check.sh --arm baseline --stage pre 2>&1 \
    | grep -E 'pidfile=|NOTE:|WARN:|ACTIVATION_|FAIL:' | head -8
fi
python3 - <<'PY'
import glob, os
pf = '/root/metax_sglang/sglang_0522.30000.pid'
pid = open(pf).read().strip() if os.path.exists(pf) else ''
state = ''
if pid and os.path.exists(f'/proc/{pid}/stat'):
    state = open(f'/proc/{pid}/stat').read().rsplit(') ', 1)[1].split(' ')[0]
z = 0
for f in glob.glob('/proc/[0-9]*/stat'):
    try:
        if open(f).read().rsplit(') ', 1)[1].split(' ')[0] == 'Z':
            z += 1
    except Exception:
        pass
print('live_pidfile', pid, 'state', state or 'none', 'zombies', z)
log = sorted(glob.glob('/root/metax_sglang/launch.0522-*.log'))[-1]
marks = sum(1 for _ in open(log, errors='ignore') if 'GATE3 candidate_001' in _)
nt = {}
for line in open(log, errors='ignore'):
    i = line.find('#new-token: ')
    if i >= 0:
        v = line[i + len('#new-token: '):].split()[0].strip()
        nt[v] = nt.get(v, 0) + 1
top = sorted(nt.items(), key=lambda kv: -kv[1])[:6]
print('latest_log', log, 'markers', marks, 'new_token_top', top)
PY
echo ZTEST_DONE
