#!/usr/bin/env bash
# CPU-only self-test of gate3_activation_check.sh with fake pidfiles/logs.
# Never touches the service or the GPU.
set -u
D=/tmp/gate3dry
rm -rf "$D"; mkdir -p "$D"
sleep 90 & SPID=$!
echo "$SPID" > "$D/super.pid"
env MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL=1 sleep 60 & CPID=$!
sleep 60 & BPID=$!
# self-test override: no pgrep/ps against the live service (coordinator window)
export GATE3_SERVICE_PID="$CPID"
printf '[GATE3 candidate_001] installed (env MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL=1)\n[GATE3 candidate_001] hit=123 shape=(176,5120)\n#new-token: 176\n#new-token: 8368\n' > "$D/cand.log"
printf '#new-token: 176\n#new-token: 64\n' > "$D/base.log"
R() {
  echo "--- $*"
  env "$@" > "$D/out.txt" 2>&1; ec=$?
  grep -E 'ACTIVATION_|state=|zombies=|NOTE:|FAIL:' "$D/out.txt" | head -8
  echo "exit=$ec"
}
GATE3_SERVICE_PID="$BPID" R PIDFILE="$D/super.pid" GATE3_LOG="$D/base.log" bash scripts/gate3_activation_check.sh --arm baseline --stage pre
GATE3_SERVICE_PID="$BPID" R PIDFILE="$D/super.pid" GATE3_LOG="$D/base.log" bash scripts/gate3_activation_check.sh --arm baseline --stage post
GATE3_SERVICE_PID="$CPID" R PIDFILE="$D/super.pid" GATE3_LOG="$D/cand.log" bash scripts/gate3_activation_check.sh --arm candidate --stage pre
GATE3_SERVICE_PID="$CPID" R PIDFILE="$D/super.pid" GATE3_LOG="$D/cand.log" bash scripts/gate3_activation_check.sh --arm candidate --stage post
GATE3_SERVICE_PID="$CPID" R PIDFILE="$D/super.pid" GATE3_LOG="$D/base.log" bash scripts/gate3_activation_check.sh --arm candidate --stage pre
GATE3_SERVICE_PID="$BPID" R PIDFILE="$D/super.pid" GATE3_LOG="$D/cand.log" bash scripts/gate3_activation_check.sh --arm baseline --stage pre
kill "$CPID" "$BPID" "$SPID" 2>/dev/null
wait 2>/dev/null
echo SELFTEST_DONE
