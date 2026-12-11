#!/bin/bash
set -eo pipefail
SMI=${MX_SMI:-mx-smi}
out=$($SMI 2>/dev/null) || { echo "ABORT: mx-smi failed" >&2; exit 8; }
line1=$(echo "$out" | grep -A1 "^| 5  MetaX C550" | head -1)
line2=$(echo "$out" | grep -A1 "^| 5  MetaX C550" | tail -1)
[ -n "$line1" ] || { echo "ABORT: GPU5 not found" >&2; exit 8; }
util=$(echo "$line1" | awk -F'|' '{print $5}' | awk '{print $1}' | tr -d '% ')
state=$(echo "$line2" | awk -F'|' '{print $5}' | tr -d ' ')
if [ "$util" != "0" ]; then echo "ABORT: GPU5 util=${util}%" >&2; exit 9; fi
case "$state" in *Available*) : ;; *) echo "ABORT: GPU5 state=${state}" >&2; exit 9 ;; esac
procs=$(echo "$out" | sed -n '/Process:/,/End of Log/p')
if ! echo "$procs" | grep -q "no process found"; then
  busy=$(echo "$procs" | awk -F'|' 'NF>2 {g=$2; gsub(/^ +| +$/,"",g); if (g=="5") print $0}')
  [ -n "$busy" ] && { echo "ABORT: GPU5 busy: $busy" >&2; exit 9; }
fi
exec "$@"
