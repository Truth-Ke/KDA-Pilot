#!/bin/bash
# C3 candidate — MCCL low-latency protocol for decode-sized all-reduces.
#
# STATUS: UNVALIDATED / DEFAULT OFF. This is the env-gated artifact for the
# scheduled TP8 service run; do not enable it in a production launch before
# Gate 2 (prefill TTFT + decode buckets 1..15) and Gate 3 (>=3 same-script
# rounds) pass. Never patches vendor binaries; only exports MCCL runtime knobs.
#
# Usage from the coordinator's launch script, after the default MCCL exports:
#     source scripts/c3_env_template.sh
# and launch normally. With SGLANG_OPT_COMM_OVERLAP_C550 unset/0 it is a no-op.
#
# The concrete knob that maps to the observed FC8 -> LL switch at 154 KiB is
# not documented; the values below are the measured candidate to try, not a
# proven optimum. Adjust with C3_MCCL_* without editing this file.

if [ "${SGLANG_OPT_COMM_OVERLAP_C550:-0}" = "1" ]; then
  # Force the low-latency protocol used by the bs=1 decode calls (8.9 us/call).
  export MCCL_PROTO="${C3_MCCL_PROTO:-LL}"
  # Keep the message-size threshold knobs explicit so a later round can tune
  # them without a code change.
  export MCCL_P2P_LL_THRESHOLD="${C3_MCCL_P2P_LL_THRESHOLD:-${MCCL_P2P_LL_THRESHOLD:-0}}"
  export MCCL_LL_BUFFSIZE="${C3_MCCL_LL_BUFFSIZE:-${MCCL_LL_BUFFSIZE:-0}}"
  echo "[c3] MCCL low-latency candidate ON: MCCL_PROTO=$MCCL_PROTO" \
       "MCCL_P2P_LL_THRESHOLD=$MCCL_P2P_LL_THRESHOLD" \
       "MCCL_LL_BUFFSIZE=$MCCL_LL_BUFFSIZE"
fi
