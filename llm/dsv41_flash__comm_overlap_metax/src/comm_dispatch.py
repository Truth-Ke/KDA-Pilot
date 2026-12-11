#!/usr/bin/env python3
"""Shape-guarded collective dispatch (env-gated, default OFF).

This is the guard half of the failing-shape plan in docs/dispatch_table.md.
Policy 12 (`/home/tk/work_new/data/e2e_activation_and_coverage.md`) adds the
activation/coverage requirements implemented here: per-shape hit counters, a
debug marker for activation proof, and a coverage classifier that uses
server-measured token counts (not benchmark request lengths).

Policy
------
1. ``SGLANG_OPT_COMM_OVERLAP_C550`` unset/0: every collective uses the
   deployed MCCL kernel. This is the default and the only production-safe state.
2. Env on: a collective is routed to the candidate implementation **only** when
   its payload size in bytes is in an explicit allowlist of shapes measured
   good for that candidate (util and operator speedup evidence at that shape).
   Every other size uses MCCL; prefill always uses MCCL regardless of phase
   payload checks (callers pass ``phase="prefill"``).
3. No range fallback: the allowlist is exact byte sizes, so an unmeasured size
   can never be routed to the candidate. ``C6_MEASURED_GOOD_BYTES`` is empty
   until the C6 kernel has per-shape evidence; the guard is therefore a no-op
   even when the env is on.
4. Activation proof: ``dispatch_and_record`` counts every decision per
   (bucket, payload); with ``SGLANG_OPT_COMM_DEBUG=1`` it prints one
   ``[comm-dispatch]`` line per call, so Gate 3 can prove the baseline arm has
   zero candidate hits and the candidate arm hits the expected shape.

The guard changes only dispatch, not numerics; the candidate arm still needs
the model QA equivalence gate (greedy byte-identical or documented tie-only).

Deliverable status: guard code + tests complete; allowlist intentionally empty
pending the C6 per-shape measurements.
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter

ENV_SWITCH = "SGLANG_OPT_COMM_OVERLAP_C550"
ENV_DEBUG = "SGLANG_OPT_COMM_DEBUG"
LOG_MARKER = "[comm-dispatch]"

# Decode CUDA-graph buckets from the service launch (bs values).
DECODE_GRAPH_BUCKETS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15)
HIDDEN_SIZE = 5120
DTYPE_BYTES = 2  # bf16

# Server-measured serving shapes (policy 12: #new-token, not benchmark args).
# Decode rows measured in the production trace: bs=1 -> 1 row, bs=15 -> 15 rows.
MEASURED_DECODE_ROWS = {1: 1, 15: 15}
# Prefill chunks measured server-side: 176 and 2,539 (#new-token in the
# production trace) and the GSP chunk m=8368 (Gate 3 windows; the nominal
# 8192 prompt is NOT the serving chunk).
GSP_CHUNK_TOKENS = 8368
MEASURED_PREFILL_TOKENS = (176, 2539, GSP_CHUNK_TOKENS)
# Measured prefill payload ratio: 901,120/176 = 12,999,680/2,539 = 5,120 B per
# token (2,560 bf16 elements/token), unlike decode's 5,120 elements/token.
PREFILL_BYTES_PER_TOKEN = 5120

# Explicit allowlist: populate only from measured-good C6 shapes, e.g.
#   C6_MEASURED_GOOD_BYTES = frozenset({153600})
# Empty = never route to the candidate.
C6_MEASURED_GOOD_BYTES: frozenset[int] = frozenset()

# Prefill payloads measured in the production trace. Guard routes them to
# MCCL; candidates are decode-only in this task. The GSP chunk's payload is not
# yet measured; prefill is forced to MCCL by phase, so token coverage does not
# depend on guessing its byte size (the m=8368 lesson).
PREFILL_PAYLOAD_BYTES = frozenset({901120, 12999680})

# Activation counters (policy 12). Buckets:
#   candidate        -> routed to the candidate implementation
#   mccl_prefill     -> prefill phase (always MCCL)
#   mccl_unmeasured  -> env on but payload not allowlisted (explicit fallback)
#   mccl_env_off     -> candidate env off (baseline arm)
_STATS_LOCK = threading.Lock()
_STATS: dict[str, Counter] = {
    "candidate": Counter(),
    "mccl_prefill": Counter(),
    "mccl_unmeasured": Counter(),
    "mccl_env_off": Counter(),
}


def decode_payload_bytes(bs: int) -> int:
    """VERIFY attention/MoE/embedding payload for a decode batch size."""
    return bs * HIDDEN_SIZE * DTYPE_BYTES


def select_allreduce_impl(nbytes: int, *, env_on: bool,
                          allowlist: frozenset[int] | None = None) -> str:
    """Return 'c6' or 'mccl' for one collective payload (pure policy).

    ``allowlist`` is injectable for tests; production uses the module constant.
    """
    if not env_on:
        return "mccl"
    allow = C6_MEASURED_GOOD_BYTES if allowlist is None else allowlist
    if nbytes in PREFILL_PAYLOAD_BYTES:
        return "mccl"
    return "c6" if nbytes in allow else "mccl"


def dispatch_and_record(nbytes: int, *, env_on: bool,
                        allowlist: frozenset[int] | None = None,
                        phase: str | None = None) -> str:
    """Select an implementation, record the activation bucket, and log.

    ``phase="prefill"`` forces MCCL before the allowlist is consulted, so a
    prefill payload that collides with a decode allowlist entry can never be
    routed to the candidate. Callers in the model path should pass the phase.
    """
    if phase == "prefill":
        impl, bucket = "mccl", "mccl_prefill"
    else:
        impl = select_allreduce_impl(nbytes, env_on=env_on, allowlist=allowlist)
        if impl == "c6":
            bucket = "candidate"
        elif not env_on:
            bucket = "mccl_env_off"
        else:
            bucket = "mccl_unmeasured"
    with _STATS_LOCK:
        _STATS[bucket][nbytes] += 1
        hits = _STATS[bucket][nbytes]
    if os.environ.get(ENV_DEBUG, "0") not in ("", "0"):
        print(f"{LOG_MARKER} impl={impl} payload={nbytes} "
              f"phase={phase or 'unknown'} bucket={bucket} hits={hits}",
              flush=True)
    return impl


def get_dispatch_stats() -> dict[str, dict[str, int]]:
    """JSON-able snapshot for activation proof (Gate 3 pre-arm checks)."""
    with _STATS_LOCK:
        return {bucket: {str(n): int(c) for n, c in counts.items()}
                for bucket, counts in _STATS.items()}


def reset_dispatch_stats() -> None:
    with _STATS_LOCK:
        for counts in _STATS.values():
            counts.clear()


def format_dispatch_stats() -> str:
    return json.dumps(get_dispatch_stats(), sort_keys=True)


def token_count_to_payload(tokens: int) -> int:
    return tokens * HIDDEN_SIZE * DTYPE_BYTES


def classify_token_count(tokens: int, phase: str | None = None) -> dict:
    """Classify a server-side #new-token count for the coverage table.

    Prefill uses the measured 5,120 B/token ratio; decode uses 10,240 B/token.
    The GSP chunk's byte payload is derived from the measured ratio and marked
    as such; its token count is the server-measured fact. Without a phase hint,
    an unknown count is 'unclassified' and falls back to MCCL; the runtime
    resolves ambiguity by phase and never routes a non-allowlisted payload.
    """
    if phase == "prefill" or tokens in MEASURED_PREFILL_TOKENS:
        return {"tokens": tokens,
                "payload_bytes": tokens * PREFILL_BYTES_PER_TOKEN,
                "phase": "prefill",
                "measured": tokens in MEASURED_PREFILL_TOKENS,
                "fallback": "mccl (prefill always)"}
    if tokens in MEASURED_DECODE_ROWS:
        return {"tokens": tokens, "payload_bytes": decode_payload_bytes(tokens),
                "phase": "decode_verify", "measured": True,
                "fallback": "candidate if allowlisted else mccl"}
    return {"tokens": tokens, "payload_bytes": None,
            "phase": phase or "unclassified", "measured": False,
            "fallback": "mccl (unmeasured exact payload)"}


def dispatch_table_rows() -> list[dict]:
    """The serving-shape table used by docs/dispatch_table.md (no timing)."""
    rows = []
    for bs in DECODE_GRAPH_BUCKETS:
        rows.append({
            "phase": "decode_verify",
            "bs": bs,
            "payload_bytes": decode_payload_bytes(bs),
            "impl_now": "mccl",
        })
    rows.append({"phase": "decode_draft",
                 "bs": "bs x draft_tokens",
                 "payload_bytes": f"{4 * HIDDEN_SIZE * DTYPE_BYTES}"
                                  f"..{15 * 4 * HIDDEN_SIZE * DTYPE_BYTES}",
                 "impl_now": "mccl"})
    for n in sorted(PREFILL_PAYLOAD_BYTES):
        rows.append({"phase": "prefill_chunk", "bs": "-",
                     "payload_bytes": n, "impl_now": "mccl"})
    return rows
