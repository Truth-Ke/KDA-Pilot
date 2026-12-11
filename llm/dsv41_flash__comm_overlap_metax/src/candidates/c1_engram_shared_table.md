# C1 — engram shared host table (env-gated)

**Mechanism.** Single-node deployment: point every TP rank at the same
host-memory engram table instead of per-rank shards, so `Engram._lookup` reads
the full table locally and skips `tensor_model_parallel_all_reduce`
(`layers/engram.py:851-884,914-925`).

**Gate.** `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared` (existing env; the
deploy default stays `per_rank`, so this is opt-in and default-off).

**Measured effect (trace).** Two VERIFY all-reduces/step at layers 1 and 14;
8-rank median per-call 22.3 µs + 20.8 µs = **43.1 µs/step at bs=15** (16 µs at
bs=1). Removed fraction of TPOT = 0.187% (23.09 ms) / 0.142% (30.37 ms).

**Gate 1.** `Δ_latency(∞) = 0.19% < 1%` → **REJECT**. Not carried to a service
run on its own.

**Correctness plan if ever combined.** QA 10-prompt byte-identical; the values
are identical by construction (same table rows, local gather). Host-memory
mapping must be checked in the same container (memfd shared across ranks).
