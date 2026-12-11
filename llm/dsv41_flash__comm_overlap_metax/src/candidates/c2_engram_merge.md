# C2 — merge the two engram lookups into one all-reduce (env-gated patch)

**Mechanism.** The engram lookup depends only on `input_ids`/hash ids and the
table, not on hidden states (`deepseek_v4.py:4355-4373`). Precompute the layer-1
and layer-14 lookups at the start of the VERIFY forward, concatenate their
value tensors, issue one TP all-reduce, split, and hand the prefetched values
to the two layers. 2 calls → 1 call, same bytes; also removes one launch.

**Gate.** New env `SGLANG_OPT_DSV41_ENGRAM_PREFETCH_MERGE=1`, default off; the
model forward keeps the existing path when unset.

**Measured effect (trace).** Saves one ~21 µs call/step at bs=15 (0.09% of
23.09 ms). The two engram values are ordinary-size; there is no hidden mass.

**Gate 1.** `Δ_latency(∞) = 0.09% < 1%` → **REJECT**. Not implemented: the
plumbing risk (forward-batch/DP variants, mHC state) is not justified by 21 µs.

**Correctness plan if ever needed.** Same values, same summation order per
tensor; QA byte-identical; per-step state unchanged.
