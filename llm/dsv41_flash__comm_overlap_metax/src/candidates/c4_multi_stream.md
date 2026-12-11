# C4 — multi-stream / collective overlap (analysis)

**Mechanism.** Run collectives on a side stream and overlap with independent
compute, or rely on the already-enabled
`SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=1`.

**Measured result (trace).** The switch is engaged at the compute level: 5–6
alternate GPU streams are active every steady step (49/61/193/1162/1176–1178/
1352–1354) with ~0.15–0.20 ms busy time per step. Collective hidden time is
**0.000 ms on all 8 ranks, all steady steps**. The alt-stream work does not
cross the collective barriers, and the dependency chain
(attn → all-reduce → post/norm → MoE → all-reduce → next layer) leaves no
independent tensor to overlap.

**Gate 1.** Maximum conceivable hidden compute ≈0.16 ms/step = 0.7% of TPOT;
the collectives themselves cannot be hidden → **REJECT**. No patch written.
