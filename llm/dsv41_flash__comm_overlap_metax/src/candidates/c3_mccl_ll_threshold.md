# C3 — MCCL low-latency protocol / threshold at decode sizes (runtime config, env-gated)

**Mechanism.** The trace shows MCCL already selects protocols by message size:
bs=1 (10 KiB payload) runs `mcclKernel_AllReduce_FC8_LL_Sum` at ~8.9 µs/call;
bs=15 (154 KiB) runs `mcclKernel_AllReduce_FC8_Sum` at ~23 µs/call. The 80
VERIFY attention/MoE reductions are 1.94 ms of the 2.145 ms exposed/step.
Force/enable the low-latency path for the 154 KiB class (or tune the size
threshold) and measure whether per-call latency drops.

**Candidate knobs (libmccl strings, not documented in the Wiki).**
`MCCL_PROTO` (Simple/LL/LL128), `MCCL_P2P_LL_THRESHOLD`, `MCCL_LL_BUFFSIZE`,
`MCCL_LL128_BUFFSIZE`, `MCCL_ENABLE_FC*`, `MCCL_FC_BYTE_LIMIT`,
`MCCL_ALL_REDUCE_EXTEND`, `MCCL_ALL_REDUCE_SEND_RECV`,
`MCCL_MIN/MAX_NCHANNELS`, `MCCL_PROTO`. No MCCL binary is patched; the change is
launch-environment only and must be opt-in (deploy default unchanged).

**Gate 1 (pre-registered).** Required saving to reach 1% of TPOT:
**≥231 µs/step** (23.09 ms denominator) = **≥2.6 µs/call** at bs=15 (≥3.4 µs/call
with the conservative 30.37 ms span), i.e. LL ≤ ~20.7 µs/call (19.8 µs
already gives 1.4%).

**Roofline (per round).** Host PCIe Gen5 x16 (sysfs 32 GT/s ×16, ~50 GB/s
achievable); HBM 1558 GB/s read-only, bf16 280 TFLOPS (N/A: no FLOPs). One
bs=15 call moves 268,800 B/rank ring-equivalent; measured 23.3 µs =
11.5 GB/s = 23% of the PCIe roof. Bandwidth time 5.4 µs, bs=1 LL latency floor
8.9 µs → **per-call roofline target 8.9–10.7 µs**. HBM per rank 38.4 KB =
0.025 µs (0.1% of the call) → not HBM-bound.

**Binding acceptance (user clarification 2026-12-10).** The ≥5% comparison is
**operator-level, kernel-vs-kernel at the same serving shapes — NOT e2e** (e2e
is Gate 3, threshold 0.5%). With regime roof = measured launch floor 8.9 µs:
utilization = 8.9/t; operator speedup = deployed 23.3 µs / candidate t.
Floor: util **≥70%** ⇒ t ≤12.71 µs (operator 1.83x, above the 1.05x bar);
target: **≥85%** ⇒ t ≤10.47 µs (2.23x). Below 70% keep optimizing.
Acceptable: t=12 µs (74.2%, 1.94x); not acceptable without more tuning:
t=14 µs (63.6%). E2e Δ (Gate 3 context only): 9 µs→5.6%, 12 µs→4.4%,
16 µs→2.9%, 21 µs→0.9%.

**Language.** Runtime environment (MCCL configuration); no Triton or kernel
code. Deploy default unchanged.

**Escalation trigger.** If measured LL is still >12.71 µs (below the 70% floor) after protocol/threshold rounds and the residual gap is
fixed epilogue/launch overhead rather than fabric time, escalate to a fused
mcTlass/C++ collective epilogue (all-reduce + mHC post + norm): new kernel under
the task workspace, or a precise integration proposal for
`sgl_kernel`/`mcoplib`; never patch vendor binaries. Wiki references:
`api-mctlass-epilogue`, `api-mctlass-authoring-guide`,
`kernel-mctlass-integration` (MetaX-KernelWiki, C500/C550). This escalation is
outside the current "not a kernel-authoring task" scope and needs its own
Gate 0–3 budget.

**Gate 2 risks.** A global `MCCL_PROTO=LL` would also change prefill
(13M-element all-reduces) and can regress TTFT. Acceptable form: size-aware
threshold if MCCL exposes one, or an explicit decode-only configuration. Gate 2
must include prefill TTFT and the decode graph buckets 1..15.

**Status: the only surviving candidate; BLOCKED on a scheduled TP8 service
run** (or an approved MCCL microbenchmark with all 8 GPUs) to measure `S`.
The 15:00–15:45 window is trace-only per the coordinator, so no GPU number is
claimed.
