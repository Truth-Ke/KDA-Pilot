# KDA Task — MCCL AllReduce exposure in decode (MetaX C550 TP8)

You are the KDA operator agent for this workspace. Read this file, `task.yaml`,
the report, and the KDA/MetaX docs before editing.

## Read first

- `/home/tk/work_new/data/dsv41_flash_metax_v0522_report.md` — §10.4.1
  (`mcclKernel_AllReduce_FC8_Sum` 2,686 calls, 682.9 ms TP0 in the 8K profile),
  §10.4.4 (Gloo scheduler sync), §11 gates.
- `/home/tk/work_new/data/kda-metax-latest/CLAUDE.md`, `docs/agent-flow.md`,
  `prompts/task-workspace.md`, `platforms/docs/metax-platform.md`,
  `skills/MetaX-KernelWiki/SKILL.md`.

## Objective

MCCL AllReduce was the #1 TP0 kernel in the pre-fix 8K profile (2,686 calls,
682.9 ms). Re-measure it on the fixed 0.5.22 build from a production
`profile_by_stage` trace and determine the **exposed** time per decode step
(GPU timeline gaps attributable to the collective, not the raw kernel sum).
Only if the exposed share matters under Gate 1, deliver a Python/library-level
change that reduces it: merge adjacent collectives where semantics allow,
overlap with independent compute streams (the service already sets
`SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=1` — prove whether it is engaged), or
eliminate redundant per-step collectives (e.g. indexer/mHC state that does not
change every step).

This is not a kernel-authoring task. Any change must be env-gated and
semantically identical: greedy outputs and per-step state must match.

## Gate 0 (before any code)

1. Table all MCCL/MCCL-adjacent kernels in decode (calls/step, us/step) and
   the python call sites that issue them. Distinguish decode vs prefill.
2. From the trace timeline, compute exposed vs hidden collective time per
   step (multi-stream overlap proof). If exposed time is <1% of TPOT and the
   collectives are already overlapped, REJECT and close.
3. Check what the 2,686 calls decompose into (per layer? per stage? per
   mHC/engram/draft component?) — the merge candidates follow from that.

## Gate 1

`Δ = 1 - 1/((1-f)+f/S)` where f is the exposed fraction of the measured
steady TPOT (17.8–27.3 ms on this host; use the coordinator's latest
same-state numbers). <1.0% upper bound → REJECT.

## Candidate rules

- Only Python scheduling/library calls; do not patch MCCL binaries.
- Any reordering must preserve collective semantics across all 8 ranks and
  deterministic greedy outputs; run the same QA probe as the coordinator
  (10 factual prompts, greedy) and require byte-identical output or a
  documented tie-only difference.
- Gate 2: decode buckets bs 1..15 + prefill; no observed shape below 1.03x;
  env-gated, default off; revert on any regression.
- Gate 3: same-script e2e ≥3 rounds; <0.5% → OFF/withdraw.

## Remote execution

Host `root@10.140.158.130 -p 49152`, key `/home/tk/.ssh/id_rsa_metax`
(new container 2026-12-11; the pre-restart port is dead).
Sync CPU-only to `/root/kda-tasks/comm-overlap-c550`; source
`/root/metax_sglang/python`; KDA `/root/kda` (coordinator uploads it; if absent,
do CPU work and note the blocker). **Never start/stop/signal the 0.5.22
service.** This task needs a real TP8 service for timing; if the coordinator
cannot grant a service run, record the blocker and stop. GPU only in an
announced stop window (GPU6, taskset 176-191).

## Deliverables

`docs/gate0.md` (decomposition + exposed-time table), `docs/gate1.md`,
candidate patch (env-gated), `candidates.jsonl`, `benchmark.csv`, `STATUS.md`.
No fabricated numbers.

## Roofline iteration (user directive, 2026-12-10 14:45)

After every candidate build/benchmark round, compute and record the roofline
for the candidate's serving shapes:

1. Minimal traffic: bytes read (inputs, mask/page tables, weights) + bytes
   written (outputs), no double counting.
2. Compute: FLOPs for arithmetic kernels; 0 for pure memory kernels.
3. Roofline time = max(bytes / BW_achievable, FLOPs / peak_compute).
   C550 reference: 280 TFLOPS bf16, 560 TOPS int8, HBM 1600-1800 GB/s.
   Prefer *measured achievable* bandwidth on the same device (MetaX-KernelWiki
   artifacts: C500 read-only ~1558 GB/s, d2d copy ~679 GB/s one-way counting
   read+write ~1358 GB/s); datasheet peak is the upper bound only.
4. Report achieved_us, roofline_us, and utilization % per round in
   `candidates.jsonl` (and `docs/results.md`).
5. Acceptance thresholds (user, 2026-12-10): utilization on the
   regime-appropriate roofline (bandwidth, compute, or measured launch floor)
   must reach **>=70%** for any candidate; if below 70%, keep optimizing.
   The target is **>=85%**. A candidate at 70-85% is acceptable only if it
   also beats the **deployed operator it replaces** (the exact baseline
   kernel(s), same serving shapes) by **>=5%** at the operator level. This 5%
   is kernel-vs-kernel, NOT e2e; the e2e Gate 3 remains a separate gate.
   Do not stop at the first improvement over baseline if utilization is
   below 70%.
6. Generalization and shape dispatch (user, 2026-12-10): the candidate
   must be evaluated across the full serving shape sweep (decode graph
   buckets, verify/draft M, prefill chunks). If some shapes do not meet the
   bar (regression vs deployed, or utilization below 70%), shipping an
   explicit shape-guarded dispatch is allowed and is the preferred remedy:
   candidate only inside the measured-good region, deployed baseline
   outside, every guarded shape individually measured, no unguarded shape
   may regress. The dispatch table, its guard code, and the per-shape
   measurements are part of the deliverable. Alternatively (or in addition),
   rewrite the failing-shape kernel in CUTLASS/mctlass (MACA: mcTlass/
   mctlassEx) to close the gap so it works without a guard; the same gates
   and correctness contract apply. Dispatch does not excuse precision: the
   model-level QA equivalence gate still applies.
7. Precision: exact/tolerance correctness per the task contract; for kernels
   that change model numerics, the model-level QA equivalence gate applies
   (greedy outputs byte-equal or a proven tie-only difference).

## Language escalation: Triton -> CUTLASS / mctlass (user directive, 2026-12-10)

Triton is the first implementation choice, not the only one. If the Triton
candidate still shows a roofline gap after the iteration above (memory-bound
utilization <70% or compute-bound <50% at serving shapes), escalate the
kernel implementation to CUTLASS/mctlass (on MACA that is mcTlass/mctlassEx,
the CUDA-C++ cutlass fork; query MetaX-KernelWiki for its APIs, tile configs
and examples) and keep iterating there. Rules that do not change:

- Gate 0/1 must still pass before writing any kernel, and the roofline
  analysis decides when to escalate.
- Never patch vendor binaries (mcoplib/mccl); writing a new mctlass/C++ kernel
  or extension under the task workspace is allowed. If the kernel must ship
  inside sgl_kernel/mcoplib, record an integration proposal with the build
  steps instead of editing the installed wheel.
- Same correctness contract, Gate 2 all-shape sweep, dispatch guard, and
  Gate 3 e2e apply to every language.
- Report the language per candidate and why the escalation was triggered.
