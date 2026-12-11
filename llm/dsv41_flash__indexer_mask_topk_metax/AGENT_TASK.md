# KDA Task — DSV4 indexer decode chain: publish / mask / topk fusion

You are the KDA operator agent for this workspace. Read this file, `task.yaml`,
the report, and the KDA/MetaX docs before editing.

## Read first

- `/home/tk/work_new/data/dsv41_flash_metax_v0522_report.md` — §10.4.3 (the
  int8 mask→native top-k restore and the 54 us/step `_mask_candidate_scores_kernel`),
  §10.4.2, §11 gates.
- The patched source in `/home/tk/work_new/metax_sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/`
  (`dense_blocks.py`, `full_topk.py`, `scoring.py`) and
  `python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py`
  (`_candidate_maxima_kernel`, `_publish_candidate_keep_kernel`,
  `_mask_candidate_scores_kernel`).
- `/home/tk/work_new/data/kda-metax-latest/CLAUDE.md`, `docs/agent-flow.md`,
  `prompts/task-workspace.md`, `platforms/docs/metax-platform.md`,
  `skills/MetaX-KernelWiki/SKILL.md`.

## Objective

The 0.5.22 indexer decode path restored in §10.4.3 costs ~54 us/step in
`_mask_candidate_scores_kernel` (2 calls/step) plus `topk_transform_paged`,
publish/maxima kernels, and gather/cast overhead. Determine the *whole decode
indexer chain* cost per step from a production `profile_by_stage` trace and
decide whether a fusion pays:

- fuse masking into the top-k selection (e.g., a Triton top-k that reads the
  block mask/keep directly, so the full-width `-inf` write disappears), or
- fuse maxima/publish/mask into fewer launches, or
- eliminate the mask when the candidate block set provably covers all valid
  positions (keep the underfill semantics).

Any fused top-k must select the **same multiset of scores** as the deployed
path (ties may reorder positions; the report's equivalence method is
`/tmp/dsv41-tests/equiv_topk*.py`, re-create it if the remote copy is absent).

## Gate 0 (before any code)

1. From the production trace, table every kernel in the decode indexer chain
   with calls/step and us/step; confirm the deployed implementation identity.
2. Read the exact contracts: `BlockIds(blocks, keep, mask)`, `DecodeInputs`,
   `index_topk=512`, `candidate_topk_blocks=2048`, `block_size=8`,
   `compressed_page_size`, underfill `-1` backfill.
3. If the whole chain is <1% of decode TPOT, REJECT with the table; do not
   write a kernel.

## Gate 1

`Δ = 1 - 1/((1-f)+f/S)` with f = chain us/step ÷ measured steady TPOT, S the
candidate/deployed ratio measured on the same shapes. <1.0% upper bound →
REJECT before coding.

## Candidate rules

- Language: triton (mask/maxima/publish are Triton already). A change inside
  mcoplib's `topk_transform_v1` is out of scope; propose it, do not build it.
- Never edit the equivalence/tolerance gates or the report's semantics; the
  candidate must reproduce selected-score multisets exactly.
- Gate 2: bs 1..15 decode graph buckets and the verify path where the indexer
  runs; any shape below 1.03x → reject; shape-guard, default to deployed.
- Gate 3: same-script e2e ≥3 rounds; <0.5% → OFF/withdraw.

## Remote execution

Host `root@10.140.158.130 -p 49152`, key `/home/tk/.ssh/id_rsa_metax`
(port 49459 deprecated 2026-12-11; new container, ephemeral rootfs — re-sync
the task workspace after a container restart).
Sync CPU-only to `/root/kda-tasks/indexer-mask-topk-c550`; source
`/root/metax_sglang/python`; KDA `/root/kda` (coordinator uploads it; if absent,
do CPU work and note the blocker). **Never start/stop/signal the 0.5.22
service.** GPU only in an announced stop window (GPU4, taskset 144-159).

## Deliverables

`docs/gate0.md` (chain table), `docs/gate1.md`, candidate + runs,
`candidates.jsonl`, `benchmark.csv`, `STATUS.md`. No fabricated numbers.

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
