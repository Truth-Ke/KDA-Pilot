# KDA Task — DSV4 decode attention kernel on MetaX C550

You are the KDA operator agent for this workspace. Read this file, `task.yaml`,
the report, and the KDA/MetaX docs before editing.

## Read first

- `/home/tk/work_new/data/dsv41_flash_metax_v0522_report.md` — §10.4.1/§10.4.2
  (TP0 kernel tables), §10.4.3, §11 gates.
- `/home/tk/work_new/data/kda-metax-latest/CLAUDE.md`, `docs/agent-flow.md`,
  `prompts/task-workspace.md`, `platforms/docs/metax-platform.md`,
  `skills/MetaX-KernelWiki/SKILL.md` (query scripts).

## Objective

Profile-first: identify the hottest DeepSeek-V4.1 decode attention kernel(s)
(MLA/FMHA/`flash_mla`/mcoplib/MACA paths — identity must come from the
production trace, not from names) on the deployed 0.5.22 service, then decide
whether there is a configurable/tunable entry or a legal epilogue fusion
(output quant, indexer topk gather, residual add) that pays under Gate 1.

Call shape facts to verify in source: decode with DSpark runs the main model at
graph buckets bs 1..15 plus draft M=3·bs and verify M=4·bs; candidate set and
SWA tails are part of the metadata. The kernel may be called once per stage
(V4.1 has 5 stages) per step.

## Gate 0 (before any code)

1. From a production `profile_by_stage` trace, table the attention-family
   kernels by calls/step and us/step; identify the deployed implementation
   and its call site (`.../layers/attention/**`, backend selection).
2. Check for a configurable entry (mcoplib/mctlass kernel_key/attrs, Triton
   constexprs, env switches already present). If the only entry is a fixed
   prebuilt binary with no config surface, record Gate 0 REJECT with nm/grep/
   trace evidence and stop.
3. If config surface exists, enumerate the legal configs and the exact
   semantics (mask, SWA, page layout, dtype, scale) before benchmarking.

## Gate 1

Use the measured attention share f and `Δ = 1 - 1/((1-f)+f/S)` with the S you
actually measure at serving shapes. <1.0% upper bound → REJECT.

## Candidate rules

- Language: library_cpp or triton, whichever the deployed path exposes; do not
  hand-write a full fused attention from scratch in this task.
- Correctness must match the deployed attention output on real metadata
  (tokens, page tables, SWA tails), not synthetic-only shapes; never weaken
  tolerances or the A/A gate.
- Gate 2: every graph bucket bs 1..15 and verify M=4·bs; any shape below
  1.03x → reject; guard by shape, default deployed outside verified set.
- Gate 3: same-script e2e ≥3 rounds; <0.5% → OFF.

## Remote execution

Host `root@10.140.158.130 -p 49152`, key `/home/tk/.ssh/id_rsa_metax`.
Sync CPU-only to `/root/kda-tasks/decode-attn-c550`; source
`/root/metax_sglang/python`; KDA `/root/kda` (coordinator uploads it; if absent,
do CPU work and note the blocker). **Never start/stop/signal the 0.5.22
service.** GPU only in an announced stop window (GPU5, taskset 160-175).

## Deliverables

`docs/gate0.md` (kernel identity + production share + config surface),
`docs/gate1.md`, candidate + runs, `candidates.jsonl`, `benchmark.csv`,
`STATUS.md`. No fabricated numbers.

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

## Gate 0 re-open: selectable alternative backend (coordinator scope, 2026-12-10)

Scope given by the coordinator: one focused question — does the 0.5.22 tree
expose a selectable **alternative** DSV4 attention backend on MACA
(`SGLANG_DSV4_TRITON_FLASHMLA_KV`, an env / `--attention-backend` override, or
a Triton flashmla path in `deepseek_v4_backend.py`)? If yes: benchmark alt vs
deployed flash_mla at decode buckets 1..15, verify M=4·bs on GPU5 at operator
level (util/speedup), full-shape sweep, dispatch guard if only some shapes
win, and the model-level QA equivalence gate; if no, record the evidence and
stay closed.

Result (evidence `docs/gate0.md` §5, `docs/results.md` §4.3,
`runs/triton_int8_alt/ab.json`, `candidates.jsonl` candidate_005):

- An alternative **exists and is selectable, but only via int8 KV**:
  `--kv-cache-dtype int8` + `KVLayout.V4` + `SGLANG_DSV4_TRITON_FLASHMLA_KV=1`
  → `use_triton_decode` → `flash_mla_sparse_decode_triton`. The deployed bf16
  config cannot select it; `--attention-backend` is forced to `dsv4` by the
  model override (last writer wins).
- Benchmarked on the exact int8-V4 physical layout, 36 serving shapes
  (decode bs 1..15, draft M=3·bs, verify M=4·bs), graph replay ABBA:
  operator speedup **0.068–0.413×** (median 0.164), alt util **0.30–0.74 %**
  of the roofline, **0/36** above the 70 % floor, **0/36** accepted.
- Outputs agree with the deployed int8 kernel to max_abs 4.88e-4 on every
  shape; the Triton kernel is SM120-oriented and does not exploit MACA MMA.
- **Decision: reject** — no shape wins, so no dispatch guard can admit
  anything; the model-level QA gate was not run (requires int8 KV and a
  coordinator-owned service restart). The deployed flash_mla path remains the
  only viable operator; the mcTlass rewrite escalation stands.

Window state updated: the 16:10 closing message was **cancelled**; the window
remains open indefinitely and GPU5 / taskset 160-175 are free. The service was
never started, stopped or signalled by this task.
