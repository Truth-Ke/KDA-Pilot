# KDA Task — deployed mhc_pre plain-mode replacement (MetaX C550)

Read `task.yaml`, the report, the KDA/MetaX docs and the skill indexes:

- `/home/tk/work_new/data/dsv41_flash_metax_v0522_report.md` §10.3.6
  (mhc_pre candidate history), §10.4.5 (VERIFY: mhc candidate `_fuse_kernel`
  46.9 ms + `_stats_kernel` 15.5 ms / 20 steps = 3.1 ms/step), §10.7.1
  (candidate_034 delayed-pre REJECTED: greedy QA 9/10 changed), §11 gates.
- `/home/tk/work_new/metax_agent4kernel_all-master/SKILL_INDEX.md`,
  `/home/tk/work_new/data/AI-Infra-Auto-Driven-SKILLS/README.md`
  (`llm-torch-profiler-analysis`, `model-compute-simulation`).
- `/home/tk/work_new/data/kda-metax-latest/...` docs and MetaX-KernelWiki.

## Objective

Measure the **deployed** `mhc_pre` (env-off mcoplib path: identify the exact
kernel from source/trace) at model shapes and decide whether a **plain-mode**
(non-delayed) replacement can beat it while keeping model numerics identical.
The existing workspace `/home/tk/work_new/data/kda-tasks/mhc-pre-c550/` has
validated Triton code (`src/candidate.py`, candidate_030b: stats + fuse
kernels, formal 1.9056x vs ops/TileLang), a strict reference and harness —
reuse them, but the acceptance base here is the **deployed mcoplib kernel**,
not the TileLang baseline.

Key constraint: candidate_034's delayed-pre path changed 9/10 greedy outputs
and is rejected. This task must stay on the deployed computation order (no
delayed-pre state); any candidate must pass the **model-level QA equivalence
gate**: 10-prompt greedy QA byte-equal to env-off, or a proven tie-only
difference (selected-score multiset equal etc.). If plain-mode Triton cannot
be equivalent, record the evidence and stop.

## Gates

- Gate 0: deployed kernel identity + per-step time at M = decode buckets 1..15
  and verify 4*bs (and the graph replay path); measured on GPU1/taskset 96-111
  with the service stopped (window is open).
- Gate 1: f = deployed mhc_pre ms/step ÷ same-state TPOT (23.09 ms); Δ with
  measured S; e2e <1% -> REJECT. Operator acceptance: util floor 70%, target
  85% or 70%+ and >=5% operator-level vs the deployed kernel.
- Gate 2: full shape sweep; dispatch allowed inside measured-good shapes.
- Precision: strict per-tensor reference + model QA equivalence. Never edit
  eval reference/tolerances/A-A gate/window floor.

## Remote

Host `root@10.140.158.130 -p 49459`, key `/home/tk/.ssh/id_rsa_metax`.
Sync CPU-only to `/root/kda-tasks/mhc-pre-plain-c550`; source
`/root/metax_sglang/python`; KDA `/root/kda`. Never start/stop/signal the
0.5.22 service. GPU1 taskset 96-111; run only when mx-smi shows it free.

## Deliverables

`docs/gate0.md`, `docs/gate1.md`, `src/candidate.py`, KDA runs,
`candidates.jsonl` (util_pct + operator speedup), `STATUS.md`.

## Verified correction (2026-12-10 17:00, subagent source audit)

On the deployed C550 (TP8, W4A8, DSpark), `mhc_post_split_h` and
`hc_combine_norm` are **dead paths**: they are gated to Blackwell / SM90
(`deepseek_v4_mhc.py:521-531/584-593`). The executed path is:

- post: mcoplib `tilelang_mhc_post` (`mhc_post_tilelang_split_hidden_kernel`),
  80 calls/step, 0.234 / 0.502 ms/step at bs1 / bs15;
- combine + RMSNorm: already fused inside mcoplib `mhc_pre` (delayed-pre) via
  `MX_ENABLE_FUSE_MHC_PRE=1`; there is **no separate combine/norm launch**.

Therefore a plain-mode `mhc_pre` replacement has no launch-fusion target.
Re-scope the task to the only form with a Gate 1 bound: a **W4A8 INT8
epilogue** that fuses the ~79 combine-input `_per_token_quant_int8` calls/step
(0.23-0.40 ms/step) into the mHC path (2.0-3.8% bound). Steps:

1. Verify `MX_ENABLE_FUSE_RMSNORM_QUANT` / `_PREFILL` and the int8/pack_int8
   plumbing in `_maca_fused_pre` before writing any kernel.
2. Gate 0: env-off stage profile + `MX_ENABLE_FUSE_MHC_PRE=0` contrast; stop
   if P_cn < 0.2 ms/step.
3. Precision gates: post/quant bitwise, normalized row <=1 ULP, per-env
   determinism, >=100-prompt cross-config diff, sgl-eval GSM8K noise band,
   logprob-drift bound; if not bitwise, default REJECT / keep env OFF.
4. Prefer TileLang/mctlass extending `mhc_post_tilelang` (or a mcoplib
   escalation); Triton is only a math prototype.
