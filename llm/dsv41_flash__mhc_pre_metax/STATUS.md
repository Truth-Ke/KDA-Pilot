# STATUS — mhc-pre-plain-c550

Updated 2026-12-10 (follow-up round + 23:05 acceptance update). State:
**bitwise INT8 epilogue validated; Gate 3 requested (single-switch E) with
the fused post+next-pre prototype prepared as follow-up F; integration
proposal written, not applied.**
Two earlier negative directions remain recorded, and the vendor fused-quant
path stays OFF. The 0.5.22 service was
stopped by the coordinator throughout; this operator never started, stopped or
signalled it. (The task was re-scoped mid-window by the coordinator; both the
original plain-mode direction and the re-scoped pre/post quant-fusion target
are recorded below.)

## What was delivered

1. **Deployed identity + Gate 0/1** for the env-off mHC path from source and
   the production trace (`docs/gate0.md`, `docs/gate1.md`): mcoplib
   `mhc_pre` (deepgemm TF32 `MacaHcPrenormGemm` + `mhc_pre_big_fuse_ext_kernel`,
   delayed contract) and mcoplib TileLang `mhc_post_tilelang_split_hidden`;
   combine+norm is already inside `mhc_pre` under `MX_ENABLE_FUSE_MHC_PRE=1`;
   `mhc_post_split_h` / `hc_combine_norm` are Blackwell/SM90-gated dead paths.
2. **Per-step shares** (production TP0 trace, VERIFY stages segmented by the
   79 `_fuse_kernel` calls/step): mhc_pre 79 calls, post 78 calls
   (0.23/0.49 ms/step at bs=1/bs=15), combine-input `_per_token_quant_int8`
   79 calls (0.38/0.40 ms/step), **P_cn = 0.61/0.89 ms/step** (2.64%/3.85% of
   the 23.09 ms TPOT) — above the 0.2 ms/step stop.
3. **Plain-mode Triton candidate** (candidate_036 = candidate_030b + a real
   launcher-cache `M`-specialization fix): validated against the strict FP32
   golden on all shapes after the fix; full 34-shape graph sweep vs the
   deployed mcoplib delayed and plain contracts with util/speedup per shape.
   Verdict: **REJECT for the model path** — the deployed model uses the
   delayed-pre contract and plain mode changes the collapse coefficients by
   mean |Δy| ≈ 0.6 (y scale ≈ 0.8), far beyond the ~1e-4 perturbation that
   already flipped 9/10 greedy outputs in candidate_034. Util floor is met
   only at M ≥ 4096 (70.9–72.9%), so a guard would disable every TPOT shape.
4. **Re-scoped quant fusion evaluated**: `MX_ENABLE_FUSE_RMSNORM_QUANT` /
   `_PREFILL` exist, default off, production off. The installed mcoplib
   (0.4.15+g28d5782) returns 4 values from quantized `mhc_pre` while the
   deployed model expects 5/6 → enabling the flags would crash. The fused
   INT8 output is **not bitwise** equal to the separate quant (3.4–6.6% of
   elements ±1 LSB; scales 0.30–0.38% off) and saves only ~1.15% of TPOT
   (measured 1.05x per call). Verdict: **REJECT / keep env OFF**
   (`docs/quant_fusion.md`).
5. **Formal KDA run_001** (candidate_036, baseline = deployed mcoplib plain):
   build OK, validate pass (margins 0.1451/0.0593/0.7937/0.7018;
   `baseline_golden_pass=false` recorded), benchmark OK — main 1.084x,
   guard_m1 1.084x, guard_m128 1.079x, prefill 1.560x, A/A ≤0.53%, clocks
   1500→1500, weighted 1.319 (recorded, not the acceptance). Evidence:
   `evidence/run_001/` (both benchmark attempts preserved).

## Candidate bug fix (important for the deployed candidate too)

The precompiled stats-launcher cache key omitted `M`. Triton specializes
integer arguments (`M==1` constant-folds, `M%16==0` enables vectorized
addressing), so a process that compiled M=1 first could reuse that binary for
other M and silently compute wrong rows. Diagnosed in this window: an
ascending sweep (M=1 first) corrupted M=2..15 (comb error ~1.0, y 2.6–5.8,
non-repeatable); the old frozen order (M=10 first) masked it. Fixed in
`src/candidate.py` (key now includes M), re-validated: M=1..64 match the FP32
golden (post/comb ≤ 3.3e-6, y ≤ 0.0156), graph replay bitwise equals eager.
**The deployed `mhc_pre_candidate.py` (candidate_034) carries the same
omission** and must be fixed before any future served A/B; it does not change
the candidate_034 QA verdict (the projection-numerics diagnosis stands), but
it makes the candidate order-dependent at new shapes.

## Gates

| gate | result | evidence |
|---|---|---|
| Gate 0 (re-scoped target) | **PASS** — identity + P_cn 0.61/0.89 ms/step | `docs/gate0.md` |
| Gate 1 (re-scoped) | vendor fused quant **REJECT** — realized Δ 1.15–1.17% (above the 1% line, below the 2.0–3.8% target; precision/contract/util blockers); combined post+quant bound 3.85% (S→∞)/1.93% (S=2), needs a new bitwise kernel | `docs/gate1.md` |
| Gate 1 (plain, closed) | bound passes (Δ 2.63–4.33% vs delayed) but dispatch/QA moots it | `docs/results.md` §2 |
| Gate 2 (plain) | full 34-shape sweep; eligible only M≥4096 (70.9–72.9%); M=384 regression → fallback band; guard table recorded | `docs/dispatch_table.md`, `docs/roofline.csv` |
| Gate 3 / model QA | **blocked** — service must stay stopped; no served A/B, ≥100-prompt diff, GSM8K or logprob drift possible in this window | `docs/quant_fusion.md` §6 |

## Blockers (no fabrication; recorded as such)

1. Served env-off stage profile, `MX_ENABLE_FUSE_MHC_PRE=0` served contrast,
   and all model-level precision gates require a coordinator-run service
   window. Not run.
2. Installed mcoplib version skew: quantized `mhc_pre` returns 4 values;
   the deployed model code expects 5/6. Integration is impossible until the
   library matches the model (or a task-workspace kernel is written).
3. GPU co-tenancy: one attempt found GPU1 occupied by another agent's
   `all_reduce_perf`; no timing from that period is used. All reported runs
   had mx-smi 0% / 859 MiB before and after.

## Next steps (for a future window)

1. Resolve the mcoplib version skew (upgrade to the contract the model
   expects) before any fused-quant flag flip.
2. Write a **bitwise** INT8 epilogue (reproduce `per_token_quant_int8`
   exactly: BF16-rounded amax, absmax/127, same reciprocal/rounding) and a
   bitwise faster post kernel; target the combined 3.85% bound, then run the
   model-QA gates (≥100 prompts, GSM8K noise band, logprob drift) in a
   coordinator service window.
3. Fix the launcher-cache key in the deployed candidate_034 file if any
   future candidate A/B uses it.
4. Plain-mode Triton remains a validated reference implementation, not an
   integration candidate for this model.

## Key evidence

- `evidence/graph/graph_sweep.json` (34 shapes), `graph_extend.json` (M=176/2539),
  `device_times.json`, `fused_quant_ab.json`, `qa_equivalence.json`
- `evidence/trace/1796883584.064799-TP-0-DECODE.trace.json.gz`
- `evidence/run_001/` (build/validate/benchmark, hash chain, attempts)
- `docs/gate0.md`, `docs/gate1.md`, `docs/quant_fusion.md`, `docs/results.md`,
  `docs/dispatch_table.md`, `docs/roofline.csv`, `candidates.jsonl`,
  `benchmark.csv`


## Follow-up round (2026-12-10): bitwise INT8 epilogue implemented

- `src/mhc_pre_epilogue.cu` + `src/mhc_pre_ext.py` (cucc build in
  `scripts/build_ext.sh`): vendor DeepGEMM projection unchanged + our epilogue
  reproducing the deployed big-fuse arithmetic and adding the W4A8 INT8/pack
  quant; returns the model's expected 5/6-value contract, bypassing the
  installed mcoplib 4-value quantized return.
- **Bitwise at 35 shapes (1…16384)**: post, comb, pre_mix_out, BF16 rows,
  INT8 + scale, packed data + embedded scale all exact vs the deployed
  `mhc_pre(none) + per_token_quant_int8(_pack)`; graph replay equals eager
  bitwise at M=4/60/2539/4096. Evidence: `evidence/graph/bitwise_v5.json`,
  `bitwise_gate2.json`.
- **Performance**: replaced family (big-fuse + quant) 1.33–1.46x; per-step
  2.45% of TPOT at bs=1 and **2.54% at bs=15** (79 calls, TPOT 23.09 ms),
  above the re-scope's 1.93% (S=2) target. Evidence: `perf_v1.json`.
- **Utilisation floor not met**: replaced-family util ≈1% (M=4), 14.6%
  (M=60), ≈49% (M≥384) at 1358 GB/s; optimization directions recorded
  (more warps / tokens per CTA, 32-byte loads, optional rows-write skip).
- **Post replacement**: bitwise with explicit FMA but 0.34–1.00x — recorded
  negative, deployed post kept.
- **Precision gates**: post/quant bitwise and norm bitwise (stronger than
  ≤1 ULP) pass; ≥100-prompt, GSM8K, logprob gates need the coordinator's
  service window (blocked, not run).
- **Integration**: `docs/integration_proposal.md` — env-gated model patch
  (`SGLANG_OPT_MHC_PRE_BITWISE_EXT`), verification plan (10/100-prompt,
  GSM8K, logprob, Gate 3), rollback. Not applied; the service was never
  started/stopped/signalled.
- New record: `mhc_pre_bitwise_int8_epilogue` in `candidates.jsonl`;
  full details `docs/bitwise_epilogue.md`.

## Close (2026-12-10): deliverables (A)/(B), profiling, binding gate

- **Deliverable (A) — hardware-utilisation reflection with profiling**:
  `docs/hardware_utilization.md`. Profiled the epilogue on GPU1 with
  torch-profiler launch metadata + `llm-torch-profiler-analysis` +
  `mx-smi` AP/HBM sampling (`scripts/profile_ext_capture.py`,
  `scripts/sustain_ext.py`; evidence `evidence/graph/prof_ext_int8/`,
  `evidence/graph/prof_ext_pack/`). Findings: 110 regs/thread,
  10,384 B dynamic SMEM → **6 CTAs/AP, 38 % occupancy, SMEM-capacity
  bound**; at M=4096 **634 GB/s at 96 % AP usage** (HBM sampled
  638.6 GB/s) — the **APs are the limit, HBM is not saturated** (same-host
  copy floor 1.90 TB/s); at M=60 **196 GB/s, 51–53 % AP duty**, one
  17.8 µs latency chain for all 4–60 tokens. Underused: SMEM staging
  instead of registers, the second 64-lane wave idle during the collapse,
  no async copy/prefetch, no MMA (excluded by the bitwise order), no
  thread-block clusters or PDL on MACA, no Hopper-style warp
  specialisation; MCCL hardware queues are not applicable. Per-token time
  is flat from M=384 (3.7 CTAs/AP) to M=4096 (86.9–89.0 ns), so occupancy
  alone is not expected to close the gap to 70 %.
- **Deliverable (B) — KDA experience report**: `docs/kda_experience.md`.
  Sections: task/result summary; what KDA did well (Gate 0 from trace,
  shape sweep catching the launcher-cache M bug, Gate 1 stopping the
  vendor fusion, record discipline); 9 concrete shortfalls with commands,
  symptoms, approximate cost and evidence paths (plain-mode contract,
  mcoplib 4-vs-5/6, launcher cache, cucc env, pack padding / INT8
  rounding / double literal, event-unit ms, GPU co-tenancy, Gate 1
  formula, blocked model gates); critical review of MetaX-KernelWiki with
  page/query examples (accurate: memory hierarchy, C550 family table,
  async-copy, vectorized loads, launch-bound; missing: MACA
  feature-availability matrix, measured C550 bandwidth envelope,
  profiling-tool acquisition, query "not covered" signal); concrete
  improvement suggestions.
- **Binding gate outcome**: operator acceptance requires the 70 %
  roofline util floor. Measured 46.3–49 % at prefill and 14 % at decode;
  the profiling shows an AP-side throughput limit that the bitwise
  contract prevents removing (no split-token reductions, no MMA
  collapse). The re-scope Gate 1 target was met (2.45–2.54 % >
  1.93 %), operator speedup 1.33–1.46x, all operator precision gates
  bitwise. Model QA remains blocked by the stopped-service rule.
  **Decision: REVISE / keep env OFF / close**, with
  `docs/integration_proposal.md` on file. `task.yaml` status is
  `closed_revise_util_floor_unmet_model_qa_blocked`. No further
  candidate is justified without a coordinator service window or a policy
  decision on the util floor.
- Candidate record updated with the profiling fields and revised
  escalation (`candidates.jsonl`, `mhc_pre_bitwise_int8_epilogue`).
- Service never started/stopped/signalled; every timed run had mx-smi
  0 % / 858–859 MiB on GPU1 before and after.
- **Addendum (quant-fusion lens)**: `docs/quant_fusion_lens.md` records the
  five-class check against the deployed model source: the only fusion
  adjacent to this operator is combine+RMSNorm+per-token INT8/pack quant
  (implemented, bitwise); SiLU-mul+quant is already fused in the C550 MoE
  runner (`fused_silu_mul_dq_mask_quant`); MoE align+quant lives in the
  DeepEP dispatcher (`per_token_quant_int8_pack`); KV dequant is
  reader-side in the attention backend. The remaining adjacent fusion is
  post + next combine/norm/quant (catalog row; not taken because the
  bitwise post is slower and the CUDA fused paths are SM90-gated here).
  `docs/hardware_utilization.md` now carries a short "skill-informed
  method" provenance table (llm-torch-profiler-analysis,
  llm-pipeline-analysis + fuse-overlap catalog, model-compute-simulation,
  maca_operator_skill, vllm-baseline-hotspot-analysis, metax_atomic_skills,
  MetaX-KernelWiki). No new candidate; no GPU run.
- **Scope rule (binding)**: KDA operator work is single-instance only.
  PD disaggregation, CP, DCP, disaggregation and Mooncake paths are out of
  scope; `MX_ENABLE_PREFILL_COMPRESSED_KV_REUSE` is PD/CP-gated and
  withdrawn (its reuse key requires `is_cp_active`, remote
  `deepseek_v4_backend.py:4523-4526`). The mHC candidate and the KV Gate 0
  below are single-instance.
- **Gate 0 (read-only) — KV dequant/cast/copy fusion, single-instance
  prefill sparse path**: `docs/gate0_kv_dequant_fusion.md`. Result: the
  deployed production KV is BF16; the sparse prefill dispatch takes the
  BF16 branch and `MX_OPT_DSV4_PREFILL_ATTN=True` (default) runs
  `_dsv4_run_bf16_sparse_prefill_attention_v2`, where
  `kv.flatten(0,1).contiguous()` is a view and `flash_mla_sparse_fwd`
  consumes the paged BF16 cache directly. Both EXTEND windows in the
  production trace contain **zero** dequant/gather-requant/cast kernels;
  the only KV-side separates are `_set_k_bf16_triton_kernel`
  (0.099/0.370 ms/step) and the indexer's int8 path (0.306/5.582 ms/step,
  with dequant already fused into `mqa_logits_dense_kv256<Int8MqaPolicy>`).
  The `dequantize_k_cache_paged` machinery is only for non-BF16 KV and
  already fuses dequant+cast+layout at the store; V41 FP8/FP4 is
  SM100-gated, Q8KV8 SM90-gated. **CLOSED — no opportunity.** The
  independent quant-fusion audit (verified 2026-12-10) confirms: main KV is
  BF16 (no int8 store/dequant); the only KV quant is the already-fused FP4
  fake-quant of compressed latents (88 calls / 0.32 ms). Do not start a
  candidate. No GPU run, no service control.
- **Bitwise mHC pre INT8 epilogue — switched back as the primary
  direction** (`docs/bitwise_epilogue.md`). The vendor fused path's
  non-bitwise arithmetic is documented in §2.1: `__float2int_rn` (RNE),
  pre-BF16 amax and a `1.1920929e-7` floor, versus the deployed
  post-BF16 amax / `1e-10` floor / half-away rounding; measured 3.4–6.6 %
  of int8 elements ±1 LSB and 0.30–0.38 % scale rel. The installed
  mcoplib 4-vs-5/6 return contract is handled by `src/mhc_pre_ext.py`
  (§2.2): the wrapper returns the model's 5/6 values and never calls the
  installed quantized path. Gate 1 accounting reconciled (§4.1):
  quant-only share 1.65–1.73 % (the vendor path moves ~1.15 %, non-bitwise)
  vs replaced-family share 8.32–8.58 % (realized 2.45–2.54 % at
  S=1.33–1.46x). No new run needed; evidence already in
  `evidence/graph/bitwise_v5.json` and `perf_v1.json`, candidate record
  updated with `vendor_mismatch`/`contract`/`gate1_accounting`.
- **Official API contract resolved (2026-12-10, GPU1, service stopped)**:
  `docs/official_api_contract.md`. Source tree
  (`mcoplib/mhc.py:133-330` + `include/mhc_pre_big_fuse.h`) defines
  **5** returns for `int8` and **6** for `pack_int8` via
  `quant_scales`/`output_rms`/`output_quant_int8`. The installed native op
  (`0.4.15+g28d5782`) pybind signature ends at `quant_scales` — it has no
  `output_rms`/`output_quant_int8` — so the installed wrapper returns 4;
  this is a build/version gap, not a Python bug. The official 5/6 API
  would need an mcoplib upgrade (coordinator action; not a vendor patch).
  35-shape comparison (`scripts/official_api_compare.py`,
  `evidence/graph/official_compare/official_compare.json`): official
  post/comb/pre_mix_out bitwise; official INT8 **1.64–6.20 %** of elements
  ±1 LSB, official pack **1.70–6.35 %**, scales **0.146–0.389 %** rel;
  official `output_rms`/`output_quant_int8` not exposed; the workspace
  wrapper is **bitwise 35/35**. The official quantized API therefore cannot
  replace the wrapper under the §11.4 precision gate; keep the wrapper.
- **McFlashInfer hardware comparison added**:
  `docs/hardware_utilization.md` §10 (b128 BSM/predicated load-store,
  8×128 B `permuted_smem` swizzle, cp.async/prefetch, int8 vectorization,
  64-lane norm caution, xcore1004 vs xcore1000/1500). Read-only reference;
  `flashinfer` not installed. The features are either already covered by
  the 16 B `uint4` width or would trade the SMEM-capacity-bound occupancy
  and the bitwise mapping for no proven gain.
- **Gate 3 request prepared**: `docs/gate3_request.md` — candidate env
  `SGLANG_OPT_MHC_PRE_BITWISE_EXT=1`, deployed-config baseline, same-script
  ≥3 rounds, expected TPOT −2.45/−2.54 % (bs=1/15), greedy QA byte-equal
  expected, GSM8K noise band/logprob drift, rollback by unsetting the env.
  Coordinator runs the service; the util floor remains NOT MET and e2e is
  Gate 3 evidence only. The 35-shape run used GPU1 only (mx-smi 0 % /
  858 MiB before and after).

## 2026-12-10 23:05-23:15 — acceptance update + fused post/next-pre Gate 0/1

- **Acceptance updated (user, binding)**: the ≥70 % roofline floor is
  relaxed and no longer a standalone veto (still reported and improved);
  stop after 90 min without an operator-level gain; a candidate with e2e
  gain ≥0.5 % is a success (keep it, start the next optimisation), else
  record a negative result and change direction. e2e = baseline
  (`start_0522.sh` as-is, every candidate env OFF) vs candidate (exactly
  one operator/env ON), same script; multiple switches need individual
  ablation + an A/A noise band. The service is coordinator-run; this
  session never starts/stops it.
- **Fused post + next combine/RMSNorm/INT8 prototype**
  (`docs/gate0_post_next_pre_fusion.md`): post+collapse kernel → vendor
  `tf32_hc_prenorm_gemm` (bitwise) → collapse-fed epilogue. The post
  kernel keeps the deployed FMA/BF16 arithmetic and also writes the
  BF16-rounded 4-term collapse; the epilogue reads H instead of 4H for the
  square sum and fuses the same INT8/pack quant. **35/35 shapes
  `torch.equal`** on every verifiable output (pack unpacked INT8 skipped:
  the installed 4-return op has no `output_quant_int8`);
  `evidence/graph/post_next_pre_final_tmpl.json`.
- **Measured (GPU1, same-run three arms, device medians, 10 iters)**:
  family us/call (deployed / ext-only / fused): M=4 27.39 / 20.10 / **17.66**;
  M=60 32.77 / 26.11 / **23.30**; M=176 48.38 / 40.58 / **36.35**;
  M=384 81.92 / 67.46 / **62.85**; M=2539 504.2 / 445.8 / **383.0**;
  M=4096 829.2 / 732.3 / **613.9**. Fused family 1.30-1.55x vs deployed
  and 1.07-1.19x vs ext-only. Gate 1 estimate 3.33 %/3.24 % TPOT
  (bs=1/15), +0.83 %/+0.96 % over ext-only. The post mapping is split at
  M=60 (128 threads/4 hidden vs 128/8) and the epilogue has two
  instantiations so the ext-only path's code is unchanged
  (`evidence/graph/bench_3arm_tmpl.json`).
- **Gate 3 request rewritten** (`docs/gate3_request.md`): A/A baseline
  rounds + noise band; E = `SGLANG_OPT_MHC_PRE_BITWISE_EXT=1` only
  (expected +2.28-2.54 % TPOT); E+F = E +
  `SGLANG_OPT_MHC_POST_NEXT_PRE_FUSED=1` as an incremental single-switch
  ablation (expected +0.83/+0.96 % over E). F needs the cross-layer
  post(L)→pre(L+1) call-site patch and is only submitted after E passes.
  Rollback by unsetting the env(s); no code removal. Candidate records:
  `mhc_pre_bitwise_int8_epilogue` (now `gate3_requested`) and
  `mhc_post_next_pre_fused`.
- **GPU discipline**: all runs on GPU1 (`CUDA_VISIBLE_DEVICES=1`,
  taskset 96-111) with mx-smi 0 % / Available before and after; no other
  GPU, no process stacking, no service control.

## 2026-12-11 — second Gate 3 window (idxmask) + e2e lessons

- **Second Gate 3 window started, owned by idxmask** (service start/stop and
  bench). This session stays off GPU and off the service for the whole
  window; only CPU-only documentation/analysis.
- **e2e lesson 1 (binding)**: the GSP decode/prefill chunk is **m=8368**,
  not 8192. Candidate shape guards / workload definitions must cover the
  actual 8368-token chunk (plus bs=1/15 and the 176/2539 EXTEND shapes).
  The operator is validated M=1..16384; the risk is a power-of-two gate.
- **e2e lesson 2 (binding)**: token-trajectory or speculative
  acceptance-length differences can fabricate large throughput/TPOT gains.
  Judge only paired runs with the same seed; verify token identity (or use
  `output_len=1` / greedy token-identical) before accepting a throughput
  delta, and record acceptance length + output token counts per round.
- `docs/gate3_request.md` and `docs/gate3_window_checklist.md` updated with
  both rules; `task.yaml`/memory carry them for the next Gate 3 request.

## 2026-12-11 — policy 12: activation proof + shape coverage (binding)

- **New binding rule** (`/home/tk/work_new/data/e2e_activation_and_coverage.md`,
  policy 12): every candidate must submit an **activation plan + shape
  coverage table** before its next e2e — enablement, activation proof
  (counter/log, `/proc/<pid>/maps`, or marker trace), serving shapes
  enumerated from the server-side `#new-token` (benchmark request length !=
  server token count; 8192 -> **8368**), and fallback paths + hit counts for
  uncovered shapes. **Gate 3: each arm must prove activation before it
  runs**; baseline zero hits, candidate hits the expected shapes; an
  unactivated arm is invalid — stop and fix the guard, never judge on it.
- **Applied to mhcplain** (task.yaml `activation_and_coverage`,
  `docs/gate3_request.md` "Activation plan and shape coverage",
  `docs/gate3_window_checklist.md` "Activation gate"):
  - E: `SGLANG_OPT_MHC_PRE_BITWISE_EXT=1` + debug env
    `SGLANG_OPT_MHC_PRE_BITWISE_EXT_DEBUG=1`; F later adds
    `SGLANG_OPT_MHC_POST_NEXT_PRE_FUSED=1`.
  - Proof: `MHC_EXT_HIT m=<tokens> count=<n>` (first hit per shape and every
    1000th) from `src/mhc_pre_ext.py`; F adds `MHC_FUSED_HIT`; maps show
    `mhc_pre_epilogue.so`; fallbacks log `MHC_EXT_FALLBACK`/
    `MHC_FUSED_FALLBACK`; baseline zero hits.
  - Coverage: 4, 60 (VERIFY bs=1/15), 176, 2539 (EXTEND), **8368** (server
    `#new-token`, 8K GSP chunk) all covered by E; F uses the fused path for
    M<=60 and the deployed post + E epilogue for 176/2539/8368. Out-of-range
    (>16384) or model-gate-ineligible calls fall back and are counted.
  - `src/mhc_pre_ext.py` gained the env-gated per-shape hit counter
    (default OFF; no output effect). No GPU run; the idxmask/S2 windows
    continue without this session.
- **2026-12-11 — `docs/kda_experience.md` updated** (CPU-only, 753 lines): KDA usage experience + 21 concrete cases (Gate 3 m=8368 activation miss, benchmark request length != server #new-token, prefix-cache learning, cross-session/service windows, zombie pidfile/curl/VMM, subreaper supervisor/pidfile, host OOM/single-NUMA, context compaction), MetaX-KernelWiki review (mcoplib/McFlashInfer gaps), mcoplib 0.4.15 + McFlashInfer source experience, KDA/Wiki improvement suggestions. No GPU/service action.

## 2026-12-11 — PID/zombie hygiene rules (coordinator, immediate)

- Deployment entry `/root/metax_sglang_start_0522.sh` patched (backup
  `.bak-20261211-zombie`): start reads `/proc/<pid>/stat`, removes a stale
  pidfile when its PID is `Z`, and continues; status reports `== zombies ==`
  (395 at 2026-12-11; PID 1 is `sleep inf` and does not reap). The
  source-tree `/root/metax_sglang/start_0522.sh` is stale — windows must use
  the root entry only.
- Window rules: `ACTION=status` (pidfile/port/health/zombies) ->
  `ACTION=stop` -> `ACTION=start` -> `ACTION=status`; a `Z` pidfile means
  just start (no `kill -0`/`kill`); never kill a zombie and never restart
  the container (coordinator only); after a crash: status (record zombie
  delta) -> stop -> start; record zombie counts per arm in
  `docs/gate3_result.md`.
- Applied to `docs/gate3_request.md` (service lifecycle section),
  `docs/gate3_window_checklist.md` (service lifecycle + decision tree),
  `docs/gate3_result.md` (lifecycle log + zombie fields), `task.yaml`
  (`target.service_lifecycle`, status note). CPU-only; S2 window untouched.

## 2026-12-11 — E-arm activation feasibility re-check (read-only)

- Read-only service-host check for the E arm (no GPU job, no service action):
  - Deployment entry `/root/metax_sglang_start_0522.sh` present (15230 B,
    Dec 11 11:16); the source-tree copy is still the old 14927 B version.
  - Model `/root/metax_sglang/python/sglang/srt/models/deepseek_v4_mhc.py`
    has only the old plain candidate hook (`SGLANG_OPT_MHC_PRE_CANDIDATE`,
    `quant_mode == "none"`, `mhc_pre_candidate.py`);
    `SGLANG_OPT_MHC_PRE_BITWISE_EXT` is **absent**.
  - `.../layernorm/mhc_pre_ext.py` is **absent**; the wrapper is not
    deployed. The `.so` is at
    `/root/kda-tasks/mhc-pre-plain-c550/build/mhc_ext/mhc_pre_epilogue.so`;
    the wrapper now supports `SGLANG_OPT_MHC_PRE_BITWISE_EXT_LIB` to point
    at it (its default relative path is wrong in the service tree).
  - The 2026-12-11 00:54 log's `#new-token` top values are 64, 100, 123,
    176, 370, 553, 727, 730, 879, 6505, ... (prefill chunks; 8368 is the
    8K GSP case). The per-arm counter must match the arm's distribution,
    not a fixed list.
  - `curl` is absent; GPU1 shows 60413/65536 MiB at 0 % (service running
    under the idxmask window).
- Conclusion: the E arm is **not activatable yet**. Before it: deploy
  `src/mhc_pre_ext.py` (with `_note_hit` + the LIB override), apply the
  model hook, verify the `.so` and envs, and keep the plain-candidate and
  idxmask envs OFF. A missing item makes the arm invalid (policy 12). The
  Gate 3 request/checklist/result template carry the pre-arm checks. No
  service/GPU action.

## 2026-12-11 — E-arm patch tool readiness (CPU-side)

- Added `scripts/e2e_patch.py` (sha256 02c95304…): `--apply` deploys
  `src/mhc_pre_ext.py` (sha256 32392424…) to
  `.../sglang/kernels/ops/layernorm/`, adds
  `SGLANG_OPT_MHC_PRE_BITWISE_EXT = EnvBool(False)` and the env-gated model
  hook (default OFF), backs up the model/environ/wrapper, py_compiles, and
  writes `runs/e2e_patch/manifest-*.json` with sha256 + the exact
  baseline/candidate launch commands. `--check` verifies hook/envbool/
  wrapper/.so/py_compile; `--revert` restores the backups and removes a
  wrapper created by the patch. It refuses to apply while
  `sglang.launch_server` runs (unless `--force` is explicitly authorized).
- Verified on a **local copy** of the service files: apply → READY, revert
  → the original state (NOT READY), py_compile OK. No remote tree change;
  the idxmask service is untouched.
- Current hashes: wrapper source 32392424…, remote `.so` b5e0de11…,
  model f360f778… (pre-patch), environ 5bf8909b…. At window start
  (authorized, service stopped): `e2e_patch.py --apply` → `--check` READY
  → start baseline (all candidate envs OFF) → prove zero hits → A/A → E.
  The checklist/request/result template carry the exact pre-arm checks.

## 2026-12-11 11:30 — subreaper supervisor lifecycle change

- The deployment entry now defaults to `SGLANG_USE_SUBREAPER=1`
  (`/root/kda-tasks/tools/subreaper_exec.py`, `PR_SET_CHILD_SUBREAPER`):
  without it each stop leaked ~19 zombies (one per TP rank); with it the
  single-test showed no-supervisor +1, supervisor +0, whole-group TERM +0.
- The pidfile now holds the **supervisor PID**; the real service is its
  child. Activation checks must use
  `pgrep -f 'python -m sglang.launch_server'` for
  `/proc/<pid>/environ|maps`; `ACTION=status`'s pidfile line is the
  supervisor and `ps --ppid <pidfile-pid>` shows the service.
- If start fails on the supervisor (exec/prctl), fall back with
  `SGLANG_USE_SUBREAPER=0 ACTION=start ...` and record it in
  `docs/gate3_result.md`.
- Updated `docs/gate3_request.md`, `docs/gate3_window_checklist.md`,
  `docs/gate3_result.md`, `task.yaml` (`service_lifecycle.supervisor`,
  `status_note_subreaper_supervisor`), `scripts/e2e_patch.py` (service-child
  `pgrep`, pidfile check in `--apply`, supervisor env in the launch
  commands; new sha256 02c95304…), the candidate records and this memory.
  No service/GPU action; the coordinator is validating start/stop.

## 2026-12-11 ~12:20 — E-arm window blocked: service host unreachable

- A/A-1 start at 11:55; model load progressed to 24/46 shards by 12:14:17
  (service child 519187 state S, supervisor 519185, zombies 417→419).
- At ~12:16 the ssh port 49459 stopped responding: the health poll died
  with exit 255 ("Connection closed by remote host"), then direct ssh and
  TCP port checks timed out. **No stop/restart was performed**; the start
  script's timeout only exits 1 (setsid nohup service continues) if the
  host is up. The session cannot reach the host to run the pre-check/bench.
- A background connectivity/status retry (30 min) is running. If the host
  returns with the service loading/healthy, resume baseline zero-hit
  pre-check + A/A-1; if the host/container restarted (processes gone), the
  coordinator's restart policy applies and a fresh load/baseline is
  required. **Do not restart the container from this session.**
- Evidence before the block: patch apply READY (manifest 11:52), wrapper
  deploy manifest 12:07 (dump marker; wrapper sha f083b6ce…), frozen
  config `runs/gate3/config.json` (start script sha cfdc4314…), bench/
  trigger/record scripts synced. No arm raw data: no bench ran.

## 2026-12-11 12:18 — coordinator: 49459 test container lost; all remote ops paused

- Coordinator notice: the **49459 test container** is unreachable (~12:18,
  ping/TCP fail). The same host's **49300** port and the 0.5.21 service are
  unaffected — **do not touch 49300**.
- All remote operations stopped: the ssh connectivity retry loop, the start
  command and the health poll were terminated. **No service start/stop, no
  remote tree changes, no container restart.** The mhcplain window is
  paused; **no bench data was produced**.
- Evidence already on disk before the pause: patch apply manifest 11:52
  (service tree hook/EnvBool/wrapper), wrapper deploy manifest 12:07 (dump
  marker), frozen config `runs/gate3/config.json` (start script sha
  cfdc4314…), bench/trigger/record scripts synced. No arm raw JSON.
- Awaiting coordinator confirmation that 49459 is restored before any
  further remote action. 49300 is out of scope for this session.

## 2026-12-11 ~12:40 — 49459 container restarted; new SSH 49152; still paused

- Coordinator: the old **49459** container was restarted; the new SSH port is
  **49152** (`root@10.140.158.130`, same key). The new container rootfs is
  temporary: `/root/metax_sglang`, `/root/kda-tasks`, `start_0522.sh` are
  gone; 0 zombies, 8 GPUs present, the `/mx-data` model is present.
- The coordinator is redeploying `/root/metax_sglang` from the local
  `release/v0.5.22` tree and rebuilding the start script, then the baseline.
  **All sessions remain paused**: no 49459, no 49300, no self-deploy or
  service start; wait for the coordinator's **go**.
- Impact on this task: the old container's `/root/kda-tasks` artifacts
  (patch apply/deploy manifests, frozen `runs/gate3/config.json`, the built
  `.so`) are lost with the rootfs. The local workspace still has `src/`,
  `scripts/`, `docs/` and the operator evidence (`evidence/graph/`). After
  go: re-sync the workspace to `/root/kda-tasks/mhc-pre-plain-c550`, rebuild
  `build/mhc_ext/mhc_pre_epilogue.so` with cucc, re-run
  `e2e_patch.py --apply` on the fresh release tree, re-freeze the new start
  script sha256/config, then restart the A/A-1 baseline. No remote action
  until go; no container restart from this session.

## 2026-12-11 — host OOM / single-NUMA membind rule (policy §8)

- User report: around 03:00 the host kernel OOM killer killed all processes;
  the task `kezengxiang-muxi-dsv41-flash-w4a8-8card5-worker-0` had bound
  memory to a **single NUMA node** and exhausted node2. This is the likely
  risk background for the 49459 container loss/restart.
- Rule (immediate): no `numactl --membind=<single node>` for service or
  bench; CPU `taskset` may stay; single-node cgroup limits must be relaxed
  before TP8. Pre-start record `numactl --hardware`,
  `/sys/fs/cgroup/memory.max`, `free -g`, `/proc/pressure/memory`; during
  the arm `numastat -m` / `numastat -p <pid>`, stop adding load at <10 %
  node margin, stop the arm on dmesg oom-kill. After a host OOM audit
  container/49300 (read-only; do not operate 49300)/zombies/GPU/tree; only
  the coordinator restarts; KDA sessions never restart the container.
- Script audit: `scripts/` has **no** `numactl`/`--membind`;
  `remote_graph.sh` uses `taskset -c 96-111` only (CPU affinity, allowed).
  Applied to `docs/gate3_request.md`, `docs/gate3_window_checklist.md`,
  `docs/gate3_result.md`, `task.yaml` (`target.memory_numa_hygiene`).
  No remote action; paused until the 49152 go.

## 2026-12-11 16:15 — new baseline healthy; start-timeout/port rules

- New 49152 baseline healthy at 16:15 (supervisor 5986 / server 5988,
  health 200, greedy "The capital of France is" -> " Paris."); no MHC env,
  launch log 0 `MHC_EXT_HIT`; `.so` rebuilt hash `b5e0de11…` (same as old).
- Start wrapper may return nonzero/124 after health 200 (seen at 16:15).
  For E/A-A-2: do **not** repeat `ACTION=start`; independently check
  `/health=200` and `pgrep -P <pidfile-pid> -f sglang.launch_server` has a
  child; both present -> start succeeded.
- Operational port: `scripts/remote_kda.sh` and `scripts/remote_graph.sh`
  49459 -> **49152**; `task.yaml` `host_port` -> 49152. 49459 is
  deprecated; historical doc/evidence references describe the old
  container. Service remains remote 127.0.0.1:30000.
- Frozen `runs/gate3/config_baseline.json`: start sha
  `03bb85b3…`, `.so` `b5e0de11…`, wrapper `f083b6…`, e2e_patch
  `852adb20…`, bench `f3727d…`; cgroup memory 421/640 GiB, Mems_allowed
  0-7; numactl node 0 free 2.06 %, node 2/4/6 ~14 % (record and monitor
  per policy §8). Old-container JSON is not mixed.

## 2026-12-11 ~16:31 — A/A-1 harness fix (`GROUPS` is a bash special var)

- The first A/A-1 attempt (~16:28) exited 0 with zero files: `GROUPS` is a
  bash **special** variable (the group-ID array), so `GROUPS="8k bs1"` on
  the bench script was silently ignored and the script saw `GROUPS=0`;
  both group conditions failed and nothing ran. No bench traffic hit the
  server (launch log has no GSP request), so the attempt is invalid and is
  not used.
- Fix: renamed the knob to `GSP_GROUPS`; `gate3_bench_mhc.sh` sha
  `f3727d23…` -> `f21d23a8…`; frozen `runs/gate3/config_baseline.json`
  updated (`bench_sha256`, old kept as `bench_sha256_previous`, note
  added). Re-synced to 49152.
- A/A-1 r1 relaunched detached with `GSP_GROUPS="8k bs1"`; per-round
  logs/done marker under `runs/gate3/aa1/`.

## 2026-12-11 ~16:36 — A/A-1 r1 data (new 49152 baseline)

- 8k GSP: 64/64, output 130.32 tok/s, median TPOT 41.90 ms, mean 67.76 ms,
  median TTFT 919.8 ms, real accept_length 2.571 (source=response),
  `num_spec_requests=64`, `spec_verify_ct=1593`, cache hit 72.0 %.
- bs1: 8/8, output 147.81 tok/s, median TPOT 4.657 ms, mean 4.968 ms,
  median TTFT 924.6 ms, accept_length 3.439, cache 0 % (flush).
- Baseline `MHC_*_HIT` count 0; `.so` maps 0; no MHC env. Normalized rows
  `runs/gate3/aa1/normalized_{8k,bs1}_r1.json` + per-request files.
- Harness fixes: `GSP_GROUPS` rename (bash special var), record script handles
  list-of-list `itls` and converts seconds→ms, hook range guard
  `MHC_EXT_FALLBACK reason=range` pre-validated by py_compile on the real
  model file (anchor count 1). A/A-1 r2+r3 queued sequentially.

## 2026-12-11 16:50 — A/A-1 complete; coordinator judging rule; E applied

- A/A-1 (baseline, CACHE_FLUSH=1, seed 0), 8k: out 130.32/148.37/126.80,
  p50 TPOT 41.905/43.505/27.512, mean 67.763/59.170/74.459, cache hit
  72.01/71.53/70.43 % (386048/383488/377600 of 536128), accept
  2.571/2.496/2.648. bs1: out 147.81/149.44/149.95, p50 TPOT
  4.657/4.568/4.366, mean 4.968/4.901/4.870, cache 0 %, accept
  3.439/3.486/3.504.
- Token identity across A/A-1: 8k 12/64, 12/64, 8/64 pairwise; bs1 3/8,
  2/8, 3/8. Cold GSP is not token-deterministic across rounds at seed 0.
  Spread: 8k out 15.96 %, mean TPOT 22.77 %, p50 42.49 %; bs1 out 1.43 %,
  mean 1.99 %, p50 6.42 %.
- **Binding rule (coordinator 16:50):** bs1 p50 TPOT primary; 8k cold
  record-only; E r_i vs A/A-1 r_i paired, report A/A-2 band; if bs1 band
  ~±6 %, E's 2.45 % cannot exceed it -> conclusion unresolved/negative,
  not a forced pass; a 16-group bs1 auxiliary series is separate, never
  mixed.
- Stop at 16:53: supervisor 5986 -> Z; pidfile removed; no server child;
  zombies 2 -> 5 (5986 + launcher orphans 74102/95395; 166/630 pre-existing).
- Apply: first `--apply` rc=2 because `e2e_patch.py`'s pgrep matched the
  invoking SSH shell text containing the launch pattern; re-run without the
  literal -> READY, manifest-20261211-165318.json, py_compile OK, wrapper
  f083b6…, .so present. Cold-regime discipline locked for E/A/A-2
  (CACHE_FLUSH=1, 8k warmup 15, bs1 warmup 2, seed 0).

## 2026-12-11 17:00 — JIT-cold contamination; A/A-2 becomes primary baseline

- A/A-1 baseline log shows serving-time Triton compiles (8 TP ranks each):
  16:14:53, 16:31:29 (r1 start), 16:44:09-10 (r2/r3), ~2-3 s wall per
  event (~9 % of a 31 s 8k round); 434 new files in /root/.cache in
  16:30-16:50. A/A-1 is JIT-cold contaminated; E/A/A-2 reuse the hot cache,
  so an A/A-1 vs E comparison would systematically favor E.
- **Correction (binding):** after every service start, run one full 8k+bs1
  round (same cold regime) that is **discarded, not a warmup**; then 3
  measured rounds, and any measured round with a **new**
  `to compile after serving started` line is invalid. Primary OFF baseline
  = **A/A-2** (hook present, env OFF, JIT hot); A/A-1 is JIT-cold auxiliary
  only.
- Every round records `/proc/loadavg`, numactl/numastat, GPU clock/power,
  cache_hit (`scripts/arm_round_meta.sh`).
- The earlier "new container 2x slower" comparison (new cold 130-148 vs old
  warm 172-192 tok/s) is unfair: JIT cold and host load 42-63 (old 34-38)
  explain most; decode TPOT is similar. Fair comparison = warm-JIT rounds.
- E service start log launch.0522-20261211-165346.log: main model 46/46 in
  1:13, then the DSpark draft load (second 46-shard pass, started 17:00:13,
  ~10.9 s/shard); supervisor 101011 / child 101013 stable; cgroup
  481/640 GiB during load.

## 2026-12-11 17:28 — E arm NOT ACTIVATED (applicability negative, policy 12)

- E service (supervisor 101011 / child 101013, log
  launch.0522-20261211-165346.log) was healthy with the full E env
  (`SGLANG_OPT_MHC_PRE_BITWISE_EXT=1`, `_DEBUG=1`, `_LIB=...so`, `_DUMP`),
  hook grep 3, wrapper `f083b6ce…`, `.so` `LIB_OK`. After 2 ×
  `#new-token: 8395` prefills and 79 `POST /generate 200`:
  **MHC_EXT_HIT=0, MHC_EXT_FALLBACK=0, maps=0**. No E metric is used.
- Root cause (source-verified): `deepseek_v2.py:2683` sets
  `fused_quant = MX_ENABLE_FUSE_RMSNORM_QUANT`; EnvBool default False
  (`environ.py:750`), absent from the serving env (request requires 0;
  installed mcoplib 4-vs-5/6). Hence `_maca_fused_pre` keeps
  `quant_mode="none"` (deepseek_v4_mhc.py:436-440) and the hook gate
  `quant_mode != "none"` is always false. The deployed path is
  `mhc_pre(none)` -> BF16; the int8/per-token-quant family the E operator
  replaces is not on the serving path. Applicability negative, not e2e.
- The invalid w0 bench was killed (exit 143); partial 8k raw kept as
  invalid evidence (`runs/gate3/e/8k_w0.jsonl`,
  `e_launch_failed_activation.log`).
- Next per coordinator: run 3 warm-JIT baseline rounds on the current
  inert-E service (env ON, hook inert; labeled inert-E / A/A-2-equivalent,
  never as E), then stop -> revert -> write gate3_result (activation
  evidence 0, root cause, JIT-cold discovery, load/NUMA).

## 2026-12-11 ~17:50 — HANDOVER_DONE

- HANDOVER_DONE: service stopped (no pidfile/server/GPU process), E patch
  reverted (model `f360f778…`, environ `1b92f25f…`, hook/EnvBool 0, wrapper
  absent), cgroup back to ~7.4 GB/640 GiB, zombies 6.
- E arm: **applicability negative / not activated** (0 hits/fallbacks/maps
  with 8395-token prefills; serving quant_mode none because
  MX_ENABLE_FUSE_RMSNORM_QUANT is off). No E metric used.
- Warm-JIT inert-E baseline recorded: iw0 discard + inert1 + inert2
  (inert3 interrupted by handover); 0 compiles/hits.
- Handover documents: `docs/handover.md`, `docs/process.md`; Gate 3 result
  finalized; `candidates.jsonl` updated to `applicability_negative`.
- Next owner: KDA-Pilot. No KDA-Pilot installed and no new experiments
  started by this session.
