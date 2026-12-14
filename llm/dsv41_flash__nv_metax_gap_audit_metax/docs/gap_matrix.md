# DSV4.1-Flash W4A8 — nv_sglang → metax_sglang operator gap matrix

Status: **CPU-only source audit, Gate 0. No GPU, no service action, no remote
write.** Date 2026-12-13.

## 0. Trees, method, and evidence legend

| tag | tree | revision |
|---|---|---|
| NV | `/home/tk/work_new/data/nv_sglang` | `03f956ea` (2026-12-09, upstream main) |
| MX | `/home/tk/work_new/metax_sglang` (deployed 0.5.22) | `a5817cbe` (`release/v0.5.22` merge, 2026-12-10) + staged KDA patches (`git diff --cached --stat`, 11 files) |

Paths are relative to each tree's `python/sglang/`. `NV: f:l` / `MX: f:l` cite
`f` line `l`. All trace numbers below are **quoted** from the coordinator's
report / task evidence, not re-measured (CPU-only rule).

| tag | production evidence |
|---|---|
| T1 | `dsv41_flash_metax_v0522_report.md` §10.4.5 (line 1206): DECODE `profile_by_stage`, bs=15, TPOT 23.09 ms, 20 steps; per-step: MoE up/down 2.86 ms, sparse MLA+combine 1.98, allreduce exposed 2.145 (9.29 % TPOT), quant 0.98, router 0.56, mhc_post 0.30, mask 0.20; mHC candidate `_fuse_kernel`+`_stats_kernel` 3.1 |
| T2 | report §12.9 (line 1861): prefill 2,539 tok / 14 req: score GEMM 8 calls 4.886 ms; consume torch top-k 56 calls 29.0 ms CPU + 13.6 ms GPU; 15,360-tok score extrapolation 50–54 ms/step ≈ 5.6 % of ~961 ms prefill kernel time; decode mask+topk 553.9 µs/step = 2.3 % TPOT; decode score GEMM 1.11 % TPOT |
| T3 | report §12.10 (line 1906): per-token INT8 quant 5,140 calls / 19.59 ms / 20 steps = 0.98 ms/step = **4.24 % TPOT**, 3.81 µs/call |
| T4 | `kda-tasks/kda-router2/docs/gate0.md` (production EXTEND `bs=14 toks=2539`, GPU-busy 432.1 ms/step, 20-step window): `moe_sum_reduce_kernel<1,6>` 5,042.9 µs/step = **1.17 %**; router `_router_triton_kernel` 1,551.9 µs/step = 0.36 % (decode router family 198 µs/step = 0.86 % of TPOT); routed swiglu 0.38 %; MoE stage-2 quant 0.25 %; stage-1 quant ≈0.51 %; shared-expert silu+quant 0.23 %; align 0.15 %; decode `moe_sum_reduce` 0.84 % of overlapped busy |
| T5 | report §10.4.3 (line 1055): 0.5.22 decode ATen fill/copy/gather 5 groups ≈8.6 ms/step removed; remaining `_mask_candidate_scores_kernel` ≈54 µs/step (2 calls) |

Method:

1. `diff -rq` over `python/sglang/kernels/ops/{attention,layernorm,quantization,moe,communication}`
   and `python/sglang/srt/layers/attention/dsv4`, then function-level
   `diff -u` on every DSV4.1-Flash/W4A8-reachable file.
2. The two trees are different upstream dates (NV main 2026-12-09 vs MX
   release 2026-12-04), so most raw diff hunks are unrelated upstream churn
   (NPU/AMD/MUSA/XPU models, FP8/FP4/MXFP8, other model families). Only
   deltas reachable from the deployed DSV4.1-Flash W4A8 path are retained;
   identical files and metax-ahead files are recorded in §4.
3. Ownership is taken from the task prompt: the eight
   `llm/dsv41_flash__*` tasks own qk_norm_rope (candidate_006/007),
   indexer_mask_topk (F1), rmsnorm_quant_prefill (`_PREFILL`; MoE quant),
   indexer_score_stream (indexer_k + index_score_reduce), prefill_sparse_attn
   (P0c + P1 consume), decode_attn (union/512), mhc_pre (F), comm_overlap
   (C7). Any direction overlapping those is marked **OWNED** and is not a
   candidate here.
4. Unowned ranking (the prompt's formula):
   `priority = trace_share_% × (1 − 1/S) × portability × evidence_grade`,
   where `portability` = mcTriton 0.8 / MCTlass 0.5 / new dedicated kernel 0.4
   / blocked-on-library 0.2 / N/A 0; `evidence_grade` = measured trace 1.0 /
   extrapolated 0.6 / unmeasured 0.3. `S` is the estimated speedup of the
   fused region (S = 10 for "removes the kernel", i.e. Δ ≈ full share).

Reproducibility (2026-12-14 re-verification): the tree revisions and per-file
sha256 of every cited source are pinned in `docs/evidence_index.md` (generated
by `docs/collect_provenance.sh`). Each symbol cited below was re-checked in
this run against those hashes and recorded in `docs/verification_log.md`
(167 checks, 0 failures; exact-symbol checks, with the citation coverage gate
`docs/check_citation_coverage.py` at 71/71 exact paths). Six reconciliations are recorded
in `docs/verification_log.md`: the MX score-budget symbol is
`_DEEP_GEMM_SCORE_BUDGET_BYTES` (not `_prefill_score_budget_bytes`); the MX
wo_a guard uses `self.` prefixes; the NV/MX tied-max contrast is
`vals == top1` vs `vals >= top1`; `compressor_v2.py` lives under
`srt/layers/attention/dsv4/`; NV evidence is re-pinned to `03f956ea` after the
shared tree was externally pulled to `900b5d7b0`; MX evidence reads the
immutable snapshot `c6d3d9efa` (parent `a5817cbea`) because the live MX tree
moved to `release/v1.0.0-local`.
The MX tree is shared and edited by other sessions; line numbers are quoted
"as of the recorded hash" and function names are authoritative. The audit-time
MX staged stat (`git -C /home/tk/work_new/metax_sglang diff --cached --stat`)
was `11 files changed, 472 insertions(+), 38 deletions(-)`; the verbatim block
and the M/MM/?? status — including the three `MM` files
(`candidate_blocks.py`, `environ.py`, `dense_blocks.py`) and the two untracked
candidate modules — are recorded in `docs/evidence_index.md` §2/§3 as
audit-time observations. The live tree has since moved and is clean; the audit
evidence reads the immutable snapshot `c6d3d9efa` (parent `a5817cbea`).

## 1. Ranked unowned gaps

One unowned gap has a non-trivial production share; the rest are hygiene/N-A.
Rank 1 gets a Gate 0 dossier (`dossier_moe_down_gemm_sum_epilogue.md`). The
second Gate 0 dossier (`dossier_prefill_consume_candidate_scan.md`) is an
**OWNED-direction reference**: GAP-IDX-01 is owned by `prefill_sparse_attn`
(P1 consume) and is not ranked here (see §2).

| rank | id | direction | NV evidence | MX evidence / absence | trace share (source) | S | Δ e2e | portability | grade | priority | dossier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | GAP-MOE-01 | Fuse the weighted top-k sum into the down-GEMM epilogue (remove `moe_sum_reduce`) | `NV: kernels/ops/moe/fused_moe_triton_kernels.py:372` (`FUSE_SUM_ALL_REDUCE` constexpr), `:715-728` (epilogue `tl.atomic_add` into `offs_token // ROUTER_TOPK` row), `:1127` (launcher), `:1263-1345` (`moe_sum_reduce_triton` fallback); `NV: kernels/ops/moe/moe_finalize_fuse_shared.py:33-83` | Deployed path keeps the AOT reduce: `MX: srt/layers/moe/moe_runner/triton_utils/fused_moe.py:697-706` (flag), `:1217` (`moe_sum_reduce`), `kernels/ops/moe/fused_moe_triton_kernels.py:857-866` (`mctlass_output_supported` excludes `fuse_sum_all_reduce`), `:1022-1080` (mctlassEx W4A8 branch ignores it); mcoplib `op/sglang/csrc/moe/moe_sum_reduce.cu:72` | 1.17 % prefill (T4, measured); decode 0.84 % of overlapped busy (T4) | 10 | ≈1.05 % prefill | MCTlass epilogue (0.5); deployment 3.10.0.10 has a combine API but no C550/per-channel kernel yet | measured (1.0) | **0.53** | `dossier_moe_down_gemm_sum_epilogue.md` |
| 2 | GAP-MOE-02 | `fill_padded_rows` strided variant (avoid one-program-per-row for wide, mostly-live padded buffers) | `NV: kernels/ops/moe/fill_padded_rows.py:14-58` (`STRIDED` branch), `:60-61` (`_use_strided`: `n_rows >= 2048 && row_bytes <= 2048`), `:104-113` | `MX: kernels/ops/moe/fill_padded_rows.py:14-35` one program per row; used at `MX: srt/layers/moe/topk.py:1753/1766` | not itemized in T1/T4 (launch-bound, est. <0.1 % prefill) | 2 | <0.05 % | mcTriton (0.8) | unmeasured (0.3) | 0.01 | — |
| 3 | GAP-HYG-01 | Triton shape specialization / fallback hygiene: `do_not_specialize` on selection widths; bound `_arange_cache`; score-budget opt-in | `NV: kernels/ops/attention/dsv4/candidate_blocks.py:245,278,293` (`do_not_specialize=["width","row_stride"]`/`["num_blocks"]`); `NV: srt/layers/attention/dsv4/indexer.py:80-93` (doubling buffer); `NV: srt/environ.py:2390` `SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET` | `MX: srt/layers/attention/dsv4/indexer.py:81,134,296` unbounded `_arange_cache`; MX selection kernels lack `do_not_specialize`; committed budget already 2 GiB (report §12.4) | only torch fallback / first-request compile; no steady TPOT share | — | <0.05 % | mcTriton/1-line (0.8) | unmeasured (0.3) | 0 (no steady share) | — |
| 4 | GAP-GRAPH-01 | Decoder-tail graph capture + decode-projection overlap | `NV: srt/models/deepseek_v4_replay_tail.py` (absent in MX), `NV: srt/layers/attention/deepseek_v4_backend.py` replay-tail capture; nv commits `82b9b10f`, `eb49b873`, `29e53140` | MX has no `deepseek_v4_replay_tail.py` and no `SGLANG_DSV4_DECODER_TAIL_GRAPH_*`; prefill graph disabled in deploy (report §12.4) | steady-TPOT share not established (capture-memory / first-step benefit, not a kernel) | — | unknown | graph/backend work, not a kernel (0) | unmeasured (0.3) | 0 | handoff only |
| 5 | GAP-SCHED-01 | HiCache/Gloo scheduler-loop sync (`0.72 ms/call`, 1,210 idle spins; report §10.4.4) | `NV: srt/managers/scheduler_components/dp_attn.py:268-295` (`use_all_reduce` → gloo `torch.distributed.all_reduce`); `NV: srt/managers/cache_controller.py:525-546` (dedicated gloo group, `_all_reduce`) | `MX: srt/managers/scheduler_components/dp_attn.py:204-234`; `MX: srt/managers/cache_controller.py:439-446`; same scheduler-side pattern, no NV kernel delta | overlaps idle; not shown on the critical path | — | unknown | risky cross-rank change (0) | unmeasured (0.3) | 0 | observation only |

Priority recomputation: `docs/rank_recompute.md` shows every row's arithmetic
and the recorded-vs-computed delta. §1 lists five rows: one unowned kernel gap
(GAP-MOE-01) and four hygiene/observation rows (GAP-MOE-02, GAP-HYG-01,
GAP-GRAPH-01, GAP-SCHED-01). GAP-IDX-01 moved to §2 as **OWNED** by
`prefill_sparse_attn` (P1 consume) in the 2026-12-14 review reconciliation;
its Gate 0 dossier is retained as a reference for that owner, not as a
competing candidate. GAP-HYG-01 has no steady TPOT share, so its priority is
0 (previously shown as an unexplained ≈0.01).

**Status update 2026-12-14 (GAP-MOE-01, corrected provenance):** the follow-up
task `dsv41_flash__moe_down_gemm_epilogue_metax` re-ran Gate 0 on the actual
deployment, `ssh -p 49477 root@10.140.158.130` (SGLang 0.5.22, sgl_kernel
0.4.9, MACA 3.10.0.10.dsv41, mcoplib 0.4.15). The earlier 10.201.6.8 probe
(0.5.19, MACA 3.10.1.11) is **non-deployment contrast only**. Deployment
3.10.0.10 ships a new `MaskedGroupedGEMMCombine` /
`mctlassExMaskedGroupGemmCombine` surface (`mctlassEx.h:444-469`;
`MaskedGroupedGEMMCombine.py`; hashes `libmctlassEx.so` `35bb2c9725...`,
`mctlassEx.h` `6809b894...`, `FusedMoeGEMM.py` `55043afb...`,
`MaskedGroupedGEMMCombine.py` `772bb7e5...`). Status: **RE-OPENED / vendor
feasibility pending (C550 per-channel combine); conditional NO-GO for
immediate deployment** — only `GemmMaskedGroupedCombine<mctlassExArch3>` /
c600u FP4-FP8-blockwise kernels are instantiated (no xcore1000/C550 combine),
the wrapper is blockwise-gated while the model is per-channel int4/int8, it
needs EP-style `packed_recv_*` routing, and SGLang 0.5.22 does not import it.
Narrowed ask: C500/C550 per-channel int8×int4 combine (or a `FusedMoeGEMM`
per-channel combine output mode). The fused TP all-reduce part remains
**comm_overlap C7**, separate. `docs/handoff.md` §0 links the amended
follow-up docs; the dossier in this task remains the audit's Gate 0 snapshot.

Notes on near-misses that were checked and rejected as candidates:

- **Router fast paths are not a DSV4.1-Flash gap.** DSV4.1 overrides
  grouped routing off: `MX: srt/models/deepseek_v2.py:801-807`
  (`if is_deepseek_v4: topk_kwargs.update(use_grouped_topk=False,
  scoring_func=config.scoring_func, sqrtsoftplus_log1p=...)`), then uses
  `biased_topk_jit_kernel_impl`: `MX: srt/layers/moe/topk.py:1475-1498`
  → `moe_fused_gate` call at `:1541-1569` (no `num_expert_group`), with
  `scoring_func="sqrtsoftplus"` (`MX: srt/configs/deepseek_v4.py:90-95`
  `scoring_func="sqrtsoftplus"`; docstring at
  `MX: kernels/ops/moe/moe_fused_gate.py:360-376`).
  NV's CUDA `moe_route_warp` is gated to `num_expert_group > 1` with a
  `sigmoid` scoring check (`NV: srt/layers/moe/topk.py:2121-2136`); the
  alternative `moe_route_radix4` is the ROCm/AITER branch
  (`NV: srt/layers/moe/topk.py:2237`), gated by
  `envs.SGLANG_K3_RADIX4_TOPK` (`:2253-2254`) and specialized for K3 routing
  (`:2259-2264`), so neither applies. The only NV delta in the reachable
  branch is the tied-max top-2 fix
  (`NV: kernels/ops/moe/moe_fused_gate.py:179-181` vs `MX: kernels/ops/moe/moe_fused_gate.py:245-246`,
  `vals >= top1` drops all ties) — correctness-only, no e2e gain.
- **`moe_align` extended args** (`write_inactive_prefix_count`,
  `map_invalid_experts_to_sentinel`, `pad_expert_ids`; `NV: kernels/ops/moe/moe_align.py:14-60`)
  serve EP/DeepEP layouts. Deployment is EP1 (`384` local experts, report
  §12.12), so **N/A**.
- **`mask_topk_ids_to_int64`** (`NV: kernels/ops/moe/dsv4.py:96-105`) is used
  only by the SAIL hardware backend (`NV: srt/hardware_backend/sail/moe/topk_ids.py:38-40`),
  not MACA; `mask_topk_ids` already exists in both (`MX: kernels/ops/moe/dsv4.py:110`).
- **`moe_finalize_fuse_shared` out/PDL args** (`NV: kernels/ops/moe/moe_finalize_fuse_shared.py:33-83`)
  is only reached from the trtllm-gen runner (`NV/MX: srt/layers/moe/moe_runner/flashinfer_trtllm.py`),
  not the deployed mctlass/MCCL path.
- **`wo_a` groups=4** (`NV: kernels/ops/attention/dsv4/wo_a.py:12-18` vs
  `MX: kernels/ops/attention/dsv4/wo_a.py:12-14`, and MX model guard `MX: srt/models/deepseek_v4.py:1350`
  `(n_local_groups, o_lora_rank) == (2, 1024)`): the deployed checkpoint uses
  2 groups; **N/A** unless the model config changes.
- **`V41_NEW` interleaved KV layout** (`NV: kernels/ops/attention/dsv4/kv_layout.py:28-33`)
  belongs to the FlashMLA 2026.09.30 kernels; the deployed decode is
  `flash_mla` 1.0.1 on the union/512 path (report §7, §12.4), and metax has
  its own `V41_INT8` layout (`MX: .../kv_layout.py:29`). **N/A**.

## 2. OWNED directions (excluded; owner named)

| owner task | nv evidence (file:line) | metax evidence (file:line) | production share (source) | why excluded |
|---|---|---|---|---|
| `qk_norm_rope` (candidate_006/007) | `NV: kernels/ops/attention/dsv4/norm_rope.py:185` `fused_q_norm_rope`; `NV: kernels/ops/attention/fused_qk_norm_rope_store.py`; `NV: kernels/ops/attention/dsv4/kv_norm_rope_store.py` | `MX: kernels/ops/attention/dsv4/elementwise.py:190`; `MX: kernels/ops/attention/dsv4/kv_norm_rope_store.py` (identical); model call `MX: srt/models/deepseek_v4.py:1418,1478-1503` | QK chain 0.667 ms/step = 2.89 % TPOT (3.76 % with Q-lora quant), report §10.4.5 / §12.4; Q side 0.212+0.165 ms | candidate_007 owns the 1280-wide Q-lora RMSNorm + per-head RoPE + `q_out.copy_`; candidate_006 owns KV norm+RoPE+store |
| `indexer_mask_topk` (F1) | `NV: kernels/ops/attention/dsv4/candidate_blocks.py:186-207` `select_candidate_block_ids`, `:210-293` radix/reduce/select kernels, `:245,278,293` `do_not_specialize` | `MX: kernels/ops/attention/dsv4/candidate_blocks.py:294-310` `select_candidate_block_mask`, `:311-331` `_mask_candidate_scores_kernel`, `:332-349` `mask_candidate_scores_`, `:409-` `select_candidate_block_ids`; `MX: srt/layers/attention/dsv4/v41_indexer/full_topk.py:132-186` | mask+topk 553.9 µs/step = 2.3 % TPOT (T2); post-fix mask 54 µs/step (T5) | F1 owns decode mask→native top-k and the NV radix-select port |
| `rmsnorm_quant_prefill` (`_PREFILL`; MoE quant) | `NV: kernels/ops/quantization/int8_kernel.py:64-106`; `NV: kernels/ops/layernorm/fused_rmsnorm.py`; `NV: kernels/ops/moe/dsv4.py:189-213` | `MX: srt/environ.py:795` `MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL`; `MX: srt/models/deepseek_v4.py:2905-2916`; `MX: kernels/ops/quantization/int8_kernel.py:60-165` (multirow, **ahead of NV**); `MX: kernels/ops/moe/dsv4.py:186-247` (`silu_and_mul_clamp`, contig/masked post-quant, **ahead of NV**) | quant 0.98 ms/step = 4.24 % TPOT (T3); MoE stage-1/2 quant 0.51 %/0.25 % prefill (T4) | owns fused RMSNorm+INT8 prefill and MoE activation/quant |
| `indexer_score_stream` (indexer_k + index_score_reduce) | `NV: kernels/ops/attention/dsv4/index_score_reduce.py:205` `fused_head_scores` (also `:114` `reduce_head_scores`); `NV: kernels/ops/attention/dsa/indexer_k.py`, `index_k_norm_store.py` | **no MX equivalent in the pinned snapshot `c6d3d9efa`**: recursive `git grep -n -E 'index_score_reduce\|fused_head_scores' c6d3d9efa -- python/sglang/srt python/sglang/kernels/ops` is empty (verification log row #94); MX score path `MX: kernels/ops/attention/dsv4/index_logits.py:72-140` | score GEMM 4.886 ms @2,539 tok; 5.6 % at 15,360 tok; decode score 1.11 % TPOT (T2) | owns indexer_k and the head-score reduce (the published score stream); the consume-pass score contraction (GAP-IDX-01) is P1 consume and is not part of this row. |
| `prefill_sparse_attn` (P0c + P1 consume) | `NV: srt/layers/attention/dsv4/v41_indexer/dense_blocks.py:520-545` `_consume_tile_blocks` (`topk_op` injection), `NV: kernels/ops/attention/dsv4/candidate_blocks.py:186-207` | `MX: srt/layers/attention/dsv4/v41_indexer/dense_blocks.py:420-443` `_publish_tile_blocks`, `:445-465` `_consume_prefill_blocks`; `MX: kernels/ops/attention/dsv4/candidate_blocks.py:409-` | consume torch top-k 29.0 ms CPU + 13.6 ms GPU (T2); prefill sparse attention 12.1 % EXTEND (T1) | owns P0c AOT publish (`patches/p0c_aot_publish.patch`) and P1 consume — selection/writeback **and the consume-pass score contraction (GAP-IDX-01)**. The report §12.9 Phase-2 table (line 1555) assigns prefill consume/publish top-k to `kda-idxscores` → `prefill-sparse-attn-c550` Phase 2. The GAP-IDX-01 dossier is a reference for this owner, not a competing candidate. |
| `decode_attn` (union/512) | `NV: kernels/ops/attention/dsv4/decode_attention_sm100.py`, `NV: kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py` | `MX: kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py:260/412/556` (fused/split/reduce), `MX: srt/layers/attention/dsv4/`; deployed `flash_mla` 1.0.1 binary (report §12.4) | sparse MLA + combine 1.98 ms/step ≈9 % TPOT (T1) | owns the decode attention kernel/config surface |
| `mhc_pre` (F) | `NV: kernels/ops/layernorm/mhc.py`, `NV: kernels/ops/layernorm/mhc_pre_batch_invariant.py`, `NV: kernels/ops/layernorm/mhc_post_combine_norm_decode.py:121` | `MX: kernels/ops/layernorm/mhc.py:522/1116/1343` (`mhc_pre_big_fuse_tilelang`, `mhc_pre`, `mhc_post_tilelang`), `MX: kernels/ops/layernorm/mhc_pre_candidate.py`, `mhc_post_candidate.py`; model `MX: srt/models/deepseek_v4_mhc.py:445-452` | mHC pre candidate 3.1 ms/step; P_cn 0.61/0.89 ms/step = 2.64/3.85 % TPOT (T1, report §12.4); mhc_post 0.30 ms (1.4 %) | F = bitwise INT8 epilogue; task was re-scoped to pre/post epilogue + combine-input quant (STATUS 2026-12-10) |
| `comm_overlap` (C7) | `NV: kernels/ops/communication/all_reduce.py:22-37` (`TWO_SHOT_PUSH`), `NV: kernels/ops/communication/fused_all_reduce/` | `MX: kernels/ops/communication/all_reduce.py:21-30` (no two-shot push), `all_reduce_fusion.py` (fused MoE finalize + push AR ± RMSNorm), MCCL runtime | allreduce exposed 2.145 ms/step = 9.29 % TPOT (T1) | C7 owns the TP8 collective/overlap design |

Scope note: the recursive no-equivalent result is for the pinned MX snapshot `c6d3d9efa` (parent `a5817cbea`). The newer `release/v1.0.0-local` branch (live `15ec9fce0`) contains `index_score_reduce.py` and a `dsv41_sparse.py:15` consumer; recheck this ownership row if the deployment rebases onto that branch. The audit scope remains `a5817cbea` + the staged KDA patches (`c6d3d9efa`).

Owner evidence (sibling folder path + verbatim quote) is in
`docs/ownership_map.md`; the eight owners and their boundaries are the table
above. Compact quote list: `qk_norm_rope` (`prompt.md:26` "candidate_006 fixes
both"), `indexer_mask_topk` (`STATUS.md:15` "select_candidate_block_mask"),
`rmsnorm_quant_prefill` (`STATUS.md:13` "the fused kernel itself is 613.9 us"),
`indexer_score_stream` (`docs/handover.md:16` "DSV4.1 prefill int8 indexer
score path ... indexer_k chain"), `prefill_sparse_attn` (`STATUS.md:48` "owns
the prefill-side indexer selection/writeback"), `decode_attn` (`STATUS.md:18`
"mcTlass union / 512 port re-verified"), `mhc_pre` (`STATUS.md:4` "bitwise
INT8 epilogue validated"), `comm_overlap` (`STATUS.md:1` "MCCL AllReduce
exposure, decode").

**Ownership note (`prefill_sparse_attn` owns GAP-IDX-01):** the task prompt
(`prompt.md:24-29`) names `prefill_sparse_attn (P0c + P1 consume)`, and the
report §12.9 Phase-2 table (line 1555) assigns prefill consume/publish top-k
to `kda-idxscores` → `prefill-sparse-attn-c550` Phase 2. GAP-IDX-01 is the
consume pass's **score contraction**, so it is inside P1 consume and is
marked **OWNED** here. `docs/dossier_prefill_consume_candidate_scan.md` is
retained as a Gate-0 reference for that owner, not as a competing candidate
or a proposed task. `indexer_score_stream` keeps `indexer_k +
index_score_reduce` only. If the coordinator wants the score contraction
separated from P1 consume, that is an explicit coordinator split to the
owner's scope, not an audit-proposed task.

## 3. Prior evidence attached to unowned hot spots (not new candidates)

These directions are unowned by the eight tasks but are already closed or
escalated; a new task must not re-run them without new evidence.

| direction | prior task / evidence | state |
|---|---|---|
| MoE W4A8 up/down GEMM key sweep | `kda-tasks/moe-gemm-c550/STATUS.md`, `docs/escalation_proposal.md` | Gate 2 NEGATIVE: all correctness-valid `kernel_key`s slower than auto (0.26–0.93×); the only faster key (`GEMM_W4A8_TN_128X64X512_LOOPN`) is numerically wrong; public mctlass headers expose W4A16 only; escalation Option B (fuse silu+quant into down GEMM) / Option D (vendor W4A8 surface) |
| Router+align+quant fusion | `kda-tasks/router-fuse-v2-c550/candidates.jsonl` candidate_000 | Triton 2-launch chain 1.268–1.522× per shape (weighted 1.435×), correctness PASS, but util 13–19 % under the old 70 % launch floor → REVISE; C++/cucc escalation REJECT. The roofline floor was relaxed later (report e2e protocol update) — coordinator decision needed before re-opening |
| mHC post native swap | `kda-tasks/mhc-post-v2-c550/STATUS.md` | measured A/B S=1.074× at M=60 → Δ=0.160 % → REJECT |
| INT8 quant kernel / int8v2 | `kda-tasks/int8-quant-c550`, `int8-quant-v2-c550`, report §12.26 | candidate kept at 1.496× operator level; route closed after §12.26 e2e estimate 0.40–0.46 % < 0.5 % |
| `hc_combine_norm` | `kda-tasks/hc-combine-norm-c550/STATUS.md` | STOPPED: no landing point (combine+norm is inside mcoplib `mhc_pre` under `MX_ENABLE_FUSE_MHC_PRE=1`); dead paths only |
| DSpark draft norm+RoPE | `kda-tasks/draft-fusion-c550/STATUS.md` | preliminary REJECT 0.14 % |
| Prefill compressed-KV reuse | `kda-tasks/prefill-compressed-kv-reuse-c550/STATUS.md` | WITHDRAWN (CP-gated; out of single-instance scope) |

## 4. Checked-equivalent / metax-ahead (no gap, no candidate)

| file / feature | NV | MX | verdict |
|---|---|---|---|
| DSV4 attention metadata kernels | `NV: kernels/ops/attention/dsv4/attn_metadata_kernels.py:29,299,534` (`ExpandPrefillCausally`, `build_page_table_positions`, `build_causal_swa_page_indices`) | `MX: kernels/ops/attention/dsv4_attn_metadata_kernels.py:27,289,469` (same three entry points, MACA-adapted) | equivalent under another name |
| DSV4 MoE helper kernels | `NV: kernels/ops/moe/dsv4.py:92-213` (`mask_topk_ids`, `hash_topk`, `mega_moe_pre_dispatch`, masked post-quant) | `MX: kernels/ops/moe/dsv4.py:110-247` (+ `silu_and_mul_clamp`, `silu_and_mul_contig_post_quant` — MX ahead; `mask_topk_ids_to_int64` NV-only SAIL) | MX ahead / N/A |
| Online c128 MTP | `NV: kernels/ops/attention/dsv4/online_c128_mtp.py:1-115` (free functions) | `MX: kernels/ops/attention/dsv4/online_c128_mtp.py:1-319` (`OnlineC128MTPController`, layer runtimes — MX ahead) | MX ahead |
| INT8 per-token quant | `NV: kernels/ops/quantization/int8_kernel.py:64-106` (simple per-row) | `MX: kernels/ops/quantization/int8_kernel.py:60-165` (`_per_token_quant_int8_multirow`, 16-row programs — MX ahead, matches report §10.4.1 "multirow in effect") | MX ahead |
| Identical files (diff = 0) | `moe/gate_topk.py`, `moe/shared_expert_gate.py`, `moe/shuffle_rows_with_scales.py`, `moe/deepep_waterfill_kernels.py`, `attention/dsv4/low_ratio_compress.py`, `attention/dsv4/kv_norm_rope_store.py`, `layernorm/fused_eh_norm.py`, `communication/all_reduce_mhc_hip.py` | same | no delta |
| `layernorm/norm.py` schedule/precompile, `qknorm_across_heads` | NV has measured schedule tables + `RMSNormMode` FP8 modes + parallel precompile | MX uses vendor JIT `RMSNormWarp/Half/Kernel` with fixed classes | norm directions on the hot path are owned (qk_norm_rope / mhc_pre); no unowned production hotspot |
| `quantization/per_token_group_quant.py`, `quantization/per_token_group_quant_8bit_v2.py` / FP8 / MXFP8 / FP4 files | NV adds many new-model FP8/FP4 variants | MX has its own MACA/ROCm variants | W4A8 deployment uses INT8; MoE quant owned |
| `kernels/ops/attention/dsv4/compress.py`, `srt/layers/attention/dsv4/compressor_v2.py`, `kernels/jit/include/sgl_kernel/deepseek_v4/compress_v2.cuh` | NV `compress_v2.cuh` plan structs (path corrected: `compressor_v2.py` lives under `srt/layers/attention/dsv4/`) | MX has MACA-specific `fused_norm_rope_v2_maca`, pinned-plan lifetime, legacy plan entry points | path is CP/compressed-KV gated (prior task withdrawn); no portable delta |
| `communication` push planes | NV `TWO_SHOT_PUSH`, `default_blocks` | MX one-shot push + `all_reduce_fusion.py` | comm direction OWNED (C7) |

## 5. Summary

- The eight current tasks cover every >1 % production hotspot that has a
  portable NV source delta (allreduce 9.3 %, attention 9 %, QK 2.9 %,
  indexer mask/topk 2.3–2.4 %, mHC pre/post/quant, score path, prefill
  consume/publish, INT8/MoE quant).
- The one unowned kernel gap worth a Gate 0 is **GAP-MOE-01** (weighted top-k
  sum fused into the mctlass W4A8 down-GEMM epilogue; measured 1.17 % prefill.
  The 2026-12-14 re-probe on deployment 49477/MACA 3.10.0.10 found a new
  `MaskedGroupedGEMMCombine` surface, so the route is RE-OPENED but
  conditional NO-GO for immediate deployment: no C550/xcore1000 or
  per-channel combine kernel yet → vendor feasibility pending).
  **GAP-IDX-01** (candidate-only consume scoring; estimated 2.8 % of 128K
  prefill, needs a new int8 scorer) is **OWNED by `prefill_sparse_attn`
  (P1 consume)** per `prompt.md:24-29` and the report §12.9 `kda-idxscores`
  Phase 2; its Gate 0 dossier is a reference for that owner and the audit
  proposes no new task.
- Everything else is hygiene (<0.05 %), N/A for the deployed model/backend, or
  already escalated/closed with evidence (§3).
