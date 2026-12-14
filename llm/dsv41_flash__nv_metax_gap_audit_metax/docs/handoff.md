# Handoff — nv→metax gap audit (CPU-only)

Date: 2026-12-13 (updated 2026-12-14). Mode: `cpu_only_source_audit`.
**No GPU, no service start/stop/signal, no remote write, no benchmark, and no
integration was performed.** All deliverables are under this task's `docs/`:

- `docs/gap_matrix.md` — ranked matrix, nv/metax file:line, trace shares,
  OWNED markers, prior-evidence and N/A sections.
- `docs/dossier_moe_down_gemm_sum_epilogue.md` — Gate 0 dossier for GAP-MOE-01.
- `docs/dossier_prefill_consume_candidate_scan.md` — Gate 0 dossier for
  GAP-IDX-01.
- `docs/handoff.md` — this file: owner assignments and scheduling requests.

## 0. Update 2026-12-14 — GAP-MOE-01 follow-up Gate 0 (corrected provenance)

**Provenance correction.** The deployment is `ssh -p 49477
root@10.140.158.130` (host `kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0`,
SGLang 0.5.22, sgl_kernel 0.4.9, MACA 3.10.0.10.dsv41, mcoplib 0.4.15). The
earlier 10.201.6.8 probe (SGLang 0.5.19, MACA 3.10.1.11) is
**non-deployment contrast only** and is not used for any verdict.

**Re-probe result (deployment 49477).** MACA 3.10.0.10 ships a combine surface
absent from 3.10.1.11: `MaskedGroupedGEMMCombine` /
`mctlassExMaskedGroupGemmCombine` (C API
`/opt/maca-3.10.0/include/mctlassEx/mctlassEx.h:444-469`; Python wrapper
`/opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py`).
Hashed on 49477 (10-hex prefixes; full sha256 not captured): `libmctlassEx.so`
`35bb2c9725...` (554,477,760 B; `gap0.md:60,197`), `mctlassEx.h`
`6809b894...` (473 lines; `gap0.md:61,155`), `FusedMoeGEMM.py` `55043afb...`
(8,652 B / 175 lines; `gap0.md:64,142`), `MaskedGroupedGEMMCombine.py`
`772bb7e5...` (8,847 B / 199 lines; `gap0.md:65,173`). **This audit run did
not re-probe the deployment or the mctlassEx surface; these are prior
evidence from the 49477 follow-up, recorded for provenance only.**

**Status: RE-OPENED / vendor feasibility pending (C550 per-channel combine);
conditional NO-GO for immediate deployment.** The only instantiated combine
template is `GemmMaskedGroupedCombine<mctlassExArch3>` with c600u
FP4/FP8-blockwise kernels (no xcore1000/C550 combine); the Python wrapper is
blockwise-gated while the deployed model is per-channel int4/int8; it needs
EP-style `packed_recv_*` routing; and SGLang 0.5.22 does not import it.
**Narrowed ask:** extend the existing combine API to C500/C550 per-channel
int8×int4, or add a per-channel combine output mode to `FusedMoeGEMM`. The
measured prize is unchanged (`moe_sum_reduce_kernel<1,6>` 5,042.9 µs/step =
1.17 % of the 432.1 ms EXTEND step at M=2,539). No in-tree candidate is
deployable until the C550 per-channel combine lands; no GPU slot is needed
until then. Keep `enable_fused_moe_sum_all_reduce` /
`--enable-fused-moe-sum-all-reduce` **OFF** on C550 (the mctlass W4A8 branch
would pass a token-major `C` without the reduction).

Follow-up deliverables (amended after the 49477 re-probe; link for the
coordinator/vendor thread):

- `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/llm/dsv41_flash__moe_down_gemm_epilogue_metax/docs/gap0.md`
- `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/llm/dsv41_flash__moe_down_gemm_epilogue_metax/docs/vendor_request_moe_down_gemm_epilogue.md`
- `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/llm/dsv41_flash__moe_down_gemm_epilogue_metax/docs/plan_gate1_gate3.md`
- `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/llm/dsv41_flash__moe_down_gemm_epilogue_metax/docs/handoff.md`

Boundary unchanged: the fused TP all-reduce part of NV's
`FUSE_SUM_ALL_REDUCE` stays **comm_overlap C7**, separate; it is not part of
the vendor request or GAP-MOE-01's scope.

Every gap in the matrix is either **OWNED** by one of the eight
`llm/dsv41_flash__*` tasks, **N/A** for the deployed model/backend, or listed
below with a proposed owner. No competing candidate is created for an owned
direction.

## 1. Owner assignments

| gap / direction | type | status | owner / next action | rationale / boundary |
|---|---|---|---|---|
| GAP-MOE-01: weighted top-k sum fused into the W4A8 down-GEMM epilogue (mctlassEx/MCTlass) | owner | **UNOWNED → follow-up task created; Gate 0 re-run: RE-OPENED / vendor feasibility pending (conditional NO-GO for immediate deployment)** | `dsv41_flash__moe_down_gemm_epilogue_metax` (created; MCTlass/library owner). The 49477 re-probe found a new `MaskedGroupedGEMMCombine` API, but only C600U blockwise kernels are instantiated; narrowed ask = C500/C550 per-channel int8×int4 combine. Coordinate with the `kda-tasks/moe-gemm-c550` escalation owner (one vendor thread); `comm_overlap` C7 owns only the fused all-reduce follow-up. | This is the only measured >1 % unowned prefill item (1.17 %, `moe_sum_reduce` at the copy roofline). It is **not** `moe-gemm-c550` Option B (input-side silu+quant fusion), **not** `mhc_pre` F (mHC combine epilogue), and **not** `rmsnorm_quant_prefill` (MoE quant). Not deployable until a C550 per-channel combine exists; the follow-up docs specify the exact surface. |
| GAP-IDX-01: candidate-only scoring for the prefill consume pass (new int8 scorer) | new task | **UNOWNED → new task** | `dsv41_flash__indexer_consume_candidate_scan_metax` (new). Must coordinate with `indexer_score_stream` (owns indexer_k + index_score_reduce + the score stream) and `prefill_sparse_attn` (owns P1 consume **selection**). Do not modify `topk_among_blocks`/selection in this task. If the coordinator reads `indexer_score_stream`'s objective ("prefill int8 indexer score path") as covering the whole score path, fold this gap into that task instead of creating one; the audit's ownership reading follows the prompt's parenthetical (indexer_k + index_score_reduce). | Distinct from P1 (selection/gather/top-k) and from indexer_k/index_score_reduce: this gap is the consume-pass **score contraction** (full width → candidate width). NV's `candidate_scores.py` is a bf16/torch-path reference only; the int8 kernel is new work. Gate 0 must first measure the 128K consume share (currently an extrapolation). |
| GAP-MOE-02: `fill_padded_rows` strided variant | no-action | UNOWNED, low priority | **No action now.** Revisit only if a production trace shows `fill_padded_rows` >0.1 %. | <0.05 % estimated; no production trace item. |
| GAP-HYG-01a: `do_not_specialize`, bounded `_arange_cache` | owner | UNOWNED, hygiene | **`indexer_mask_topk`** takes it when it next touches `candidate_blocks.py` / `indexer.py`. | No steady-TPOT share; torch-fallback/first-request only. |
| GAP-HYG-01b: score-budget opt-in | owner | UNOWNED, hygiene | **`prefill_sparse_attn`** takes the 128K opt-in when it next touches `scoring.py`. | The committed score budget is already 2 GiB; 512 MiB is only a 128K explicit opt-in. |
| GAP-GRAPH-01: decoder-tail graph / decode-projection overlap | new task | UNOWNED, graph-level | **Graph/backend session** owns a CPU Gate 0; coordinator schedules a service window only after that Gate 0. | Not a kernel; the report (§12.4 P1) leaves it open. Do not bundle with GAP-MOE-01. |
| GAP-SCHED-01: HiCache/Gloo scheduler-loop sync | observe | UNOWNED, observation only | **Observe only.** Coordinator opens a task only if a 128K trace shows non-overlapped sync >0.5 %. | `0.72 ms/call` happens in idle spins and overlaps GPU work; changing it is a cross-rank consistency risk (report §10.4.4). |
| `moe_align` extended args (`write_inactive_prefix_count`, `map_invalid_experts_to_sentinel`, `pad_expert_ids`) | N/A | **N/A** | No action: N/A for the deployed model/backend (see rationale). | Deployment is EP1 (384 local experts); the NV args serve EP/DeepEP layouts. |
| `mask_topk_ids_to_int64` | N/A | **N/A** | No action: N/A for the deployed model/backend (see rationale). | NV SAIL hardware backend only (`NV: srt/hardware_backend/sail/moe/topk_ids.py:38-40`); MACA uses `mask_topk_ids`. |
| `moe_finalize_fuse_shared` out/PDL args | N/A | **N/A** | No action: N/A for the deployed model/backend (see rationale). | Only reached from the trtllm-gen runner, not the deployed mctlass/MCCL path. |
| `wo_a` groups=4 | N/A | **N/A** | No action: N/A for the deployed model/backend (see rationale). | Deployed checkpoint uses `n_local_groups=2` (`MX: srt/models/deepseek_v4.py:1350`); re-check only if the model config changes. |
| `V41_NEW` interleaved KV layout | N/A | **N/A** | No action: N/A for the deployed model/backend (see rationale). | Deployed decode is `flash_mla` 1.0.1 on the union/512 path; `V41_NEW` belongs to the FlashMLA 2026.09.30 kernels. |
| Router `moe_route_radix` / `moe_route_warp` | no-action | **NO GAP** | No action: no reachable delta for the deployed model; report to the router owner only if grouped routing is enabled. | DSV4.1 overrides grouped routing off and uses ungrouped `sqrtsoftplus` (`MX: srt/models/deepseek_v2.py:801-807`, `MX: srt/configs/deepseek_v4.py:90-95`), then `biased_topk_jit_kernel_impl` → `moe_fused_gate` (`MX: srt/layers/moe/topk.py:1475-1498,1541-1569`); NV's radix path needs `sigmoid` and the warp path needs `num_expert_group > 1` (`NV: srt/layers/moe/topk.py:2121-2136`). Both trees use the same Triton router for this model. The only reachable NV delta is the tied-max top-2 correction (`NV: kernels/ops/moe/moe_fused_gate.py:179-181` vs `MX: kernels/ops/moe/moe_fused_gate.py:245`) — correctness-only; report it to the router owner if the grouped branch is ever enabled. |
| All directions in `docs/gap_matrix.md` §2 | owner | **OWNED** | `qk_norm_rope`, `indexer_mask_topk`, `rmsnorm_quant_prefill`, `indexer_score_stream`, `prefill_sparse_attn`, `decode_attn`, `mhc_pre`, `comm_overlap` | No new candidate was produced against these. |


Owner evidence (folder + verbatim quote) is recorded in
`docs/ownership_map.md`. Compact list:

- `qk_norm_rope` — `.../dsv41_flash__qk_norm_rope_metax` — `prompt.md:26`
  "candidate_006 fixes both: int32/int64"; `docs/gate3_request.md:190`
  "candidate_007 improvement if needed; candidate_006 is frozen".
- `indexer_mask_topk` — `.../dsv41_flash__indexer_mask_topk_metax` —
  `STATUS.md:15` "Call sites: `candidate_blocks.select_candidate_block_mask`".
- `rmsnorm_quant_prefill` — `.../dsv41_flash__rmsnorm_quant_prefill_metax` —
  `STATUS.md:13` "the fused kernel itself is 613.9 us vs the 808 us".
- `indexer_score_stream` — `.../dsv41_flash__indexer_score_stream_metax` —
  `docs/handover.md:16-18` "DSV4.1 prefill int8 indexer score path ...
  indexer_k chain".
- `prefill_sparse_attn` — `.../dsv41_flash__prefill_sparse_attn_metax` —
  `STATUS.md:48` "now this task owns the **prefill-side indexer
  selection/writeback**".
- `decode_attn` — `.../dsv41_flash__decode_attn_metax` — `STATUS.md:18`
  "mcTlass union / 512 port re-verified".
- `mhc_pre` — `.../dsv41_flash__mhc_pre_metax` — `STATUS.md:4` "bitwise INT8
  epilogue validated; Gate 3 requested".
- `comm_overlap` — `.../dsv41_flash__comm_overlap_metax` — `STATUS.md:1`
  "comm-overlap-c550 (MCCL AllReduce exposure, decode)".

**Coordination note (`indexer_score_stream` vs GAP-IDX-01):** the prompt names
`indexer_score_stream` as owning `indexer_k + index_score_reduce`; GAP-IDX-01
is the consume-pass score contraction. If the coordinator reads
`indexer_score_stream` as covering the whole score path, fold GAP-IDX-01 into
that task instead of creating a new one. Recorded in `docs/gap_matrix.md` §2
and `docs/ownership_map.md`.


## 2. Coordinator actions requested

1. **GAP-MOE-01 is RE-OPENED as a vendor-extension feasibility, not a GPU/KDA
   task.** Gate 0 was re-run on the actual deployment (49477, MACA
   3.10.0.10.dsv41): a new `MaskedGroupedGEMMCombine` /
   `mctlassExMaskedGroupGemmCombine` surface exists, but it is **conditional
   NO-GO for immediate deployment** (only C600U FP4/FP8-blockwise kernels
   instantiated; no xcore1000/C550 combine; blockwise-gated wrapper vs
   per-channel int4/int8; EP-style `packed_recv_*` routing; SGLang 0.5.22 does
   not import it). Please **forward the narrowed request
   `.../dsv41_flash__moe_down_gemm_epilogue_metax/docs/vendor_request_moe_down_gemm_epilogue.md`
   (C500/C550 per-channel int8×int4 combine, or a `FusedMoeGEMM` per-channel
   combine output mode) to the mctlassEx owner and copy the
   `moe-gemm-c550` escalation owner** so both W4A8 asks land in one vendor
   thread. Do **not** schedule a GPU slot until a wheel with the C550
   per-channel combine appears; then re-run the hook check on the new wheel
   (do not trust the vendor summary) and request a single-GPU operator slot at
   M = 176 / 2539 / 8368 / 16384. Keep
   `enable_fused_moe_sum_all_reduce` / `--enable-fused-moe-sum-all-reduce`
   **OFF** on C550. Hold the follow-up task in vendor-feasibility state
   (`RE-OPENED / BLOCKED-VENDOR`) until the C550 per-channel combine exists.
2. **Create the GAP-IDX-01 task:**
   `dsv41_flash__indexer_consume_candidate_scan_metax` — start CPU-only
   golden-formula/scale work; the **first GPU evidence must be a
   coordinator-run 128K trace or counter** to replace the 2.8 % estimate
   (single request `long1`; never 8×128K). Only then build the int8
   candidate scorer.
3. **Keep the fused all-reduce separate.** If the vendor delivers the combine
   mode, the TP all-reduce part of NV's `FUSE_SUM_ALL_REDUCE` remains a
   `comm_overlap` (C7) ablation; do not bundle it into GAP-MOE-01 or the
   vendor request.
4. **Keep the eight current owners unchanged.** The audit found no direction
   that justifies taking scope from them; `indexer_score_stream` and
   `prefill_sparse_attn` are only asked to *coordinate* with GAP-IDX-01, not
   to extend scope.
5. **No service action is requested by this audit.** GAP-IDX-01 starts with
   CPU-only work; GPU slots are operator-level (single instance) until a
   candidate passes Gate 2, at which point the normal Gate 3 e2e protocol
   applies.

## 3. What was deliberately not done

- No code changes, no patches, no environment changes, no SSH writes.
- No GPU run, no `mx-smi` stress, no service start/stop/signal.
- No re-measurement of the report/trace numbers; every share is quoted from
  the cited source and labelled measured vs extrapolated.
- No competing candidate for any OWNED direction; no re-run of the closed
  directions in `docs/gap_matrix.md` §3 without new evidence.
