# Handoff — nv→metax gap audit (CPU-only)

Date: 2026-12-13 (updated 2026-12-14). Mode: `cpu_only_source_audit`.
**No GPU, no service start/stop/signal, no remote write, no benchmark, and no
integration was performed.** All deliverables are under this task's `docs/`:

- `docs/gap_matrix.md` — ranked matrix, nv/metax file:line, trace shares,
  OWNED markers, prior-evidence and N/A sections.
- `docs/dossier_moe_down_gemm_sum_epilogue.md` — Gate 0 dossier for GAP-MOE-01.
- `docs/dossier_prefill_consume_candidate_scan.md` — Gate 0 reference dossier
  for GAP-IDX-01 (OWNED by `prefill_sparse_attn` P1 consume; not a competing
  candidate and not a proposed task).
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
Hashed on 49477 (8–10-hex prefixes; full sha256 not captured): `libmctlassEx.so`
`35bb2c9725...` (554,477,760 B; `gap0.md@b4fceaa:60,197`), `mctlassEx.h`
`6809b894...` (473 lines; `gap0.md@b4fceaa:61,155`), `FusedMoeGEMM.py`
`55043afb...` (8,652 B / 175 lines; `gap0.md@b4fceaa:64,142`),
`MaskedGroupedGEMMCombine.py` `772bb7e5...` (8,847 B / 199 lines;
`gap0.md@b4fceaa:65,173`). **This audit run did not re-probe the deployment
or the mctlassEx surface; these are prior evidence from the 49477 follow-up,
recorded for provenance only.** The `gap0.md` line citations are pinned to
commit `b4fceaa89a35e19cff97491ad607ebbf8e4cecfb` of the follow-up task; the
live worktree listed below has moved, so reproduce them with
`git -C <follow-up task dir> show b4fceaa89a35e19cff97491ad607ebbf8e4cecfb:llm/dsv41_flash__moe_down_gemm_epilogue_metax/docs/gap0.md`.
The inline hash prefixes and sizes are the primary provenance; the pinned
commit is the navigation baseline.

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

These are live worktree paths; the audit's line citations are pinned to
`b4fceaa89a35e19cff97491ad607ebbf8e4cecfb` of this task, not the live tip.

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
| GAP-IDX-01: candidate-only scoring for the prefill consume pass (new int8 scorer) | owner | **OWNED** (`prefill_sparse_attn`, P1 consume) | **`prefill_sparse_attn`** owns it via its P1 consume scope: `prompt.md:24-29` names `prefill_sparse_attn (P0c + P1 consume)`, and the report §12.9 Phase-2 table (line 1555) assigns prefill consume/publish top-k to `kda-idxscores` → `prefill-sparse-attn-c550` Phase 2. The Gate-0 dossier is handed to this owner as a reference; the audit proposes no new task. If the coordinator wants the score contraction separated, it is an explicit coordinator split to the owner's scope, not an audit-proposed competing task. `indexer_score_stream` keeps `indexer_k + index_score_reduce` only. | This is the consume-pass **score contraction** (full width → candidate width) inside the consume pass owned by `prefill_sparse_attn`; selection (`topk_among_blocks`) is that same owner's P1 surface, not a separate task. NV's `candidate_scores.py` is a bf16/torch-path reference only; the int8 kernel is new work. Gate 0 must first measure the 128K consume share (currently an extrapolation). |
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
| Router `moe_route_radix4` / `moe_route_warp` | no-action | **NO GAP** | No action: no reachable delta for the deployed model; report to the router owner only if grouped routing is enabled. | DSV4.1 overrides grouped routing off and uses ungrouped `sqrtsoftplus` (`MX: srt/models/deepseek_v2.py:801-807`, `MX: srt/configs/deepseek_v4.py:90-95`), then `biased_topk_jit_kernel_impl` → `moe_fused_gate` (`MX: srt/layers/moe/topk.py:1475-1498,1541-1569`); NV's CUDA `moe_route_warp` needs `num_expert_group > 1` with a `sigmoid` scoring check (`NV: srt/layers/moe/topk.py:2121-2136`), and the alternative `moe_route_radix4` is the ROCm/AITER branch (`NV: srt/layers/moe/topk.py:2237`), gated by `SGLANG_K3_RADIX4_TOPK` (`:2253-2254`) and specialized for K3 (`:2259-2264`), so neither applies. Both trees use the same Triton router for this model. The only reachable NV delta is the tied-max top-2 correction (`NV: kernels/ops/moe/moe_fused_gate.py:179-181` vs `MX: kernels/ops/moe/moe_fused_gate.py:245`) — correctness-only; report it to the router owner if the grouped branch is ever enabled. |
| All directions in `docs/gap_matrix.md` §2 | owner | **OWNED** | `qk_norm_rope`, `indexer_mask_topk`, `rmsnorm_quant_prefill`, `indexer_score_stream`, `prefill_sparse_attn`, `decode_attn`, `mhc_pre`, `comm_overlap` | No new candidate was produced against these. |

**Dossier coverage.** `prompt.md:32` asks for Gate 0 dossiers for the top 2
unowned gaps. The audit found one unowned gap with a non-trivial production
share (GAP-MOE-01) and produced its dossier. The second dossier is for
**GAP-IDX-01**, which is OWNED by `prefill_sparse_attn` (P1 consume) and is
retained as an owner reference, not a competing candidate. The #2 unowned row,
GAP-MOE-02 (`fill_padded_rows` strided), is **no-action**: estimated <0.05 %
prefill with no production trace item, so no Gate 0 dossier is warranted (see
§1 and `docs/gap_matrix.md` §5).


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

**Ownership note (`prefill_sparse_attn` owns GAP-IDX-01):** the task prompt
(`prompt.md:24-29`) names `prefill_sparse_attn (P0c + P1 consume)`, and the
report §12.9 Phase-2 table (line 1555) assigns prefill consume/publish top-k
to `kda-idxscores` → `prefill-sparse-attn-c550` Phase 2. GAP-IDX-01 is the
consume pass's score contraction, so it is inside P1 consume and is marked
**OWNED**; no new task is proposed and no competing candidate is created.
`indexer_score_stream` keeps `indexer_k + index_score_reduce` only. Recorded
in `docs/gap_matrix.md` §2 and `docs/ownership_map.md`.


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
2. **Hand GAP-IDX-01 to `prefill_sparse_attn` as an OWNED-direction
   reference.** No new task. The Gate-0 dossier proposes the owner's next
   step: a **coordinator-run 128K trace or counter** to replace the 2.8 %
   estimate (single request `long1`; never 8×128K), then, only if the share
   justifies it, the candidate-only int8 scorer. If the coordinator wants the
   score contraction separated from P1 consume, make that an explicit
   coordinator split to the owner's scope; the audit does not propose a
   competing task.
3. **Keep the fused all-reduce separate.** If the vendor delivers the combine
   mode, the TP all-reduce part of NV's `FUSE_SUM_ALL_REDUCE` remains a
   `comm_overlap` (C7) ablation; do not bundle it into GAP-MOE-01 or the
   vendor request.
4. **Keep the eight current owners unchanged.** GAP-IDX-01 stays inside
   `prefill_sparse_attn`'s P1 consume; no new task and no scope moved.
   `indexer_score_stream` keeps `indexer_k + index_score_reduce` only. The
   GAP-IDX-01 dossier is a reference the owner may use.
5. **No service action is requested by this audit.** The GAP-IDX-01 reference
   starts with CPU-only measurement; GPU slots are operator-level (single
   instance) until a candidate passes Gate 2, at which point the normal
   Gate 3 e2e protocol applies.

## 3. What was deliberately not done

- No code changes, no patches, no environment changes, no SSH writes.
- No GPU run, no `mx-smi` stress, no service start/stop/signal.
- No re-measurement of the report/trace numbers; every share is quoted from
  the cited source and labelled measured vs extrapolated.
- No competing candidate for any OWNED direction; no re-run of the closed
  directions in `docs/gap_matrix.md` §3 without new evidence.
