# Handoff — nv→metax gap audit (CPU-only)

Date: 2026-12-13. Mode: `cpu_only_source_audit`; **no GPU, no service
start/stop/signal, no SSH write, no code integration was performed.** All
deliverables are under this task's `docs/`:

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
Hashed on 49477: `libmctlassEx.so` `35bb2c9725...`, `mctlassEx.h`
`6809b894...`, `FusedMoeGEMM.py` `55043afb...`, `MaskedGroupedGEMMCombine.py`
`772bb7e5...`.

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

| gap / direction | status | proposed owner | rationale / boundary |
|---|---|---|---|
| GAP-MOE-01: weighted top-k sum fused into the W4A8 down-GEMM epilogue (mctlassEx/MCTlass) | **UNOWNED → follow-up task created; Gate 0 re-run: RE-OPENED / vendor feasibility pending (conditional NO-GO for immediate deployment)** | `dsv41_flash__moe_down_gemm_epilogue_metax` (created; MCTlass/library owner). The 49477 re-probe found a new `MaskedGroupedGEMMCombine` API, but only C600U blockwise kernels are instantiated; narrowed ask = C500/C550 per-channel int8×int4 combine. Coordinate with the `kda-tasks/moe-gemm-c550` escalation owner (one vendor thread); `comm_overlap` C7 owns only the fused all-reduce follow-up. | This is the only measured >1 % unowned prefill item (1.17 %, `moe_sum_reduce` at the copy roofline). It is **not** `moe-gemm-c550` Option B (input-side silu+quant fusion), **not** `mhc_pre` F (mHC combine epilogue), and **not** `rmsnorm_quant_prefill` (MoE quant). Not deployable until a C550 per-channel combine exists; the follow-up docs specify the exact surface. |
| GAP-IDX-01: candidate-only scoring for the prefill consume pass (new int8 scorer) | **UNOWNED → new task** | `dsv41_flash__indexer_consume_candidate_scan_metax` (new). Must coordinate with `indexer_score_stream` (owns indexer_k + index_score_reduce + the score stream) and `prefill_sparse_attn` (owns P1 consume **selection**). Do not modify `topk_among_blocks`/selection in this task. If the coordinator reads `indexer_score_stream`'s objective ("prefill int8 indexer score path") as covering the whole score path, fold this gap into that task instead of creating one; the audit's ownership reading follows the prompt's parenthetical (indexer_k + index_score_reduce). | Distinct from P1 (selection/gather/top-k) and from indexer_k/index_score_reduce: this gap is the consume-pass **score contraction** (full width → candidate width). NV's `candidate_scores.py` is a bf16/torch-path reference only; the int8 kernel is new work. Gate 0 must first measure the 128K consume share (currently an extrapolation). |
| GAP-MOE-02: `fill_padded_rows` strided variant | UNOWNED, low priority | Fold into a future MoE dispatch-prep hygiene task, or record as no-action. | <0.05 % estimated; no production trace item. |
| GAP-HYG-01: `do_not_specialize`, bounded `_arange_cache`, score-budget opt-in | UNOWNED, hygiene | Fold into the owning indexer task when it next touches those files (`indexer_mask_topk`, `prefill_sparse_attn`), or a small hygiene task. | No steady-TPOT share; torch-fallback/first-request only. The committed score budget is already 2 GiB; 512 MiB is only a 128K explicit opt-in. |
| GAP-GRAPH-01: decoder-tail graph / decode-projection overlap | UNOWNED, graph-level | No existing dsv41 task; propose a CPU Gate 0 owned by the graph/backend session, then ask the coordinator for a service window. | Not a kernel; the report (§12.4 P1) leaves it open. Do not bundle with GAP-MOE-01. |
| GAP-SCHED-01: HiCache/Gloo scheduler-loop sync | UNOWNED, observation only | No owner proposed. | `0.72 ms/call` happens in idle spins and overlaps GPU work; changing it is a cross-rank consistency risk (report §10.4.4). Record and observe. |
| `moe_align` extended args (`write_inactive_prefix_count`, `map_invalid_experts_to_sentinel`, `pad_expert_ids`) | **N/A** | — | Deployment is EP1 (384 local experts); the NV args serve EP/DeepEP layouts. |
| `mask_topk_ids_to_int64` | **N/A** | — | NV SAIL hardware backend only (`NV: srt/hardware_backend/sail/moe/topk_ids.py:38-40`); MACA uses `mask_topk_ids`. |
| `moe_finalize_fuse_shared` out/PDL args | **N/A** | — | Only reached from the trtllm-gen runner, not the deployed mctlass/MCCL path. |
| `wo_a` groups=4 | **N/A** | — | Deployed checkpoint uses `n_local_groups=2` (`MX: srt/models/deepseek_v4.py:1350`); re-check only if the model config changes. |
| `V41_NEW` interleaved KV layout | **N/A** | — | Deployed decode is `flash_mla` 1.0.1 on the union/512 path; `V41_NEW` belongs to the FlashMLA 2026.09.30 kernels. |
| Router `moe_route_radix` / `moe_route_warp` | **NO GAP** | — | DSV4.1 overrides grouped routing off and uses ungrouped `sqrtsoftplus` (`MX: srt/models/deepseek_v2.py:801-807`, `MX: srt/configs/deepseek_v4.py:90-95`), then `biased_topk_jit_kernel_impl` → `moe_fused_gate` (`MX: srt/layers/moe/topk.py:1475-1498,1541-1569`); NV's radix path needs `sigmoid` and the warp path needs `num_expert_group > 1` (`NV: srt/layers/moe/topk.py:2121-2136`). Both trees use the same Triton router for this model. The only reachable NV delta is the tied-max top-2 correction (`NV: kernels/ops/moe/moe_fused_gate.py:179-181` vs `MX: ...:245`) — correctness-only; report it to the router owner if the grouped branch is ever enabled. |
| All directions in `docs/gap_matrix.md` §2 | **OWNED** | `qk_norm_rope`, `indexer_mask_topk`, `rmsnorm_quant_prefill`, `indexer_score_stream`, `prefill_sparse_attn`, `decode_attn`, `mhc_pre`, `comm_overlap` | No new candidate was produced against these. |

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
