# Handoff — GAP-IDX-01 candidate-only consume scoring (Gate 0 complete)

Date: 2026-12-13/14. Mode: **CPU-only Gate 0**; no GPU, no service
start/stop/signal, no remote write, no code integration. Task
`dsv41_flash__indexer_consume_candidate_scan_metax`.

Deliverables in this task:

- `docs/gap0.md` — deployed identity/call chain, the exact candidate-only
  golden formula and scale/accumulation semantics vs the full-width int8 path,
  the `candidate_width*2 <= lc` gate (lc ≥ 32,768; 8K/15,360 ineligible), the
  exact estimate, the 128K trace/counter protocol, the frozen M grid, and the
  go/no-go.
- `docs/plan_gate1_gate3.md` — Gate 1 standalone int8 scorer A/B, Gate 2
  workspace integration (guarded, P1 selection interface), Gate 3 e2e
  protocol.
- `docs/handoff.md` — this file.

## 1. Verdict in one paragraph

**Conditional GO.** The deployed consume path re-scores the full compressed-KV
width on the four ratio-1 consumer layers (24/28/32/36) exactly as the audit
says; the candidate-only formula is derived and the gate arithmetic is exact.
The audit's 2.8 % estimate is a flat-share extrapolation; the indexer score is
the dominant quadratic term in prefill, so the modeled 128K consume share is
**10–12.5 %** of prefill kernel time, but the operator is **K-traffic/L2
bound** because per-row candidate gathering loses the full-width kernel's
cross-row K reuse. Realistic e2e Δ band is **3–9 %** for an operator speedup
`S_operator ∈ [1.5, 4]`. None of this is claimable until a coordinator-run
**single-request `long1` 128K trace/counter** exists (never 8×128K), a
**legal candidate route** is confirmed under the authoritative MetaX rules
(MCTlassEx/Base GEMM vs mcTriton Reduction), and the xcore1004
`LDS_TRANS`/swizzle constraints are checked. If the trace shows a consume
share < 0.5 %, the task stops as a negative.

Key source facts (cite `docs/gap0.md` for line-by-line):
- Golden formula: int8 dot (K=128, int32); RELU per head; fp32 weighted sum
  within 4 head quads; TF32 MMA cross-quad reduce; **K scale applied after the
  head sum**; Q scale is folded per (row, head) into `w_eff`
  (`main_norm_rope.cuh:770-789`); K payload/scale from the 132-byte int8 slot
  (`fused_norm_rope_v2_maca.cuh:268-299`, `fp4_indexer.py:17-28,565-596`).
  The wheel epilogue is confirmed live (`Int8MqaPolicy`, `mqa_epilogue.hpp`
  etc.; `docs/gap0.md` §2.1, `docs/run_log.md`).
- Gate: `candidate_width = min(2048, ceil(lc/8))*8`; eligible iff
  `2*candidate_width <= lc` → `lc >= 32,768`; 8K/15,360 fall back.
- Deployed model: candidate source = layer 20 (ratio 1), consumers =
  24/28/32/36 (ratio 1), full-top-k = 2/8/14 (ratio 2). Ratio-2/ratio-4 gate
  rows in the audit are not reachable in this checkpoint.
- Consume is **60 %** of the score total at the measured tail geometry (4 of
  the 5 ratio-1 calls), not 50 %.
- The 8× is per row (tail); a from-scratch causal prefill is **4.0–4.3×**
  aggregate (the causal ramp, not the early chunks, is the reason).
- Installed wheel writes **global flat-KV columns**; the 128K single request
  (`start=0`) is unaffected, but the candidate path is guarded to one request
  per batch. This task does not fix the column convention.
- MetaX rules (authoritative): GEMM → MCTlassEx/Base; reduction/elementwise/
  layout → mcTriton; TileLang / hand-written CUDA-C++ / CuTe-DSL /
  `torch.compile` forbidden; xcore1004 has no `LDS_TRANS`; MACA swizzle-mask
  semantics differ; no hardware counters.

**Resume status (2026-12-14 05:2x, W1 window closed):** the remote task dir
was absent → staged with `scripts/resync_after_container.sh --container-up`
(10 files, `sha256sum -c` OK). Gate 1 Step 0 ran on **GPU7**
(`0000:e4:00.0`, UUID `GPU-47586373-…`, NUMA 6, `taskset 96-111,224-239`):
mcTriton int8 `tl.dot` is **bit-exact** for `M64×N64×K128` and the heads-as-M
`M32` case, for B `[K,N]` and `tl.trans(B [N,K])`; the LLIR has the integer
MMA and **no `lds_trans`** (`runs/gate1_step0/probe.json`). The DeepGEMM
epilogue is confirmed live. Next: candidate kernel + correctness + standalone
A/B; the 128K service trace/counter is still a coordinator action.

## 2. Coordinator actions

The W1 Gate 3 window closed at ~05:2x on 2026-12-14; the service is stopped and
container 49477 is stable. On resume, action 1 was completed read-only and
Gate 1 Step 0 started on GPU7 (single card). Action 2 (the 128K service
trace/counter) still needs a coordinator GPU service window.

1. **DONE (2026-12-14, read-only) — DeepGEMM header check on container 49477**
   (MACA 3.10.0.10, mcoplib 0.4.15). Confirmed: `int8_mqa_logits` has no
   `max_seqlen_k`, `backend='maca_c'`; `Int8MqaPolicy` uses `Accum=INT4`
   (int32), an int8 `16x16x16` MMA on xcore1004, exact integer ReLU, fp32
   weighted pair FMA, `mqa_quad_reduce_tf32` across four head quads, and the
   **kv scale after the cross-head reduction**
   (`mqa_dtype_policy.hpp:67-142,235-338`, `mqa_epilogue.hpp:60-84`,
   `mqa_reduce.hpp:28-48`, `nonpaged/dense_kv128.hpp:193-260`). Header hashes
   and live-tree hashes are in `docs/run_log.md`; semantics are folded into
   `docs/gap0.md` §2.1/§2.3. **Action #1 closed.**
2. **One GPU service window, single request only:** capture the 128K `long1`
   trace/counter per `docs/gap0.md` §5 — `role` (publish/consume/full-topk),
   `layer_id`, `rows`, `lc_max`, `blocks_width`, tile width, work
   (`Σ rows×lc`, `Σ rows×16,384`), event and wall µs, and the prefill kernel
   time. **Never 8×128K.** Stop and record a negative if the consume share is
   < 0.5 %.
3. **One idle C550 GPU** afterwards for the Gate 1 legal-route probe and
   operator A/B, then a single-instance service window for Gate 3 only if
   Gate 1 passes.
4. **Rules contract (resolved):** `llm/docs/metax_kernel_optimization_rules.md`
   now exists (committed `9d37021`, copied in) and is authoritative; the
   NVIDIA `llm_kernel_optimization_rules.md` is **not** the MetaX contract.
   The candidate route is by operator category: MCTlassEx → MCTlass Base for
   the GEMM, mcTriton for reduction/elementwise/layout; TileLang,
   hand-written CUDA-C++, CuTe-DSL and `torch.compile` are forbidden. Confirm
   at the Gate 1 kickoff whether the fused score op is a Dense GEMM or a
   Reduction (and whether an authored MCTlass Base epilogue is acceptable).
   The device is **xcore1004**: no `LDS_TRANS`; MACA swizzle-mask semantics
   differ from NVIDIA's. MACA has **no hardware counters** — use
   `torch.profiler` + `mcTracer` + a measured roofline.
5. **Bench assets:** the rules name `standalone_metax_benchmark_template.py`,
   `metax_bench_common/` and `platforms/metax.py`; they are not in this
   worktree snapshot. Resolve them from the committed repo or container before
   Gate 1.

## 3. Coordination messages (do not take over their scope)

- **`indexer_score_stream`** (owns `scoring.py` / the score stream):
  - add the `_SCORE_TILE_STATS` counter (mirror `_CAND_TOPK_STATS`) or agree
    to the equivalent; the two role tags live at the `score_tiles` call sites
    in `dense_blocks.py`, which P1 is already editing;
  - confirm the wheel epilogue and the live budget;
  - the global-column finding is theirs; this task only guards around it.
- **`prefill_sparse_attn` P1** (owns consume selection):
  - expose a **candidate-ordered** selection entry (or `candidate_only=True`)
    using the existing `topk_transform_v1` with `page_size=8`,
    `page_table=blocks`; their AOT guard `flat_width <= 16384` equals the
    candidate width;
  - this task does **not** modify `topk_among_blocks`, `candidate_topk`, or
    any selection code; the score kernel output is `[rows, 16,384]` fp32 in
    block order with `-inf` invalid.
- No overlap with `indexer_mask_topk` (decode mask/top-k), `qk_norm_rope`,
  `rmsnorm_quant_prefill`, `decode_attn`, `mhc_pre`, `comm_overlap`.

## 4. Corrections to the audit dossier (already applied in `docs/gap0.md` §8)

1. `_prefill_score_budget_bytes` is NV-only (`NV: scoring.py:370-374`); MX
   uses a fixed `_DEEP_GEMM_SCORE_BUDGET_BYTES = 512 << 20`
   (`MX: scoring.py:46`), matching the deployed 0.5.22 change (report lines
   703-704, 1311). Do not change the budget in this task.
2. Ratio-2/ratio-4 candidate-consume rows are not reachable in the served
   checkpoint; only ratio-1 consumers exist.
3. Consume share of the score path is 60 %, not 50 %.
4. The per-row 8× does not make a from-scratch prefill 8×; it is 4.0–4.3×
   aggregate.
5. The candidate scorer is K-traffic/L2-bound, not a free 8× GEMM win; the
   Gate 1 A/B must measure `S_operator` and the achieved bandwidth.
6. The installed wheel's global-column output is an equivalence-test caveat;
   single-request 128K is unaffected.
7. The authoritative MetaX rules doc is now present (`9d37021`); the NVIDIA
   rules doc is not the contract. Candidate routing and the xcore1004
   LDS_TRANS/swizzle constraints are applied in `gap0.md` §2.5 and the plan
   §1.2.

## 5. What was deliberately not done

- No GPU run, no `mx-smi`, no service start/stop/signal, no SSH/remote write.
- No code changes, no patches, no environment changes.
- No modification of `topk_among_blocks`/selection or `scoring.py`.
- No re-measurement of the report/trace numbers; every share is quoted and
  labelled measured `[M]` vs extrapolated `[E]`.

## 6. Resume checklist

1. Read `docs/gap0.md` §2.5/§5 and `docs/plan_gate1_gate3.md` §0–1.
2. Confirm the coordinator's 128K trace/counter result: consume calls,
   `blocks_width == 2048`, `lc_max >= 32,768`, share vs 0.5 %.
3. Confirm the operator category and the legal candidate route (MCTlassEx →
   MCTlass Base vs mcTriton Reduction) and probe the platform with
   `platforms/metax.py --json` (xcore1004; no LDS_TRANS; MACA swizzle
   semantics).
4. If GO: run the Gate 1 Step-0 legal-route probe on the assigned idle C550,
   then the scorer and the frozen workload grid (wall + event latency; no
   hardware counters).
5. Record every gate's evidence in `docs/results.md` / `docs/run_log.md`; a
   negative is a first-class result.
