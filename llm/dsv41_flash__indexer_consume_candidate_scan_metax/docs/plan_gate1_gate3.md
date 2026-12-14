# Plan — Gate 1 / Gate 2 / Gate 3 for GAP-IDX-01 candidate-only consume scoring

Task: `dsv41_flash__indexer_consume_candidate_scan_metax`. Gate 0 is
`docs/gap0.md` (CPU-only, conditional GO). This plan is **not started**: no
GPU, no service, no code integration until the coordinator grants the queued
128K trace/counter and then a single idle C550 GPU.

MetaX-KernelWiki used for the KB facts:
`external/MetaX-KernelWiki` @ `738a1268…` (cutoff 2026-11-30); record the
pages consulted and re-verify SDK-specific claims on the deployment container
(rules §7).

Hard boundaries (unchanged from the prompt, updated to the authoritative
MetaX rules):

- **`llm/docs/metax_kernel_optimization_rules.md` is the contract** (committed
  `9d37021`); the NVIDIA `llm_kernel_optimization_rules.md` is not. Candidate
  routing is by operator category (rules §3): **GEMM → MCTlassEx → MCTlass
  Base**; **norm/RoPE/elementwise/reduction/layout → mcTriton**. TileLang-MACA,
  hand-written CUDA-C++, CuTe-DSL and `torch.compile` are **forbidden routes**.
- Do **not** modify `topk_among_blocks` / selection: owned by
  `prefill_sparse_attn` P1.
- Coordinate with `indexer_score_stream`: owns `scoring.py`, the score stream,
  and the wheel/header facts.
- NV `candidate_scores.py` is a bf16/torch **structural** reference, not a
  port.
- Platform facts are probed, not assumed (rules §2); the device is
  **xcore1004** (no `LDS_TRANS`; MACA swizzle-mask semantics differ from
  NVIDIA's).
- Publish (`_publish_prefill_blocks`) and the three full-top-k score passes
  are out of scope; only the four ratio-1 consume calls (layers 24/28/32/36)
  are addressable.

---

## 0. Gate sequence and evidence chain

```
Gate 0 (done, CPU)        source formula, gate arithmetic, estimate, workload rows
   |
   +-- coordinator (QUEUED after the qk Gate 3 arm sequence; no GPU now):
   |     1 read-only DeepGEMM header check on container 49477
   |       (MACA 3.10.0.10, mcoplib 0.4.15) - CPU
   |     1 single-request long1 128K trace/counter - GPU service window
   |
   v
Gate 1 (one idle C550 GPU): legal-route probe -> candidate scorer -> standalone A/B
   |
   v
Gate 2 (workspace copy, no service): integration behind a guarded env flag,
        candidate-ordered selection from P1, fallback proof, activation counters
   |
   v
Gate 3 (coordinator window, single instance): e2e A/B at 128K long1
        (+ 8K/15,360 regression arms), activation proof, QA/rollback
```

Each gate produces its own evidence files; a gate that fails is recorded as a
negative and does not promote.

---

## 1. Gate 1 — standalone int8 candidate scorer A/B (one idle C550 GPU)

### 1.1 Entry criteria

1. The coordinator-run 128K counter/trace exists and shows
   `blocks_width == 2048`, `lc_max >= 32,768` on the four consume calls, and a
   consume share that clears the 0.5 % rule (`docs/gap0.md` §5.4).
2. **DONE 2026-12-14 — read-only DeepGEMM header check on container 49477**
   (MACA 3.10.0.10, mcoplib 0.4.15): `int8_mqa_logits` has no
   `max_seqlen_k`, `backend='maca_c'`; the int8 nonpaged epilogue is
   `Int8MqaPolicy` (`Accum=INT4`, 16x16x16 int8 MMA on xcore1004), exact
   integer ReLU, fp32 weighted pair FMA, `mqa_quad_reduce_tf32` across the
   four head quads, and **kv scale after the cross-head reduction**
   (`mqa_dtype_policy.hpp:67-142,235-338`, `mqa_epilogue.hpp:60-84`,
   `mqa_reduce.hpp:28-48`, `nonpaged/dense_kv128.hpp:193-260`; evidence in
   `docs/run_log.md`, semantics in `docs/gap0.md` §2.1/§2.3). The remaining
   Step-0 question is the **candidate-side lowering**, not the baseline
   contract.
3. One idle C550 GPU assigned by `KDA_GPU_ID` (physical id from `mx-smi -L`,
   set as `CUDA_VISIBLE_DEVICES`/`MACA_VISIBLE_DEVICES`); record physical id,
   PCI bus id, UUID, and before/after idle state (rules §6) in
   `docs/run_log.md`.
4. Platform facts probed on the target container with
   `platforms/metax.py --json --device "$KDA_GPU_ID"` (rules §2): MACA SDK /
   KMD / BIOS, PyTorch, mcTriton, mcoplib, SGLang build string, loaded `.so`
   paths. A wiki page is a lead, not evidence.
5. The MetaX bench assets named by the rules (`standalone_metax_benchmark_template.py`,
   `metax_bench_common/`, `platforms/metax.py`) are present; this worktree
   snapshot does not contain them, so resolve them from the committed repo or
   the container before starting. Do not substitute the NVIDIA template
   silently (rules §1).
6. **Route classification confirmed by the coordinator** (see 1.2): Dense GEMM
   (MCTlassEx → MCTlass Base) vs Reduction (mcTriton) vs "anything else"
   (rules §3 → no candidate).

### 1.2 Step 0 — legal candidate route (timeboxed probe)

The authoritative rules route by operator category; do not run a linear
"try every framework" waterfall. The operator is a fused dense int8
contraction + reduction (M=32 heads, N=16,384 candidate columns, K=128, int32
accumulator; RELU-per-head + weighted head sum + post-sum K scale + mask).
It is **per query row** with the row's own gathered K (a batch of ~1,024
independent contractions with row-specific B), not one shared-B dense GEMM;
the exact-match/grouping check must cover that.
The **baseline** epilogue is already confirmed from the live wheel
(`Int8MqaPolicy`: int32 per-head dot via 16x16x16 int8 MMA on xcore1004;
exact integer ReLU; fp32 weighted FMA per head quad; TF32 MMA cross-quad
reduce; kv scale after). The probe therefore tests only whether a **legal
candidate route** can reproduce it.

**Step-0 result (2026-12-14, GPU7): mcTriton int8 route PASS.** `tl.dot` with
int8 A/B and an int32 accumulator is exact on xcore1004 for
`M64≤N64×K128`, for `B [K,N]` loaded directly **and** for `tl.trans(B [N,K])`
(all 4096/4096 / 2048/2048 cells exact, max abs 0); the LLIR contains the
integer MMA and **no `lds_trans`** (`docs/run_log.md`,
`runs/gate1_step0/probe.json`). Remaining Step-0 items: MCTlassEx/Base
inventory on MACA 3.10.0.10 and the coordinator's category confirmation.

1. **GEMM route check (primary classification).**
   - **MCTlassEx** exact-match: dtype (int8 A/B, C bf16 — not fp32), layout
     (TNT only in the shipped library), stride/alignment (K % 16 == 0), scale
     layout (per-column in the GEMM epilogue), grouping, SDK version, and
     confirmed binary instantiation. `ScaledGEMM` **fails** on C dtype, scale
     order, and the RELU/head-reduce/post-sum-scale epilogue
     (`[KB]` `wiki/api/mctlass-ex-scaled-gemm.md`). The KB is **SDK 3.8.2.6**
     evidence; re-verify the surface and the shipped symbols against the
     deployment's MACA 3.10.0.10 / mcoplib 0.4.15 container before relying on
     the negative.
   - **MCTlass Base**: dense INT8 specializations with
     `ElementAccumulator = int32` exist (`[KB]`
     `wiki/api/mctlass-authoring-guide.md`), but the stock
     `LinearCombinationClamp` epilogue is not this reduction. The route is
     viable only with a real specialization, or an authored MCTlass Base
     epilogue (built with `mxcc`) that the coordinator accepts as MCTlass
     Base. Otherwise rules §3 → **no candidate**; record the negative.
   - **MCTlass proof** (rules §5.1): selected specialization, compile, kernel
     launch, output written, independent-reference match. `can_implement()` /
     `Status::kSuccess` are not output checks.
2. **Reduction route check (if the coordinator classifies it as Reduction).**
   - mcTriton int8 `tl.dot` (`A [BM,128]` int8 × `B [128,BN]` int8 → int32),
     validated against a torch int32 reference. KernelWiki documents only fp16
     matmul examples (`[KB]` `wiki/languages/mctriton.md`), so this is
     unverified today.
   - **xcore1004 has no `LDS_TRANS`** (the xcore1500 path;
     `[KB]` `wiki/api/mctlass-layout.md:20`,
     `wiki/api/mctlass-cute-layer.md:71`). The probe must show the
     `tl.dot`/`tl.trans` lowering does **not** require a shared-memory
     transpose: load K as `[K,BN]` directly, or use a layout that avoids it.
   - **MACA swizzle masks differ from NVIDIA's**: use the SDK's `Maca*`
     layout/iterator types; never copy an NVIDIA swizzle mask. Verify the
     layout against the MMA fragment order and the shared-memory iterator
     (wrong layout ⇒ wrong result, not a perf regression).
3. **Forbidden routes:** TileLang-MACA/TileOPs, hand-written CUDA-C++,
   CuTe-DSL, `torch.compile`, other vendors' frameworks.
4. **Decision:** confirmed legal route → implement it; no legal route →
   record the negative (rules §3) and stop before Gate 2. A two-kernel split
   (stock MCTlass GEMM → mcTriton reduce) is rejected on the 32-head
   intermediate (2 MiB/row at N=16,384).

### 1.3 Candidate kernel — contract (whichever legal route is confirmed)

Signature (task-local, both sides identical):

```
candidate_scores_int8(
    q_int8      [rows, 32, 128] int8       # deployed q, unchanged
    w_eff       [rows, 32]      fp32       # deployed weights (Q scale folded in)
    k_payload   [columns, 128]  int8       # flat-K payload (deployed gather)
    k_scale     [columns]       fp32       # flat-K per-position scale
    blocks      [rows, 2048]    int32      # published blocks, -1 padded
    lens        [rows]          int32      # compress_lens per row
    lc          int              # request-level visible length (gate value)
    out         [rows, 16384]   fp32       # candidate/block order, -inf invalid
) -> None
```

Implementation rules (from `docs/gap0.md` §2):

1. Candidate slot `m` ↔ `b = blocks[r, m//8]`, `pos = b*8 + m%8`.
2. Valid iff `b >= 0`, `pos < lens[r]`, `pos < lc`; else write `-inf`.
3. K row = flat-K column `request_start + pos` (single-request guard:
   `request_start == 0`); `k_scale` is the per-position fp32 scale.
4. int8 dot with **int32** accumulation, `K=128`; RELU per head; multiply by
   `w_eff[r,h]`; sum over 32 heads; multiply by `k_scale[pos]` **after** the
   sum; fp32 output.
5. Reproduce the deployed `mqa_quad_reduce_tf32` reduction tree if confirmed;
   otherwise document the difference and pass the tolerance gate.
6. No host syncs, no allocations in the timed path; current stream; output
   preallocated; gather in-kernel (do not materialize a per-row contiguous K
   copy — that doubles the K traffic).
7. Tuning axes for the A/B: row grouping `BM ∈ {1,2,4,8,16}` (L2 reuse of
   adjacent rows' block sets), candidate tile `BN ∈ {32,64,128}`, heads as the
   dot `M` dimension (NV-style `[H,BN]`), `num_warps ∈ {4,8}` (power of two on
   MACA). The candidate must exploit L2; the K-traffic model is in
   `docs/gap0.md` §4.3. On xcore1004, any B-transpose must avoid the absent
   LDS_TRANS path; use a `[K,BN]` load or an SDK layout iterator instead.

Baseline adapter (rules §4): the deployed `flat_index_logits_tiles` →
`deep_gemm.int8_mqa_logits` path is a **binary/API baseline** (prebuilt
DeepGEMM wheel, no checkable source). Call the exact deployed API through a
task-local adapter; record package/version/symbol and the loaded `.so` path,
plus the row tiling (`512 << 20`) — `[rows=1024, lc=131,072]` per tile. Both
sides use the same inputs, current stream, preprocessing and
output-allocation policy; if the baseline allocates a fresh output, the
candidate adapter must match that policy and the call cost is reported
separately. Do not claim a source baseline for the vendor op.

### 1.4 Correctness (must pass before any timing counts)

Report the two error layers separately and freeze them **before** tuning
(rules §9):

```
E_baseline_oracle    = Error(Baseline, independent Oracle)
E_candidate_baseline = Error(Candidate, Baseline)
```

Establish the baseline's numerical envelope first (the int8 `int8_mqa_logits`
TF32 epilogue is part of it); do not widen the candidate tolerance to hide a
baseline/oracle definition problem.

Oracle chain, strongest first:

1. **Golden torch reference** (independent of DeepGEMM): dequantize q/K with
   the derived scales, int32 dot, RELU, weighted sum in fp64, K scale, mask.
   Compare candidate vs reference at candidate columns: exact int32 dot;
   fp32/ULP tolerance from `llm_correctness_contract.md`; report max abs/ULP.
2. **Deployed full-width comparison**: `int8_mqa_logits` on the same rows,
   gather its values at the candidate columns; target bitwise, else report
   max abs and the selected-score multiset after the P1 selection.
3. **Selection equivalence**: run the P1 candidate-ordered selection (AOT
   `topk_transform_v1`, `page_size=8`, `page_table=blocks`; their guard
   `flat_width <= 16384`) on both score buffers; the selected-score multiset
   must be identical; positions may differ only on exact ties.
4. **Masking/edge grid**: `-inf` at `b<0`, `pos>=lens`, `pos>=lc`; `lc % 8 != 0`
   (partial newest block); rows with fewer than 2048 real blocks; `lens=0`;
   duplicate block ids; `w_eff` negative/zero; `k_scale` at the `1e-4` floor;
   poisoned outputs (no stale/partial writes); empty rows.
5. **Fallback bitwise**: for `lc ∈ {8,192, 15,360, 32,767}` the candidate path
   is not dispatched and the deployed call is bit-identical (poisoned buffers;
   no candidate writes).

No benchmark number is valid if any grid row fails or is skipped.

### 1.5 Benchmark (frozen workloads from `docs/gap0.md` §7)

- Harness: the MetaX template named by the rules
  (`standalone_metax_benchmark_template.py` + `metax_bench_common/`), reused
  unchanged; isolated subprocess; `torch.cuda.Event` on MACA; one common
  inner-iteration count for both sides (until ≥1 ms); alternate A/B order per
  trial; medians + mean/std/min/p10/p90; raw per-row event and wall samples.
  Record JIT compile, autotune and warmup time separately from steady state.
- **Two latency families, never merged** (rules §8): **wall latency judges the
  standalone operator call cost**; event latency explains the kernel change.
- Workloads: the `headline: true` rows (tail 131K at the 512 MiB tile;
  late/first-eligible causal ramp; 8,368-chunk aggregate) plus the fallback
  controls, the 2 GiB-budget tile only if the live trace shows that budget, and
  the edge rows. `rows` and `lc_min..lc_max` are frozen.
- Baseline and candidate both follow the same output-allocation policy; no
  Python/JIT overhead in the timed region; same current stream; symmetric
  build flags (record in `docs/benchmark_method.md`).
- Report per shape: baseline/candidate event and wall µs, speedup
  `S_operator`, effective TFLOPS, and a **measured roofline** for the K
  traffic (a measured copy bandwidth + `torch.profiler` per-kernel time;
  `external/metax-profile-skill`). MACA has **no hardware counters** — do not
  claim per-kernel HBM bytes; record unavailable metrics as "not measured".
  The roofline explanation is mandatory for a win **and** for a no-go.

### 1.6 Gate 1 acceptance

- **Promote to Gate 2** iff:
  - correctness passes (1.4), and
  - `S_operator >= 2.0` at `lc=131,072` with production blocks (headline tail
    rows), and the aggregate 8,368-chunk consume pass (which includes the three
    ineligible early chunks) is ≥ 1.5× the deployed full-width pass, and
  - the fallback rows are bit-identical and not dispatched, and
  - the measured K traffic/L2 behavior explains the number (no unexplained
    win), and
  - the rules' standalone promotion floor is met: 1.2× optimization target,
    parity/regression is NO-GO (rules §10). This task's `S_operator >= 2`
    target is above that floor.
- **Target** `S_operator >= 3` (the e2e model needs it to clear ~5 % at 128K).
- **No-go** if `S_operator < 1.5` on the tail rows, or no legal candidate route
  exists (MCTlassEx/Base cannot express the fused reduction and the operator
  is not classified as a Reduction), or the K gather cannot be made
  L2-friendly. Record with baseline/candidate numbers and the named active
  bound; label proposed causes as hypotheses until measured.

### 1.7 Gate 1 deliverables

```
baseline/   deployed call-site source (index_logits.py) + binary/API adapter for
            deep_gemm.int8_mqa_logits; recorded package/version/symbol/loaded .so
solution/   candidate kernel in the confirmed legal route (MCTlassEx/Base or
            mcTriton) + adapter with the matching output-allocation policy
bench/      workloads.json (from docs/gap0.md §7), benchmark.py (MetaX template,
            reused unchanged), adapter.py, correctness.py, results.jsonl
docs/       baseline_source.md (platform probe + provenance), benchmark_method.md
            (flags, wall/event policy, no-hardware-counter statement), results.md,
            run_log.md (physical GPU id/PCI/UUID), dispatch.md (if specialized)
```

`config.toml`'s `[benchmark]` block is descriptive metadata, not a control
surface (rules §8); the authoritative policy is `bench/benchmark.py` plus the
task gates. Change code first, then update the config to match.

---

## 2. Gate 2 — integration in a workspace copy (no service)

### 2.1 Entry criteria

- Gate 1 promoted.
- The 128K trace/counter confirms the addressable share and the single-request
  batch assumption.
- P1 has a candidate-ordered selection entry (or agrees to accept
  `candidate_only=True`); the interface is `topk_transform_v1` with
  `page_size=8`, `page_table=blocks`, flat width 16,384 (their AOT guard).
- `indexer_score_stream` has added the `_SCORE_TILE_STATS` counter or agreed
  to the equivalent (`docs/gap0.md` §5.2).

### 2.2 Change surface (workspace copy only, env-gated default OFF)

- `scoring.py`: add `score_candidates(data, kv, blocks, ...)`, a
  candidate-only generator that yields `[rows, 16,384]` fp32 block-ordered
  scores, using the Gate 1 kernel. Keep `score_tiles` untouched for fallback.
- `dense_blocks.py` (`_deep_gemm_consume_prefill`): if the guard passes, call
  `score_candidates` and the P1 candidate-ordered selection; else the deployed
  `_consume_prefill_blocks` path unchanged.
- Guard (all must hold):
  - `dsv4_index_cache_kind().is_int8` and `is_maca()`;
  - `block_size == 8`, `blocks.shape[1] > 0`;
  - `len(data.lens_per_request) == 1` (single request) **and**
    `2 * blocks.shape[1] * block_size <= lc`;
  - `blocks.shape[1] * block_size <= 16,384` (P1 AOT branch A limit);
  - candidate op present; output buffer shape/dtype as contracted;
  - env `SGLANG_OPT_DSV41_CONSUME_CAND_SCORE=1` (default OFF).
- Fallback: any guard miss → the deployed path, **bit-identical** (no buffer
  or counter side effects that change behavior).
- Do not change publish, full-top-k, `topk_among_blocks`, the score budget, or
  any selection code. The score kernel is score-only.
- Counters (activation proof): `_CAND_SCORE_STATS {candidate, fallback,
  guard_fail}` + per-call `(layer_id, rows, lc, blocks_width, us)` under an
  env-gated atexit log. The trace must show `candidate > 0` at 128K and
  `candidate == 0` at 8K/15,360.

### 2.3 Correctness / integration tests (workspace copy)

- Report `E_baseline_oracle` and `E_candidate_baseline` separately and freeze
  the contract before tuning (rules §9); the candidate must verify outputs and
  every mutated buffer with the captured dtype/stride/alias.
- Shape sweep: 128K single request (eligible) → candidate path; 8K and 15,360
  (ineligible) → fallback, bit-identical; boundary 32,768; mixed batch →
  fallback; `block_size != 8`, empty blocks → fallback.
- End-to-end indexer selections on synthetic logits: candidate path vs the
  deployed full-width path at the same positions; selected-score multiset
  equality; if the score is not bitwise, run the model QA gate (≥100 prompts,
  GSM8K within the noise band, logprob drift) before Gate 3.
- Memory: measure peak workspace at 128K with the 512 MiB budget; the
  candidate path must not increase peak or change the budget.
- Graph/stream: prefill is not graph-captured today; keep the path free of
  host syncs and allocations so it remains capture-safe if prefill graphs are
  later enabled (`docs/gap0.md` §9 open question).
- Provenance: hashes of the patched files; the patch applies to the
  a5817cbe + staged-patch tree; re-base on the live 0.5.22 tree before Gate 3.

### 2.4 Gate 2 exit

- `docs/results.md` with the integration A/B on synthetic/production-derived
  logits; activation counters; fallback proof; QA status.
- Promotion and integration are recorded separately (rules §10):
  `promotion.standalone_status` from Gate 1, and `integration.status` stays
  `not_started` until a separate Integration PR in an isolated checkout. Gate 3
  is an e2e measurement under the coordinator, not a hot injection into a
  running service (no `LD_PRELOAD`, no monkey-patching).
- Coordinator sign-off to request a Gate 3 window. No service action by this
  task.

---

## 3. Gate 3 — coordinator single-instance e2e (128K long1)

### 3.1 Arms

- **Baseline**: deployed 0.5.22 launch env, candidate env OFF; same host,
  same TP8, same instance.
- **Candidate**: one switch `SGLANG_OPT_DSV41_CONSUME_CAND_SCORE=1`; all other
  envs identical; one candidate at a time.
- **A/A**: baseline vs baseline first; the gate uses the project's noise band
  (prior tasks: A/A ≤ 0.13–0.47 %; use the stricter task-local band).
- **Workloads**:
  - headline: **one request**, prompt ≈ 131,072 server tokens (`long1`);
    never 8×128K. Record the exact `#new-token` and the chunk sequence.
  - regression: the 8K-c15 (m=8,368) and 15,360-token production shapes,
    candidate OFF vs ON, to prove no regression and `candidate_calls == 0`.
  - optional (only if the coordinator includes it): the 95 %-prefix 128K warm
    wave, single request, to measure the tail-chunk case — still never
    8×128K.
- Repeat each arm enough to report TTFT p50/p99, prefill kernel time, score
  pass time, and the counter aggregates; keep all attempts (no cherry-pick).

### 3.2 Activation proof (policy-12 lesson)

- `candidate_calls > 0` at 128K, `fallback = guard_fail = 0` expected; at
  8K/15,360 `candidate_calls == 0`.
- The trace/counter shows the four consume calls with
  `blocks_width == 2048`, `lc_max == 131,072` (record the exact lc), and the
  candidate kernel symbol; the deployed `int8_mqa_logits` consume calls must
  be absent at 128K (the publish/full-topk ones remain).
- Read `/proc/<service-child-pid>/environ` for the env proof; the pidfile
  supervisor PID is not sufficient. Record the live-tree hashes and the
  `#new-token` histogram.
- If activation fails, stop the arm, fix the guard, and re-run; the arm's
  metrics are void.

### 3.3 Metrics and acceptance

- `Δ_128K` = (baseline − candidate) / baseline for TTFT p50 and the prefill
  kernel time; report the score-pass share and the operator speedup measured
  in-situ.
- Acceptance: `Δ_128K >= 0.5 %` e2e (project floor) with the activation proof
  and no regression beyond the A/A band at 8K/15,360. A model-QA gate is
  required if the logits are not bitwise.
- Record the 128K memory peak (the candidate should be lower) and the
  fallback bit-identity at 8K/15,360.
- Rollback: unset the env / `git apply -R` the patch; verify the deployed
  behavior and the fallback counters.

### 3.4 Gate 3 deliverables

`docs/results.md` (per-arm tables, activation, QA, conclusion),
`docs/gate3_request.md` (the exact protocol handed to the coordinator),
`docs/run_log.md`, and the staged patch + provenance. No raw profiler traces,
`mcTracer` dumps or build outputs committed (MACA has no NCU).

---

## 4. Risks and stop conditions

| risk | mitigation / stop |
|---|---|
| no legal candidate route (rules §3) | Step 0: MCTlassEx exact-match, then MCTlass Base; mcTriton only if the operator is classified as Reduction; otherwise record "no candidate" |
| int8 dot / transpose on xcore1004 | probe int8 `tl.dot` and confirm no LDS_TRANS requirement; load K as `[K,BN]`; use SDK MACA swizzle layouts |
| K-gather/L2 bound makes `S_operator < 1.5` | measured roofline (copy bandwidth + `torch.profiler`; no hardware counters); try BM grouping/locality; no-go if still < 1.5 |
| column-convention bug on multi-request batches | single-request guard; fallback for mixed batches; do not fix in this task |
| P1 selection interface not available | coordinate; do not modify selection; Gate 2 blocked until the interface exists |
| score budget / live tree drift (512 MiB vs 2 GiB, remote `candidate_blocks.py` larger) | re-hash the live tree at the window; do not change the budget; re-base the patch |
| 128K request is prefix-hit tail only (different share) | trace records chunk shapes/rows; report both geometries; Gate 3 states which one |
| unmeasured e2e claim | no claim before the trace and Gate 3; label every number `[M]/[E]` |

---

## 5. Schedule sketch

Actions 1–2 are **queued by the coordinator after the current qk Gate 3 arm
sequence**; no GPU is used by this task now.

1. Read-only DeepGEMM header check on container 49477 (MACA 3.10.0.10,
   mcoplib 0.4.15): epilogue/reduction tree, scale order, live budget,
   `int8_mqa_logits` contract (owner: `indexer_score_stream`).
2. GPU service window: single `long1` 128K counter/trace (§ gap0 §5). Stop
   here if the share < 0.5 %.
3. One idle C550 GPU: Gate 1 legal-route probe → kernel → correctness →
   benchmark (timeboxed; a negative is recorded promptly).
4. Workspace integration + QA (Gate 2), no service.
5. Coordinator e2e window (Gate 3): 128K long1 + 8K/15,360 regression arms.
