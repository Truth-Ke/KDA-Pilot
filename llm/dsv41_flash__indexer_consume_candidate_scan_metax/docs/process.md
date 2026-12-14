# Process log — dsv41_flash__indexer_consume_candidate_scan_metax

Append-only log of commands, outputs, and decisions. Started 2026-12-14
15:49 CST on resume from the KDA operator handover.

**Mode: CPU-only.** No GPU work, no service start/stop/signal, no SSH/remote
write, no shared-tree change. GPU gates stay BLOCKED until the coordinator
confirms recovery from the container GPU queue-subsystem incident and assigns
a physical single-GPU operator slot.

## 1. Read order (as instructed)

1. `prompt.md` — GAP-IDX-01 candidate-only prefill consume scoring; CPU-only
   Gate 0 first; no GPU/service until coordinator; do not modify
   `topk_among_blocks`/selection (P1); coordinate with `indexer_score_stream`.
2. `docs/handover.md` — **does not exist**. The task's handover artifact is
   `docs/handoff.md` (Gate 0 complete; resume checklist; coordinator actions).
   Noted; used `docs/handoff.md` instead.
3. `docs/process.md` — did not exist; created by this session (this file).
4. `task.yaml` — `mode: cpu_only_gate0_first`; GPU only after coordinator slot;
   service forbidden; deliverables `docs/gap0.md`, `docs/plan_gate1_gate3.md`,
   `docs/handoff.md`; no hand-written CUDA candidate.
5. Dossier/gap materials named by `prompt.md`:
   - `.../dsv41_flash__nv_metax_gap_audit_metax/docs/dossier_prefill_consume_candidate_scan.md`
   - same task's `docs/gap_matrix.md` (row GAP-IDX-01) and `docs/handoff.md`,
     `docs/process.md`.
6. Task artifacts: `docs/gap0.md` (898 lines), `docs/plan_gate1_gate3.md`
   (468 lines), `docs/run_log.md`, `docs/baseline_source.md`,
   `bench/workloads.json`, `solution/candidate_scores.py`,
   `scripts/gate1_step0_probe.py`, `scripts/run_gpu7.sh`,
   `scripts/resync_after_container.sh`, `runs/gate1_step0/probe.json`.
7. `llm/docs/metax_kernel_optimization_rules.md`,
   `llm/docs/standalone_llm_benchmark.md`,
   `llm/docs/llm_correctness_contract.md`, `config.toml`.

## 2. State found on resume

- Gate 0 complete: deployed consume path is a second full-width int8 score
  pass on ratio-1 consumer layers 24/28/32/36; candidate-only formula and
  gate `lc >= 32,768` derived; 128K trace/counter still missing; conditional
  GO.
- Gate 1 Step 0 partial PASS (earlier window, GPU7): mcTriton int8 `tl.dot` is
  bit-exact on xcore1004 for B `[K,N]` and `tl.trans(B [N,K])`; LLIR has the
  integer MMA and no `lds_trans` (`runs/gate1_step0/probe.json`).
- Container incident: service stopped; all 8 cards reported
  `Not Available(Metaxlink AER UE...)`; MACA queue subsystem stuck
  (`mxc_queue_acquire failed`). No service start attempted by this task.
- `.humanize/kernel-agent/refined-plan.md` existed but was unfilled template +
  raw draft from an interrupted run (placeholder scan found `<Plan Title>`,
  `<First criterion>`, etc.). Archived to
  `.humanize/kernel-agent/refined-plan.interrupted-template-residue.md`
  (sha256 `7613b15abfe0d2476bf1a2b2bb8d59c9a4f444bc0724882135d68bf21685880b`)
  before regeneration.

## 3. Gen-plan execution (2026-12-14 15:31–15:49)

1. `validate-gen-plan-io.sh --input .humanize/kernel-agent/draft.md --output
   .humanize/kernel-agent/refined-plan.md --direct` → `VALIDATION_SUCCESS`
   (exit 0).
2. Relevance check via the `humanize:draft-relevance-checker` agent →
   `RELEVANT` (draft matches this exact task/worktree; only minor note that
   `llm/docs/metax_bench_common/` is absent).
3. Codex first-pass analysis via `ask-codex.sh --codex-model
   deepseek-v41-flash-1017:max --codex-timeout 2400` → exit 0, 552 s,
   153-line structured analysis (CORE_RISKS / MISSING_REQUIREMENTS /
   TECHNICAL_GAPS / ALTERNATIVE_DIRECTIONS / QUESTIONS_FOR_USER /
   CANDIDATE_CRITERIA), saved at
   `.humanize/skill/2026-12-14_15-36-44-277787-68915faa/output.md`
   (sha256 `38fda7bc56b7f570702855d021f02c6aae5a2eb94765ea879581f6a61493bc27`).
   - The script warned that merged config `codex_model=deepseek-v41-flash-1017`
     lacks a `gpt-`/`o[0-9]` prefix and `effort=max` is outside its validation
     list, but the explicit caller preset was used
     (`model=deepseek-v41-flash-1017 effort=max`) and the call succeeded.
     **No HTTP 400 / endpoint rejection occurred; no plain-text fallback was
     needed.**
   - The first attempt failed at shell level (background eval quoting,
     `unexpected EOF`), not at the endpoint; retried with a scratch prompt
     file `/tmp/codex_prompt_idx01.txt` (22,516 B) and it succeeded.
4. Direct mode: no convergence rounds (per skill rules), status
   `partially_converged`.
5. Regenerated `.humanize/kernel-agent/refined-plan.md`: real Goal, AC-1..AC-10
   with positive/negative tests, Path Boundaries, Milestones, Task Breakdown,
   Claude-Codex Deliberation, Pending User Decisions, Implementation Notes.
   Verified no template placeholders remain; the original draft is preserved
   verbatim at the bottom (`--- Original Design Draft Start/End ---`).
   Plan sha256 `c79434dd341b934b308e760162326ee265a7690b4d82eb280e36d686ec454539`;
   draft sha256 `266c73467d0ab3707f7c32f879d8ce1b13cfc37ca63e146e77075b175520dc89`.

## 4. Decisions taken (this session)

- The draft's generic default policy ("proceed autonomously to an idle GPU,
  pin GPU 0, keep polling") is overridden by the task prompt, `task.yaml`,
  and `docs/handoff.md`: **no GPU work until the coordinator confirms recovery
  and assigns a physical `KDA_GPU_ID`**. GPU 0/GPU 7 are not hardcoded.
- The 128K `long1` trace/counter and Gate 3 stay separate coordinator-owned
  gates; no e2e share is claimed before them.
- The CPU lane proceeds now: oracle, kernel contract/legality/guard,
  gather/mask semantics, frozen workloads, harness scaffold with
  `measurement_status`, evidence log. GPU ACs are recorded BLOCKED with named
  missing items (they are not failures).
- No user question was raised for coordinator-dependent items; they are
  recorded as PENDING decisions DEC-1..DEC-4 in the plan, per the task rule
  "write BLOCKED and stop" for resources.
- Selection (`topk_among_blocks`/`candidate_topk`), `scoring.py`, and the
  score stream are untouched (P1 / `indexer_score_stream` ownership).

## 5. Evidence hashes

| artifact | sha256 |
|---|---|
| `.humanize/kernel-agent/draft.md` | `266c73467d0ab3707f7c32f879d8ce1b13cfc37ca63e146e77075b175520dc89` |
| `.humanize/kernel-agent/refined-plan.md` | `c79434dd341b934b308e760162326ee265a7690b4d82eb280e36d686ec454539` |
| `.humanize/kernel-agent/refined-plan.interrupted-template-residue.md` | `7613b15abfe0d2476bf1a2b2bb8d59c9a4f444bc0724882135d68bf21685880b` |
| `.humanize/skill/2026-12-14_15-36-44-277787-68915faa/output.md` | `38fda7bc56b7f570702855d021f02c6aae5a2eb94765ea879581f6a61493bc27` |
| `runs/gate1_step0/probe.json` | `5e08bf60bed69fd9d3ffa561431e327cce9bd13e9d47841f9252ca755b12b00f` |
| `bench/workloads.json` | `9bef79663025e849ee04f85650ce252ee3211f1a1729c46dce2a5807c952d471` |
| `solution/candidate_scores.py` | `ce42f076b221c42fac0802b49ef925ab3e0696c534c2e9f6e3a1ca5b34803952` |
| `docs/gap0.md` | `453ab58f7aa997be95acc62a51b0793e4e2c573b7a9b55cc1f9c097e9f0322bc` |
| `docs/plan_gate1_gate3.md` | `02e34cf9f86b5e0a371cb73dad8643262660df6db49f3755a1e8ca27daca3c96` |
| `docs/handoff.md` | `54eb20e486ecd4ce1071b5c0cfc9b8ff75e57434e25382ab512ed0a1b9f16840` |

## 6. Next action

Start the RLCR loop from the regenerated plan with the coordinator-specified
command (max 12 rounds, Codex `deepseek-v41-flash-1017:max`, timeout 5400 s,
review base `kda-base/dsv41_flash__indexer_consume_candidate_scan_metax-20261213-234840-3116001`,
`--yolo`), read its round-0 prompt, and execute CPU-only rounds. GPU work
remains BLOCKED.

## 7. RLCR Round 0 (2026-12-14 15:50+)

Setup:

- First `setup-rlcr-loop.sh` attempt failed with `Git working tree is not
  clean` (all Gate 0/Step-0 artifacts were untracked). Committed them as
  `7fc2996` after a secret scan; `.humanize/` is gitignored and stays
  untracked. Second attempt succeeded (loop dir
  `.humanize/rlcr/2026-12-14_15-50-07`, max 12, Codex
  `deepseek-v41-flash-1017:max`, timeout 5400 s, `--yolo`).
- Goal Tracker initialized (6 condensed criteria G-AC-1..G-AC-6, active
  tasks, queued issues, deferred GPU tasks); round-0 contract written with
  AC-1 and AC-3 as the only targets.
- BitLesson selector run for both round tasks: `NONE` (knowledge base empty).

Work (CPU-only):

- `bench/correctness.py`: stdlib-only model of the installed-wheel int8
  epilogue (int32 dot K=128; integer ReLU; fp32 weighted sum in four
  contiguous quads; TF32-rounded cross-quad reduction; K scale after the head
  sum; `-inf` masking), a second loop-first reference, and four deliberately
  wrong variants (pre-ReLU K scale, mask-only-block, interleaved quads, plain
  fp32 sum). Command: `python3 -I bench/correctness.py` → **13/13 PASS**
  (0.52 s), including bitwise model/reference agreement, mask/edge rows
  (`lens=0`, `lens<8`, `lc%8!=0`, duplicates, all-zero q, negative weights),
  and rejection of every wrong variant.
- `bench/validate_workloads.py`: schema/gate/hash validator for the frozen 13
  rows, with 10 mutation self-tests plus a hash-mismatch test. Command:
  `python3 -I bench/validate_workloads.py --self-test` → **13 rows, sha256
  `9bef7966…d471` matches, 11/11 rejections**.
- `docs/benchmark_method.md`: frozen workload hash, binary/API baseline
  provenance, wall-vs-event timing policy (MACA, no hardware counters),
  provisional tolerances (frozen only after `E_baseline_oracle`), and the
  named bench-assets BLOCKED item.

Gate ledger after round 0: Gate 0 PASS; Gate 1 Step 0 PARTIAL; Gate 1
correctness/bench BLOCKED (no coordinator GPU slot / bench assets); Gate 0.5
trace BLOCKED; Gate 2/3 BLOCKED. No GPU, service, SSH, or remote action was
taken.

## 8. RLCR Round 1 (2026-12-14, CPU-only)

Round-0 Codex review verdict: ADVANCED with required remediation. Round 1
targets AC-1 remediation and the AC-2/AC-4 CPU contract (round-1 contract in
the loop directory). BitLesson selector returned
`BL-20261214-stdlib-fp32-oracle` for the correctness and contract work and
`NONE` for the index/L2 work.

### Correctness remediation (`bench/correctness.py`)

- Added `fma32` with a platform `libm fmaf` path and an exact
  `fractions.Fraction` correctly-rounded fallback; the two backends agree on
  the tested triples.
- Replaced separate mul/add rounding with the modeled deployed pair-FMA order
  inside each contiguous eight-head quad; the cross-quad reduction rounds each
  partial to TF32 and sums sequentially. The module docstring now records the
  order, the assumption status, and the wheel header hashes.
- Test weights are fp32-rounded (`toy_inputs`).
- New deterministic checks: `tf32_round` known bit patterns (RNE ties,
  negative, largest-finite-to-inf), FMA-backend agreement, FMA-vs-separate
  divergence, a quad-reduce micro-test that pins the sequential order
  (`[2^24, 1, 1, -2^24]` → sequential 0.0 vs pairwise 1.0), `-1` padding at
  first/middle/last block positions, masked-row model/reference agreement with
  `lens < lc`, and the fp32-weight invariant.
- Command: `python3 -I bench/correctness.py` → **20/20 checks pass**.

### Candidate contract (`solution/contract.py`, `bench/test_contract.py`)

- Guard: `candidate_eligible` / `candidate_fallback_reason` for single
  request, `block_size == 8`, non-empty blocks, width ≤ 16,384, and
  `2 * width <= lc`.
- `validate_inputs` rejects wrong dtypes/shapes/contiguity, row mismatches,
  non-1-D `k_scale`, wrong `out`, and multi-request batches with explicit
  `ValueError`s.
- `epilogue_cpu` mirrors the modeled epilogue and is bitwise-checked against
  the oracle epilogue; pre-ReLU and pre-quad scale variants are distinguishable.
- Command: `python3 -I bench/test_contract.py` → **7/7 checks pass**.

### Route audit and wrapper

- `scripts/candidate_route_audit.py` flags TileLang-MACA, TileOps-Metax,
  CuTe-DSL, `torch.compile`, and `.cu`/`.cuh` sources; self-test **7/7**, and
  the current `solution/` tree audits clean.
- `solution/candidate_scores.py` now calls `validate_inputs` and the
  eligibility guard instead of bare asserts; it compiles
  (`py_compile`) and remains the mcTriton kernel.

### Candidate index / K layout (`bench/candidate_index.py`)

- `slot_position`, `flat_column` (rejects `start > 0`), `valid_slot`,
  `candidate_slots`, and a sorted-slot order for locality experiments.
- Command: `python3 -I bench/test_candidate_index.py` → **10/10 checks pass**.
- K layout resolved from the deployed MX source:
  `gather_int8_index_k` materializes contiguous `payload int8 [n,128]` +
  `scales float32 [n]` from the per-page 132-byte slot layout; the 132-byte
  record is the cache layout, not the gathered operand. Source hashes and
  citations are in `docs/baseline_source.md`.

### Synthetic L2 working-set model (`bench/l2_working_set.py`, task13)

- Models 132 B/position, 1,056 B/block, 2,048 blocks/row, 8 MiB L2, and the
  BM-row union under full/partial/independent overlap.
- Command: `python3 -I bench/l2_working_set.py --self-test` → **15/15 checks**;
  `--output docs/l2_working_set.md` writes the modeled table. No speedup is
  claimed; full-overlap BM=1024, partial-0.5 BM=4, partial-0.75 BM=8,
  independent-128K BM=4 fit the 8 MiB L2.

Gate ledger unchanged: Gate 0 PASS; Gate 1 Step 0 PARTIAL; Gate 1
correctness/bench BLOCKED (coordinator GPU slot and 128K trace); Gate 0.5
BLOCKED; Gate 2/3 BLOCKED. No GPU, service, SSH, or remote action was taken.

### MetaX-KernelWiki / measurement rationale (rounds 0-1, recorded after review)

Rounds 0-1 were CPU-only contract work on top of the unchanged Gate 0 and
Gate 1 Step-0 evidence. No new MetaX-KernelWiki query was needed: the Gate 0
KB facts (MCTlass routing, xcore1004 no-`LDS_TRANS`, the 8 MiB L2 note) were
already recorded in `docs/gap0.md`/`docs/plan_gate1_gate3.md`, and the next
route-specific query (MCTlassEx/Base inventory) belongs to the Gate 1 route
confirmation now specified in `docs/gate1_route_inventory.md`. No per-row
event/wall numbers exist because GPU timing is blocked; the standalone numbers
cannot be refreshed until the coordinator slot exists. This satisfies the
per-iteration rule by explicit no-new-query/no-measurement rationale.

## 9. RLCR Round 2 (2026-12-14, CPU-only)

Round-1 Codex review verdict: ADVANCED with required remediation; the review
required the remaining CPU lane to be completed in this round. Round-2
contract in the loop directory; BitLesson selector returned
`BL-20261214-stdlib-fp32-oracle` for the fix, harness, and protocol workstreams.

### A. Reviewed defects fixed

- **L2 formula** (`bench/l2_working_set.py`): independent union is now
  `pool * (1 - (1 - row_blocks/pool) ** bm)` (rows draw distinct blocks).
  New checks: BM=1 == `ROW_BYTES` (2,162,688 B), BM=2 = 4,055,040 B, BM=4 =
  7,159,680 B, BM=8 > 8 MiB. `python3 -I bench/l2_working_set.py --self-test`
  → **19/19**; `docs/l2_working_set.md` regenerated (independent BM=1 row
  2,162,688 B).
- **Safe K ABI**: `solution/contract.py` adds `validate_request_length`
  (`lc` int, positive, `lc <= k_columns`) and `validate_devices`;
  `solution/candidate_scores.py` passes `KCOLS` and masks `pos < kcols`, and
  checks operand/out devices. `bench/test_contract.py` adds
  `lc > k_columns`, `lc=0`, `lc=True`, and cross-device rejection tests →
  **9/9**.
- **K-layout provenance**: `docs/baseline_source.md` now cites
  `/home/tk/work_new/metax_sglang` at HEAD
  `15ec9fce0b85d212032e3f543e00a51efec835c7` (clean), with the gather
  implementation `dsv4_fp4_index_k_cache.py:168-199` and the callers
  `deepseek_v4_memory_pool.py:954-984`, `fp4_indexer.py:29`. Recorded
  `sha256sum` output:
  ```
  2681a1f806c2f9e6dd28d02e5414c0b6d489357830c43ab504998a229c63f4a7  python/sglang/kernels/ops/kvcache/dsv4_fp4_index_k_cache.py
  dc0afced38f980ab8816a6cc75f3739e7a34a5add2cf5556ab0fd05b6be96d04  python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
  1e48b6df41b3721ad95ac95900ca6567f440b1cb223bbce87f9bdbeb946fb8e6  python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py
  ```
- **Route audit**: self-test now covers every forbidden import root
  (`tilelang`, `tileops`, `tileops_metax`, `cutlass`, `cute`, `cuda`, `cupy`),
  every CUDA name token, `.cu`/`.cuh`, a comment-only case, a string-literal-
  only case, and a clean case → **18/18**; `solution/` clean.
- **Correctness cleanup**: `max_abs_error` now raises on NaN; the model and
  reference validate `len(k_scale) >= columns`. New tests →
  `bench/correctness.py` **22/22**.

### B. Harness and evidence chain

- **Official assets** copied from main-repo commit `9d37021`:
  `bench/benchmark.py` (`887c31e6…`), `bench/metax_gate.py`
  (`26528ee4…`), `bench/metax_bench_common/{README.md,metax_gate.py,
  summarize_results.py}`. `platforms/metax.py` remains a main-worktree
  untracked file (`293c71a6…`) used only for environment setup.
- **`bench/adapter.py`**: `make_case`, `call_baseline`, `call_candidate`,
  `compare_outputs`, `dispatch_table`; the deployed API's allocation+copy is
  documented; the candidate timed path is allocation-free; the fallback arm
  gathers the baseline columns.
- **`bench/compare_selected.py`**: stdlib mask/ULP/selected-score-multiset
  comparator → **7/7** self-test.
- **CPU dry-run**: `python3 -I bench/benchmark.py --dry-run --out
  bench/results.jsonl` runs in a stdlib preflight before any torch import →
  exit 0, one `cpu_only`/`BLOCKED` record, 13 workloads, no timing keys.
- **Non-dry blocked path**: `python3 -I bench/benchmark.py --out
  /tmp/blocked_idx01.jsonl` → exit 2 and a `blocked` record (`torch
  unavailable` on this host); the linter accepts it.
- **`scripts/check_results.py`**: **14/14** self-test; accepts the dry-run and
  blocked records.
- **Workload contract**: added `blocks`/`lens` dtypes and
  `weights`/`k_scale`/`lens` strides; fixed the `edge_padded_blocks` note to
  the request-level gate; added the per-id `EXPECTED_ROWS` table and four
  mutation tests → **15/15**. Controlled re-freeze:
  `python3 -I bench/validate_workloads.py --refreeze` →
  old `9bef7966…d471` → new
  `38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31`.
- **Evidence**: `docs/results.md` (gate ledger, dry-run, dispatch table,
  hashes, no timing claim); `docs/benchmark_method.md` updated (asset
  provenance, dry-run, re-freeze protocol, non-bitwise comparator policy,
  aggregate-row limitation); `docs/baseline_source.md` completed with known
  container fields and explicit `BLOCKED: coordinator container window` /
  `BLOCKED: coordinator GPU slot` probes; `config.toml`
  `workloads_json = "bench/workloads.json"`.

### C. CPU analysis protocols

- `docs/codex_semantics_review.md` (task6): claim/evidence table with header
  locations, confidence, and proven-vs-assumption status; pair/quad orders
  marked as assumptions; required-change list with integration status.
- `docs/gate0p5_protocol.md` (task8): single `long1` 128K run, counter fields,
  `Σ rows×lc` vs `Σ rows×16,384`, 0.5 % stop, invalid 8×128K/mixed-batch
  cases; not executed.
- `docs/gate1_route_inventory.md` (task9): category decision table,
  MCTlassEx/Base inventory commands and five-point proof, mcTriton Step-0
  evidence, forbidden-route audit, NO-CANDIDATE outcomes; not executed.

### D. Verification (this round)

```
py_compile (all bench/solution/scripts modules) -> PY_COMPILE_OK
bench/correctness.py                            -> 22/22 checks passed
bench/test_contract.py                          ->  9/9 checks passed
bench/test_candidate_index.py                   -> 10/10 checks passed
bench/l2_working_set.py --self-test             -> 19/19 model checks passed
bench/validate_workloads.py --self-test         -> 15/15 rejection checks passed
bench/compare_selected.py --self-test           ->  7/7 comparator checks passed
scripts/candidate_route_audit.py --self-test    -> 18/18 audit checks passed
scripts/candidate_route_audit.py --path solution -> PASS no forbidden routes
bench/benchmark.py --dry-run                    -> exit 0; cpu_only/BLOCKED record
scripts/check_results.py --self-test            -> 14/14 lint checks passed
scripts/check_results.py bench/results.jsonl    -> PASS
bench/benchmark.py (non-dry, no slot)           -> exit 2; blocked record
```

No GPU, service, SSH, or remote action was taken. Gate ledger unchanged:
Gate 0 PASS; Gate 1 Step 0 PARTIAL; Gate 1 correctness/bench BLOCKED
(coordinator GPU slot + 128K trace); Gate 0.5 BLOCKED; Gate 2/3 BLOCKED.
MetaX-KernelWiki rationale for this round: the protocol documents record the
route-specific query plan (MCTlass inventory) but the actual inventory and any
new wiki query depend on the coordinator container window; the CPU work used
the already-captured Gate 0 KB facts, so no new query or per-row measurement
was available to refresh.

## 10. RLCR Round 3 (2026-12-14, CPU-only, Gate 1 harness readiness)

Round-2 Codex review verdict: ADVANCED with two blocking side issues for the
GPU arm (BS-1 adapter window/shape, BS-2 device-identity environment) and
queued QS-1..QS-4. Round-3 contract in the loop directory; BitLesson selector
returned `BL-20261214-stdlib-bench-preflight` for both workstreams.

### BS-1: deployed per-row window and width contract

- `bench/candidate_index.py` adds `align_up(value, 64)` and
  `window_vectors(lens)` (starts all zero, ends = lens). Tests cover rows=1,
  an 8,368-row ramp, `len(ends) == rows`, negative/float/bool rejection, and
  the width alignment → `bench/test_candidate_index.py` **14/14**.
- `bench/adapter.py` now builds int32 `starts = zeros(rows)` and
  `ends = lens`, uses `width = ceil_align(lc_max, 64)` for
  `k_payload`/`k_scale`/outputs, passes `max_seqlen_k=width` iff the installed
  wheel exposes it (mirrors `_max_seqlen_k_kwargs` in MX
  `index_logits.py:74-86`), asserts the returned shape is `(rows, width)`, and
  gathers with the same rule as `candidate_index.valid_slot`.
- The dry-run record adds `adapter_window_contract` for all 13 workloads
  (per-row vector lengths, starts-all-zero, ends min/max, aligned width); no
  timing fields.

### BS-2: device-identity environment contract

The stdlib preflight now enforces the full `metax_gate.assert_device_identity`
contract before importing torch: `KDA_GPU_SLOT_ASSIGNED=1`, `KDA_GPU_ID`,
`REMOTE_GPU_ID == KDA_GPU_ID`, a single `CUDA_VISIBLE_DEVICES` token equal to
the id, and `MACA_VISIBLE_DEVICES` equal when set; it then calls the gate in
`try/except SystemExit`. Two negative invocations were recorded:

```
KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=3 python3 -I bench/benchmark.py --out /tmp/neg1.jsonl
  -> exit 2; blocked; "REMOTE_GPU_ID must equal KDA_GPU_ID and the single visible device"
KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=3 REMOTE_GPU_ID=3 CUDA_VISIBLE_DEVICES=3 \
  python3 -I bench/benchmark.py --out /tmp/neg2.jsonl
  -> exit 2; blocked; "torch unavailable"
```

Both blocked records pass `scripts/check_results.py`.

### Queued harness items

- **QS-2**: `bench/adapter.py` counts eligible/fallback `call_candidate`
  dispatches per case; an eligible row with zero eligible calls or a fallback
  row with a candidate call fails `compare_outputs`. The fallback arm's
  bit-identity is stated as by-construction (fill/mask proof, not an
  independent execution).
- **QS-3**: `bench/aggregate_consume.py` splits the 131,072-row ramp into
  8,368-row chunks (16 chunks; 13 eligible; 105,968 eligible rows), applies
  the request-level gate per chunk, and reports full work
  `8,590,000,128`, candidate work `2,051,297,672`, aggregate reduction
  `4.1876`, aggregate speedup `1.9292` at `S=2`, and the required
  `S = 1.5291` for the 1.5x gate. Self-test **15/15**.
- **QS-1**: the asset table now separates source and local-copy hashes
  (template source `887c31e6…`, local `bench/benchmark.py` `dc885a77…`).
- **QS-4**: `docs/gate1_route_inventory.md` and `docs/benchmark_method.md`
  require production block tables for Gate 1 promotion; the synthetic tables
  are a scaffold-only deviation.

### Verification (this round)

```
py_compile (all bench/solution/scripts modules) -> PY_COMPILE_OK
bench/correctness.py                            -> 22/22 checks passed
bench/test_contract.py                          ->  9/9 checks passed
bench/test_candidate_index.py                   -> 14/14 checks passed
bench/l2_working_set.py --self-test             -> 19/19 model checks passed
bench/validate_workloads.py --self-test         -> 15/15 rejection checks passed
bench/compare_selected.py --self-test           ->  7/7 comparator checks passed
bench/aggregate_consume.py --self-test          -> 15/15 aggregate checks passed
scripts/candidate_route_audit.py --self-test    -> 18/18 audit checks passed
scripts/candidate_route_audit.py --path solution -> PASS no forbidden routes
bench/benchmark.py --dry-run                    -> exit 0; 13 window rows; no timing
scripts/check_results.py --self-test            -> 14/14 lint checks passed
scripts/check_results.py bench/results.jsonl    -> PASS
preflight negatives                             -> exit 2 both; blocked; lint PASS
```

Gate ledger unchanged: Gate 0 PASS; Gate 1 Step 0 PARTIAL; Gate 1
correctness/bench BLOCKED (coordinator GPU slot + 128K trace); Gate 0.5
BLOCKED; Gate 2/3 BLOCKED. No GPU, service, SSH, or remote action was taken.
MetaX-KernelWiki rationale: the round used the already-captured Gate 0 KB facts
and the deployed `index_logits.py` source for the window/width contract; no new
wiki query was needed because the remaining route-specific inventory (MCTlass
on MACA 3.10.0.10) still requires the coordinator container window, and no
per-row event/wall measurement exists while the GPU is blocked.

---

# Round 4 (2026-12-14 17:50–18:10) — Gate 1 harness executable on C500 (NON-DEPLOY)

Round contract: BS-3 (serialization/queue), BS-4 (measured record schema,
PCI/UUID, linter), BS-5 (pre-bound timed path), MG-1 (executable aggregate),
then a C500 NON-DEPLOY harness smoke on an idle GPU. Formal C550 Gate 1/2/3
remain blocked; the C500 test host is a separate, non-deploy environment.

## Implementation

- `bench/result_schema.py` (new, stdlib): `public_workload` sanitizer (drops
  every `_`-prefixed key, including `_generated_case`), block-wise `mx-smi -L`
  parser for PCI/UUID, `common_fields`, `provenance_record`, `result_record`,
  `summary_record`, `aggregate_record`. Gate PASS requires deployment-class
  evidence; C500/unknown stays PARTIAL.
- `bench/benchmark.py`: sanitizes every INCORRECT/PASSED/ERROR/TIMEOUT payload;
  reads the isolated queue before joining and terminates on timeout; probes
  `mx-smi -L` before timing (missing/ambiguous PCI or UUID writes a blocked
  record and exits 2); writes provenance/result/summary through
  `result_schema`; `versions` now carries python/torch/torch_cuda/triton/
  deep_gemm/MACA/driver/mx-smi/task_code_sha256; `_headline` prefers
  `headline:true` rows and excludes fallback; dry-run writes one line (mode
  `w`); window contract asserts vector lengths; `--correctness-rows N`
  (default 0 = all) bounds the CPU comparator sample while timing covers all
  rows.
- `solution/candidate_scores.py`: validation factored into
  `_prepare_candidate_call`; new `make_candidate_launcher` validates once and
  returns a zero-argument kernel closure.
- `bench/adapter.py`: `_bind_deployed` imports the wheel, inspects
  `max_seqlen_k` once, fixes kwargs, accepts `shape[1] >= width` and slices;
  `make_case` binds the baseline closure and the candidate launcher once;
  `call_baseline`/`call_candidate` are single closure calls. Dispatch counters
  now require eligible calls for eligible rows and fallback calls (and no
  eligible call) for fallback rows.
- `bench/aggregate_consume.py`: `chunk_workloads` (16 rows: 15×8,368 + 5,552;
  13 eligible; 105,968 eligible rows; `lc_min=start+1`, `lc_max=end`,
  `candidate_width=n_blocks*8`, `n_blocks<=2048`), `--plan PATH`, and `--run`
  which executes each chunk through `bench/benchmark.py --only ...` and writes
  one `event="aggregate"` record. Wall is the judging metric; event is
  explanatory. Self-test grew from 15 to 28 checks.
- `scripts/check_results.py`: event-specific schemas for provenance/result/
  summary/aggregate plus dry-run/blocked; measured identity requires run_id,
  task_code_sha256, physical id, PCI, UUID, arch, evidence class, and the
  version set; C500 must be `non_deploy`; non-deploy evidence cannot claim
  gate PASS; aggregate `meets_target` must match wall vs target. Self-test
  grew from 14 to 42 checks.
- `scripts/epilogue_probe.py` (new, GPU diagnostic, NON-DEPLOY): separates
  kernel-vs-plan agreement from wheel-vs-exact-math agreement.
- New tests: `bench/test_result_schema.py` (23 checks),
  `bench/test_timed_path.py` (20 static AST checks).

## Local CPU verification (WSL, Python 3.12.3)

```
bench/correctness.py 22/22; test_contract 9/9; test_candidate_index 14/14;
l2_working_set 19/19; validate_workloads 15/15; compare_selected 7/7;
aggregate_consume 28/28; route audit 18/18 + PASS; check_results 42/42;
test_result_schema 23/23; test_timed_path 20/20.
bench/benchmark.py --dry-run --out bench/results.jsonl -> exit 0, 1 line,
  lint PASS, sha256 3f8f14fa0324972d81a3fb1f28d8f58b2f7f7294a242b224abd5159999aa994f.
blocked preflight (no KDA slot) -> exit 2, event=blocked, lint PASS.
```

## C500 staging and CPU suite

Probed the host read-only first: `mx-smi -L` returned the per-line form
`GPU#0 MXC500 0000:08:00.0 Available (UUID: GPU-…)`; `mx-smi` reported MACA
3.10.1.11 / driver 2.15.9 / mx-smi 3.100.0; torch 2.10.0+metax3.10.1.3,
triton 3.6.0+metax3.10.1.3, deep_gemm 0.5.0+maca3.10.1.1; all 8 GPUs
Available, 0 %, 864/65536 MiB, no compute processes. The block parser was
checked against that exact line and a real-form test was added.

Staging used the documented tar pipe (excluding `.humanize/.git/runs/
__pycache__/*.pyc`); `md5sum` of `bench/result_schema.py`, `bench/benchmark.py`,
and `bench/aggregate_consume.py` matched on both sides. In the container
(`/opt/conda/bin/python -I`) the same suite passed: 22/22, 9/9, 14/14, 19/19,
15/15, 7/7, 28/28, 18/18, route PASS, 42/42, 23/23, 20/20; dry-run exit 0 and
lint PASS.

## GPU smoke (GPU 7, NON-DEPLOY)

Identity: `KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=7 REMOTE_GPU_ID=7
CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 KDA_EVIDENCE_CLASS=non_deploy`.
GPU 7 was idle before/after (0 %, 864 MiB, no foreign process); only this
task's own processes were started and stopped.

1. First eligible smoke (`edge_partial_newest_block`, 7 trials) returned
   INCORRECT: candidate `717.2775` vs reference `698.5613`; `max_abs` 911.1,
   179,326/1,048,360 valid cells outside `0.15 / 1e-3`; eligible dispatch
   counter 1, fallback 0; records serialized. This exposed a semantic
   question, so a diagnostic was run before recording any conclusion.

2. Diagnostic on 8 exact cells of row 0:

```
quad_tf32=True  max_abs=818.4 tol_fail=187881
quad_tf32=False max_abs=677.6 tol_fail=140906
m=0 exact=-7754.938 baseline=-7763.327 cand_tf32=-7757.923 cand_plain=-7754.937
m=7 exact=-4106.452 baseline=-4111.171 cand_tf32=-4081.630 cand_plain=-4106.446
```

   `cand_plain` matches exact fp32; the planned TF32 epilogue matches its
   emulation; the installed baseline differs from both. A reproducible probe
   (`scripts/epilogue_probe.py`) then measured: candidate TF32 vs its
   emulation 0.00357; candidate plain vs exact 0.00843; **installed baseline
   vs exact 76.07** (8 cells; full-row baseline vs plain 664.0). Decision: the
   C500 wheel's epilogue is a different low-precision reduction and cannot be
   the correctness oracle; the provisional tolerance is below that wheel's
   own spread on synthetic data. No candidate-kernel failure is claimed.

3. Fallback measured smoke (`fallback_8k_tail_lc8384`,
   `--correctness-rows 256 --num-trials 3`): **PASSED**, baseline median
   1,044.992 us, candidate median 6,191.616 us (fallback arm = deployed +
   gather; speedup 0.1688, excluded from headline, not a candidate claim).
   Records lint clean with real PCI/UUID/idle and `evidence_class=non_deploy`.

4. The eligible smoke was rerun after the record-schema patch so the
   INCORRECT evidence is lint clean (still INCORRECT, no timing written).
   `aggregate_consume.py --run` was **not** executed: every eligible chunk
   would fail the correctness gate, and the runner refuses failed chunks. The
   aggregate path stays implemented + CPU-tested, not measured.

Evidence fetched into `runs/c500_smoke/` and hashed:
`idx01_c500_epilogue.json` `2fb40067…`, `idx01_c500_smoke_fallback.jsonl`
`51eb2707…`, `idx01_c500_smoke1.jsonl` `cf837ed3…`,
`idx01_c500_smoke1.log` `c35f5a96…`.

## Decisions and negatives

- C500 evidence is NON-DEPLOY only; every record carries `evidence_class =
  non_deploy`, `gpu_arch = C500`, `gate_status` at most PARTIAL. The linter
  enforces this.
- The eligible-side A/B is INCORRECT on C500 because the wheel's epilogue is
  not the planned semantics; the tolerance must be re-derived from
  `E_baseline_oracle` on the deployment wheel. This is a new blocking item for
  formal Gate 1 correctness, not a reason to change the kernel blind.
- No C550 container/service action, no unassigned GPU, no fabricated
  benchmark/GPU-id/activation evidence.

---

# Round 5 (2026-12-14 18:20–19:05) — route pin, oracle correction, BS-7/BS-8

Round contract: pin the installed C500 deep_gemm route and correct the CPU
oracle contract before any wheel/candidate conclusion (coordinator's skeptical
review, `idxscan_cpu_oracle_skeptic_review.md`); fix the multi-chunk aggregate
runner (BS-7); harden the summary/aggregate PASS gate (BS-8); correct the docs
overclaims. Formal C550 Gate 1/2/3 remain blocked; no C550 claim.

## Route pin (DG_MQA_POLICY_DEBUG)

The probe sets `DG_MQA_POLICY_DEBUG=1` and captures C-level stderr around the
baseline call. Observed on the installed `deep_gemm
0.5.0+maca3.10.1.1torch2.10`:

```
131K case: mqa_policy: family=nonpaged_int8 route=resident_kv256 reduce=Tf32 store=Unguarded sync=CtaBarrier block_kv=256
SKV=4096: mqa_policy: family=nonpaged_int8 route=merged         reduce=Tf32 store=Unguarded sync=CtaBarrier block_kv=128
```

Header reading (`include/kernels/mqa/`): the C500 resident route is the shared
`xcore1600_mqa_logits_resident_kv384` K16 body with `BLOCK_KV=256`; its
epilogue is `mqa_quad_reduce_tf32_fold` over two packed FLOAT2 chains per lane
quad (head = fragment*16 + quad*4 + i; p0 = i in {0,2}, p1 = i in {1,3}),
with TF32 conversion by **truncation**. The merged route is dense KV128
Standard: one sequential 8-head FMA chain per lane quad, TF32 truncation, four
partials summed in fp32 (`mqa_reduce.hpp::mqa_quad_reduce_tf32(FLOAT2)`).

## Oracle correction and controlled experiment

Brute-force model search against the installed baseline (8 cells each):

```
resident 131K : p0p1 groups + truncation -> max abs 0.015625 (any fold order)
dense  4096  : seq8 groups + truncation -> max abs 0.000061
legacy contiguous/RNE (round-4 model)   -> max abs ~73–136
wrong-route dense model on resident cells -> ~28–75
```

`bench/epilogue_contracts.py` and `bench/correctness.py` now implement the
pinned resident-fold and dense-Standard contracts with `tf32_trunc`;
`bench/test_contract.py` mirrors the resident fold. The pre-pin model is kept
only as `legacy_contiguous_rne_total` to demonstrate the wrong contract.

`solution/candidate_scores.py` was corrected to the resident fold. Two
implementation attempts:

1. masked `tl.sum` per quad: 21–27 cells outside the frozen envelope (TF32
   truncation-boundary flips from tree-reduction vs FMA-chain rounding).
2. exact `tl.fma` chains per partial (static-range unrolled): the frozen
   `0.15/1e-3` envelope passes with zero tolerance and multiset failures.

The second attempt is slower (0.209/0.181 vs baseline) because each tile
performs 32 row-reduction scans; this is recorded as BS-9 (performance), not a
correctness issue.

## C500 evidence (NON-DEPLOY)

GPU 7 became busy mid-session with a foreign `sglang::schedul` process
(57,792 MiB); per the access rules no foreign process was touched. The runs
moved to idle GPU 5 (`0000:38:00.0`, UUID `GPU-70ba8e4c-…`), verified with
`mx-smi -i 5` (no compute process, 865 MiB, 0 %). Identity env: slot=1, id=5,
REMOTE=5, CUDA/MACA visible=5, `KDA_EVIDENCE_CLASS=non_deploy`.

```
probe v4: resident_131k max_abs 0.00390625; dense_control_4096 max_abs 6.1e-05;
          wrong-route 28.0; legacy 72.289; sanity all true
edge_partial_newest_block (64 rows, 7 trials): PASSED
  speedup 0.2091, max_abs 0.0625, tolerance_failures 0, multiset 0, cells 1,048,348
tail_lc131k_m1024_b512m (1,024 rows, 3 trials, 256 correctness rows): PASSED
  speedup 0.1814, max_abs 0.125, tolerance_failures 0, multiset 0, cells 4,194,304
both records lint clean; summary PARTIAL (non_deploy), eligible_passed=1
```

The round-4 C500 files remain in `runs/c500_smoke/` as historical pre-pin
evidence; the "wheel epilogue differs" interpretation is withdrawn.

## BS-7 and BS-8

- `_check_same_device` now compares `physical_gpu_id`, `pci_bus_id`,
  `gpu_uuid`, `task_code_sha256`, `host`, and `hostname`; each chunk records
  its own `run_id`. `bench/test_aggregate_run.py` drives a two-chunk plan with
  a fake benchmark that mints a fresh run id per process; the aggregate
  completes, carries both run ids, and lints clean. A second fake with a
  different PCI id is refused with `pci_bus_id differs`.
- `summary_record` carries `workload_count`, `workloads_sha256`,
  `eligible_passed`, and `skipped_composite`. PASS requires deploy evidence,
  `passed == total == workload_count`, a workload hash, at least one eligible
  passed row, and no skipped composite row. The linter rejects fallback-only,
  subset, skipped-composite, unknown-arch PASS, eligible PASSED without
  `correctness.ok`, aggregate plan-coverage mismatches, and gate/`meets_target`
  inconsistency. A non-production aggregate plan cannot claim PASS.
- Full-suite single-call runs skip the composite `chunk_aggregate_8k` row,
  record `skipped_composite`, and therefore cannot PASS; an explicit `--only`
  on the composite row exits before allocation. Eligible PASSED results carry
  the `correctness` verdict.
- Docs overclaims corrected: `docs/results.md` and `docs/benchmark_method.md`
  now state the same-device/code check, per-chunk run ids, summary coverage
  rules, and the route-pin result.

## Verification

Local WSL and the C500 container (`/opt/conda/bin/python -I`):

```
correctness 22/22; contract 9/9; index 14/14; L2 19/19; workloads 15/15;
comparator 7/7; aggregate 28/28; result_schema 31/31; timed_path 20/20;
epilogue_contracts 16/16; aggregate_run 11/11; route audit 18/18 + PASS;
linter 56/56; dry-run exit 0 + lint PASS.
```

## Decisions

- No wheel-low-precision or candidate-failure conclusion remains; the round-4
  gap is attributed to the wrong oracle contract and the wrong candidate
  epilogue for the pinned resident route.
- No C550 measurement or promotion claim; C500 records stay `non_deploy`.
- The aggregate `--run` was not executed this round: it would need the C550
  deployment wheel/tolerance and the BS-9 performance fix before its 1.5x
  wall gate is meaningful. The runner itself is fixed and CPU-tested.

## Composite-skip validation (C500 GPU 5)

A two-row file (`edge_partial_newest_block` + `chunk_aggregate_8k`) run through
the single-call harness printed
`skipping composite workload(s) ['chunk_aggregate_8k']; use
bench/aggregate_consume.py --run`, ran the edge row (PASSED), and wrote a
summary with `workload_count=1`, `skipped_composite=['chunk_aggregate_8k']`,
`eligible_passed=1`, `gate_status=PARTIAL`; records lint clean. An explicit
`--only chunk_aggregate_8k` exits before allocation with the same clear
message and writes no file. Evidence:
`runs/c500_smoke/idx01_c500_skip_test.jsonl` (`0ac2967e…`) and `.log`
(`21a5ee17…`).

---

# Round 6 (2026-12-14 19:05–20:05) — gate loopholes, fold exactness, performance

Round contract: close BS-10/11/12/13/14 and execute BS-9 performance. Formal
C550 gates remain blocked; no C550 claim.

## Summary gate (BS-10)

- `bench/benchmark.py` now records `workloads_total` (all rows in the
  `--workloads` file) and `selected_workload_ids` alongside the selected
  `workload_count`. `_provenance` receives the unfiltered rows.
- `summary_record` PASS now requires deploy evidence,
  `passed == total == workload_count == workloads_total`, the selected ids
  equal to the 12 frozen non-composite ids, `headline_workloads >= 1`, a
  positive finite geomean, no skipped composite, a 64-hex workload hash, and
  (in the linter) a readable `workloads_path` whose hash matches.
- `scripts/check_results.py` mirrors every condition; self-test 68/68 with
  mutations for an eligible-only subset, zero headline, missing
  `workloads_total`, wrong ids, hash mismatch, and missing path.
- `bench/test_result_schema.py` covers eligible subset, full 13-row with
  composite skipped, 12-row full selection -> PASS, fallback-only, and
  zero-headline (35/35).
- Consequence documented: a 13-row single-call suite is always PARTIAL because
  the composite is skipped; a deploy PASS requires a full 12-row non-composite
  file plus the separate aggregate record.

## Aggregate evidence class (BS-12)

- `aggregate_record` now emits PASS only for deploy+production+meets, NO-GO
  only for deploy+production+miss, and PARTIAL otherwise. The linter rejects
  non-deploy PASS/NO-GO and NO-GO on a non-production plan, and requires a
  deploy production gate to match `meets_target`.
- Self-test covers non-deploy miss -> PARTIAL (lint clean), deploy production
  miss -> NO-GO, non-production miss -> PARTIAL, non-deploy NO-GO -> reject.

## Chunk identity (BS-14)

- `hostname` is now in `CHUNK_IDENTITY_KEYS`; the conditional comparison is
  gone. The fake benchmark emits `hostname` and the test refuses a different
  hostname (13/13) and a missing hostname (missing-identity error).

## Fold association (BS-11)

- The kernel FOLD_EPI branch now uses two separate model-order adds per quad:
  `total = total + _tf32_trunc(p0)` then p1. A new
  `bench/test_kernel_fold.py` (11/11) asserts the model's sequential fold on
  an adversarial wide-exponent tuple where sequential and grouped differ by
  2,048, replays the reshape/split tree against the head mapping, and statically
  rejects `tl.sum` in the FOLD branch or a `p0 + p1` grouping.
- `scripts/epilogue_probe.py` adds a `fold_order_probe` with weights spanning
  1e-9..1e6 and an alternating sign pattern. On the installed baseline:
  sequential max abs **512**, pairwise **2,048**, grouped **2,048** — the
  baseline selects sequential, matching the model/kernel.

## Performance (BS-9)

- The dot is now computed in `[BN, H]` orientation
  (`tl.dot(k, tl.trans(q))`) and the 32 head vectors are extracted by nested
  `tl.reshape`/`tl.split` instead of 32 masked `tl.sum` reductions. The exact
  `tl.fma` chains, TF32 truncation, and sequential fold are unchanged.
- C500 GPU 5, NON-DEPLOY:
  - `edge_partial_newest_block` (64 rows, 7 trials): PASSED, speedup **1.169**,
    max abs 0.0625, zero tolerance/multiset failures.
  - `tail_lc131k_m1024_b512m` (1,024 rows, 3 trials, 256 correctness rows):
    PASSED, speedup **1.017**, max abs 0.125, zero failures.
  - The earlier exact-chain implementation measured 0.209/0.181; the split
    tree removes the per-head reduction cost.

## Aggregate memory defect (BS-15, new)

The first 16-chunk `--run` failed at chunk 14 with `torch.OutOfMemoryError`
(59.17 GiB allocated, 3.93 GiB request). A direct per-trial memory diagnostic
showed each trial's case allocating **8.453 GiB and never being released**:
8.45 -> 16.91 -> 25.36 GiB across trials, explaining the OOM at 7 trials.

Root cause: `_bind_deployed` captured the mutable `inputs` dict, and
`inputs["baseline_launch"]` stored that closure — a reference cycle
(`inputs -> closure -> inputs`) that pinned every trial's multi-GiB tensors
until a gc pass. Fix: the closure now captures `q`, `kv`, `weights`, `starts`,
and `ends` as locals; it never references `inputs`. After the fix the direct
diagnostic is flat at 8.453 GiB allocated across four trials (max allocated
16.906 GiB during the two-case overlap; reserved 20.9 GiB).

`bench/test_timed_path.py` adds a static check that the launch closure does not
capture `inputs` (22/22). The aggregate plan was restarted after the fix; its
result is appended below.

## Evidence corrections (BS-13)

- The docs now treat the committed probe artifacts as the authority:
  - v4 (`idx01_c500_epilogue.json`) recorded resident `max_abs = 0.0`;
  - v5 (`idx01_c500_epilogue_v5.json`) records **0.0078125** resident,
    **6.103515625e-05** dense, fold-order sequential 512 vs 2,048;
  - the earlier brute-force value `0.015625` / v3 `0.00390625` are labeled as
    superseded intermediate runs, not as the committed artifact.
- The round-6 summary uses the regenerated `bench/results.jsonl` hash, not the
  stale round-5 value.

## Verification (this round so far)

```
correctness 22/22; contract 9/9; index 14/14; L2 19/19; workloads 15/15;
comparator 7/7; aggregate 28/28; result_schema 35/35; timed_path 22/22;
epilogue_contracts 16/16; aggregate_run 13/13; kernel_fold 11/11;
route audit 18/18 + PASS; linter 68/68; dry-run + lint PASS.
```

## Aggregate measurement (BS-9 / BS-12 / BS-14 evidence)

The first 16-chunk `aggregate_consume.py --run` OOMed at chunk 14 (59.17 GiB
allocated, 3.93 GiB request); the BS-15 closure-cycle fix above removed the
8.453 GiB-per-trial retention. The second run then failed at chunk 0:

```text
aggregate record failed: provenance missing identity ['hostname']
```

`result_schema._identity_fields` still omitted `hostname`, while
`_check_same_device` now requires it unconditionally (BS-14). Fixed by adding
`hostname` to the identity fields; `bench/test_result_schema.py` adds a
provenance-hostname check (36/36). The third run completed:

```text
PLAN /tmp/idx01_r6_plan.json chunks=16 rows=131072 eligible=13 sha256=e0c23a9719ae60db7c607ce1a20b8290a38036349a6ed74f5bbc256d7000778f
AGGREGATE chunks=16 event_speedup=0.6952 wall_speedup=0.6960 target=1.5 meets=False evidence=non_deploy gpu_arch=C500 out=/tmp/idx01_c500_r6_aggregate.jsonl
PASS /tmp/idx01_c500_r6_aggregate.jsonl result records
lint=0
event aggregate gate PARTIAL meets False event_speedup 0.6951994709989611 wall_speedup 0.6959936363827292 chunks 16 production True
run_ids_distinct True
evidence non_deploy C500 5 0000:38:00.0
```

The `aggregate_consume.py --run` exit status is 1 because the wall target is
not met; the aggregate record itself was written, lints clean, and is
`gate_status=PARTIAL` by evidence class. The six identity keys match and each
chunk carries its own `run_id`; the record and all 16 per-chunk JSONL files,
the plan, and the log are committed under
`runs/c500_smoke/aggregate_r6/` with a `SHA256SUMS` manifest.

Per-chunk speedups (c0–c2 ineligible fallback; c3–c15 eligible):

```text
c00 0.1395  c01 0.1591  c02 0.2575  c03 0.3970  c04 0.3886
c05 0.5895  c06 0.4709  c07 0.6045  c08 0.8701  c09 0.6639
c10 1.0447  c11 1.1342  c12 0.8480  c13 1.3252  c14 1.1100
c15 1.0237
```

The eligible candidate median is about 30.2–31.4 ms per 8,368-row chunk and
20.7 ms for the 5,552-row last chunk, while the baseline median grows from
12.0 ms to 41.6 ms. The candidate is not faster at production geometry; the
4.19x work reduction is offset by streaming the candidate K logical load volume per query
row. The implied K-streaming rate from the measured times is roughly
560–580 GB/s (`rows × 16,384 × 128 bytes / time`; arithmetic inference, not a
hardware counter). The deployed baseline reuses one KV tile across many query
rows. This is the BS-16 follow-up: cross-row K reuse / candidate-block
grouping before a Gate 1 A/B speedup claim. The 64-row/1,024-row smoke
speedups (1.169/1.017) are real but do not extrapolate to the 8,368-row
chunks; the aggregate is the production-geometry result.

## Round-6 final verification and evidence

The final local suite is:

```
correctness 22/22; contract 9/9; index 14/14; L2 19/19; workloads 15/15;
comparator 7/7; aggregate 28/28; result_schema 36/36; timed_path 22/22;
epilogue_contracts 16/16; aggregate_run 13/13; kernel_fold 11/11;
route audit 18/18 + PASS; linter 68/68; dry-run exit 0 + lint PASS.
```

`bench/results.jsonl` was regenerated after the final code changes and lints
clean: sha256 `57ae798121d3293815704079a5e09c5b3262f50df8692ad931391ba66c0b1d3c`.

Round-6 evidence hashes:

```
probe v5        7c1a4de6c4b513e156fdf9b00716641b26fd8dd0e90f2bce79d3e43e9b91c359
probe v5 log    8d4b6988b76814b66a04542b3a14d131655a71da8fbdff2322d8e2b32c8735e9
edge jsonl      4cab93c6935b529b9fbb1c69d296543b49f5750a2ad8be8f2a79aefbee07867c
edge log        856b969c8ca169a71347627263a752723d4452fd569eeac149f909e691f1435d
tail jsonl      5fe7164a95163c0f25d0fd038674c06083fc814f107df8749b65418e8d7017be
tail log        e5fdbaa2da2db68ff82ea39b4ba3ea2505a3bc4954be488a0a1f811d8a40758d
aggregate       d41e29f0b381def8d9b4a2458e62c7be64b6ddf02914af39cbdb045ef4fe275a
aggregate log   d403f95b098ef1621e3fa066b47b2bba8299df7b4ab1149f58a633d72aa4ff13
plan            e0c23a9719ae60db7c607ce1a20b8290a38036349a6ed74f5bbc256d7000778f
```

No C550 claim; all C500 records remain `evidence_class=non_deploy`,
`gpu_arch=C500`, gate at most PARTIAL.

The final task copy was staged to the C500 container and the same CPU suite
passed there (`/opt/conda/bin/python -I`):

```
correctness 22/22; contract 9/9; index 14/14; L2 19/19; workloads 15/15;
comparator 7/7; aggregate 28/28; result_schema 36/36; timed_path 22/22;
epilogue_contracts 16/16; aggregate_run 13/13; kernel_fold 11/11;
route audit 18/18 + PASS; linter 68/68; dry-run exit 0 + lint PASS.
```

---

# Round 7 (2026-12-14 20:40–22:xx) — fallback timed path and K-reuse performance

Round contract: fix BS-17 (fallback timing must exclude the correctness-only
gather), implement the sorted-block/BM candidate schedule with schedule-cost
accounting (BS-16), and rerun the C500 tail/aggregate. Formal C550 gates remain
blocked; no C550 claim.

## BS-17 — correctness vs timed fallback closures

- `bench/candidate_launch.py` (new, stdlib) provides
  `make_correctness_launch(deployed, gather, on_call)` and
  `make_timed_launch(deployed, on_call)`. The first runs deployed + gather;
  the second runs only deployed.
- `bench/adapter.py` uses the correctness factory for the fallback
  `candidate_correctness_launch` and the timed factory for
  `candidate_timed_launch`; the eligible arm uses the kernel closure for both.
  `call_candidate` uses the correctness closure and the new
  `call_candidate_timed` uses the timed closure.
- `bench/benchmark.py` calls the correctness closure for the initial verdict,
  resets the dispatch counters, then uses `call_candidate_timed` for warmup,
  calibration, and the timed A/B. The comparator still sees the fallback
  gather and dispatch counts.
- `bench/test_timed_path.py` (35/35) statically checks the factories and adds
  a runtime spy: one timed fallback call performs exactly one deployed call
  and zero gather calls. The static check also proves the adapter's
  `candidate_timed_launch` path has no `_fill_candidate_from_baseline`.
- A real fallback chunk (c00) now measures candidate 2,615.8 us vs baseline
  2,590.2 us (speedup 0.9902); c01 is 4,817.4 vs 4,844.5 us (1.0056). The old
  aggregate's c00-c02 candidate times were 19.2/30.6/35.1 ms because of the
  gather; those values are superseded.

## BS-16 — sorted-block/BM kernel and schedule accounting

- `solution/candidate_scores.py`:
  - `build_candidate_schedule(blocks)` returns stable-sorted blocks and the
    original block-column index (`torch.sort(..., stable=True)`); the public
    entry builds it when the caller does not supply one.
  - `build_schedule_with_timing(blocks)` measures one steady-state sort with
    CUDA events and returns the timed schedule; the adapter records
    `schedule_us`/`schedule_median_us` and the result `speedup` uses
    `candidate_median + schedule_median`.
  - the kernel grid is `(cdiv(rows, BM), cdiv(width, BN))`; each program loops
    over `BM` rows, computes `block = SB[row, rank//BLOCK]`,
    `slot = SIDX[row, rank//BLOCK]*BLOCK + rank%BLOCK`, and stores every score
    back to its original slot. The exact `[BN,H]` dot, split-tree,
    TF32-truncating sequential fold, and output order are unchanged.
  - `KDA_CANDIDATE_BM`, `KDA_CANDIDATE_BN`, and `KDA_CANDIDATE_SORTED` are
    diagnostic controls. `KDA_CANDIDATE_SORTED=0` uses the original block
    order with an identity slot index (no sort, no scatter); it is the fastest
    correct configuration measured.
- `bench/candidate_index.py` adds a stdlib sorted-block schedule and
  rank-to-slot scatter reference. `bench/test_candidate_index.py` (18/18)
  covers unsorted blocks, duplicates, `-1` padding, short rows, and partial
  newest blocks; `bench/test_kernel_fold.py` (16/16) adds static `SB`/`SIDX`/
  `BM`/slot-store checks.

## C500 screening (GPU 5, NON-DEPLOY)

First quick edge (64 rows, 1 trial): PASSED, speedup 0.641 with BM=4/BN=64
sorted scatter; schedule 160 us. Not a production number.

Tail `tail_lc131k_m1024_b512m`, 3 trials, BN=64, sorted scatter (BM 1/2/4/8):

```
bm1 0.5232 (kernel 7211.3 us)  bm2 0.5057 (7477.0)
bm4 0.5021 (7522.3)            bm8 0.5189 (7274.5)
```

The direct scatter store is the regression. A schedule/store diagnostic on
the same tail:

```
orig_contig  bm1 4006.2 us   bm4 4987.3 us
sorted_contig bm1 3739.2 us  bm4 4335.6 us
sorted_scatter bm1 7162.9 us bm4 7406.8 us
orig_scatter  bm1 14547.8 us bm4 14857.6 us
sort stable 392.2 us (min 387.3, max 401.7)
```

The sorted contiguous traversal is ~7% faster than the original contiguous
traversal, but the sort costs 0.36–0.40 ms and the direct slot scatter adds
~3.0 ms. A BN/BM/warps screen with sorted contiguous storage found BN=256 is
the best tile (BM=4, warps 4: 2,179.7 us; BM=1: 2,266.4; BN=128: 2,516.4;
BN=512/1024 slower or over shared memory). BM=4/BN=256 with the original
(identity-slot) schedule is 2,495–2,535 us and writes correct candidate-order
output with no sort/permute.

Seven-trial tail comparison, BN=256/BM=4, stratified 256-row correctness
sample (`first 128 + last 128`), GPU 5:

```
orig (KDA_CANDIDATE_SORTED=0): PASSED speedup 1.5695
  baseline 3980.0 us, kernel 2535.9 us, schedule 0.0 us, effective 2535.9 us
sorted (direct scatter):       PASSED speedup 0.6805
  baseline 3984.9 us, kernel 5458.4 us, schedule 397.8 us, effective 5856.3 us
```

Roofline diagnostics (GPU 5, NON-DEPLOY):

```
copy 2 GiB (read+write 4 GiB): 2990.3 us -> 1436.3 GB/s
K-load-only (sorted contig, BN=256/BM=4): 1219.8 us
K-load-only (original contig, BN=256/BM=4): 1348.2 us
full kernel (sorted contig, BN=256/BM=4): 2182.5 us
full kernel (original contig, BN=256/BM=4): 2495.2 us
```

The candidate's 2.15 GB K logical load volume at ~1.44 TB/s copy bandwidth
has a ~1.5 ms copy-bandwidth estimate; the measured load-only kernel is
1.22–1.35 ms and includes L2 reuse, so it is not a pure HBM floor. The exact
fold adds ~0.96–1.15 ms. The sorted schedule does not create cross-row K
reuse on the synthetic per-row random block tables (BM=1/2/4/8 all
~7.2–7.5 ms at BN=64); BM=4's union is only ~10% smaller than four independent
row payloads, so the L2-fit assumption does not translate into a win.

## Aggregate

The 16-chunk aggregate was restarted with the best correct configuration
(`KDA_CANDIDATE_SORTED=0 KDA_CANDIDATE_BM=4 KDA_CANDIDATE_BN=256`), 7 trials
per chunk, 256 stratified correctness rows, and the BS-17 timed fallback.
It completed all 16 chunks on GPU 5:

```
AGGREGATE chunks=16 event_speedup=1.2459 wall_speedup=1.2458 target=1.5 meets=False evidence=non_deploy gpu_arch=C500
gate PARTIAL event 1.2459430673384726 wall 1.2458462078399173 chunks 16 production True
plan correctness_rows=256 policy=stratified_first_last num_trials=7
fallback c00-c02 speedups 0.9902 / 1.0056 / 1.0066
eligible-only event speedup 1.2620
```

The corrected fallback chunks measure the deployed call only (candidate
2,615.8/4,817.4/9,054.7 us vs baseline 2,590.2/4,844.5/9,114.1 us), replacing
the old 0.6960 distortion. The aggregate is still below the 1.5 target, and
the best correct tail is 1.5695 below 2.0; the performance verdict is NO-GO.
The aggregate record lints clean and is `PARTIAL` by evidence class. This run
is the production-path measurement; the prior 0.6960 aggregate is superseded
because its fallback timed a correctness gather.

Evidence: `runs/c500_smoke/aggregate_r7_orig/` (record sha256
`691523fb...`, log `90e308df...`, plan `e0c23a97...`, 16 chunk records,
`SHA256SUMS`); tail evidence in `runs/c500_smoke/tail_r7/` (orig 7-trial
`283331f3...`, sorted control `039abb77...`, BM screening records).

## Roofline/profile diagnostic (GPU 5, NON-DEPLOY)

`scripts/perf_roofline.py` measured the committed C500 diagnostic:

```
copy 1 GiB: 787.5 us -> 1363.6 GB/s (read+write)
stable sort: 370.7 us; one-shot sort 377.3 us
K-load-only: 1213.6 us
best full kernel: 2501.4 us (BN=256, original slot order; speedup 1.584)
torch.profiler _candidate_kernel: 7472.1 us / 3 calls = 2490.7 us/call
no_go = true (best tail < 2.0)
```

The earlier 2 GiB copy screen measured 1436.3 GB/s; the sorted-contiguous
full kernel was 2182.5 us and the original-contiguous 2495.2 us. The direct
slot scatter adds ~3 ms and the sort ~0.37–0.40 ms, so the directed sorted
schedule cannot reach the target. The committed artifact is
`runs/c500_smoke/roofline_r7/idx01_r7_roofline.json` sha256
`48165fa0...`, log `eb835273...`, manifest `5807ba53...`. No hardware
counters were used.

## Round-7 final verification

Local workstation and the C500 container (`/opt/conda/bin/python -I`) both
pass the final suite:

```
correctness 22/22; contract 9/9; index 18/18; L2 19/19; workloads 15/15;
comparator 7/7; aggregate 28/28; result_schema 36/36; timed_path 35/35;
epilogue_contracts 16/16; aggregate_run 13/13; kernel_fold 16/16;
route audit 18/18 + PASS; linter 74/74; dry-run exit 0 + lint PASS.
```

The C500 evidence task code hash is `251d5745b020233fa285611536e4a544fdab2345e723fa0b1d13e5eed403e6d3`;
the local worktree computes the same hash. `bench/results.jsonl` is
regenerated and lints clean: sha256
`afd628cbfbe5b4d2a65d26bf5537e1ac12abb976f153bc78d182eba8435c1938`.

No C550 claim; all C500 records remain `evidence_class=non_deploy`,
`gpu_arch=C500`. The aggregate record is `PARTIAL` by evidence class; the
performance verdict in the docs is a C500 NON-DEPLOY NO-GO, not a C550
promotion decision.

---

# Round 8 (2026-12-14 21:40–23:xx) — block-major CSR, wall evidence, BS-20/21

Round contract: `.humanize/rlcr/2026-12-14_15-50-07/round-8-contract.md`.
Mainline BS-18 (row-tiled block-major sparse K reuse); blocking BS-19 (wall
Stats/`wall_speedup` + final-code 7-trial edge), BS-20 (W-load OOB), BS-21
(roofline provenance). C500 NON-DEPLOY only; no C550 claim.

## BS-20 — W row clamp

- `solution/candidate_scores.py`: `_candidate_kernel` computes
  `wrow = tl.minimum(row, rows - 1)` and uses it for both `_resident_fold` and
  the non-fold `W` load. `_block_major_kernel` has the same clamp.
- `bench/test_block_major.py` statically rejects `W + row * H` and checks the
  clamped fold/non-fold calls.
- C500 row-count probe (5/6/7 rows, `lc=131072`, all rows compared):
  per-row identity PASSED with `max_abs 0.0625`, zero tolerance/multiset
  failures; block-major `ROW_TILE=4` also PASSED for 5/6/7 rows. Evidence:
  `runs/c500_smoke/rows_r8/` (JSONL/log/workloads + `SHA256SUMS`).

## BS-18 — block-major CSR: implementation and the q-traffic result

The round contract's `offsets[n_blocks*n_tiles+1]` assumed `blocks[row,col]`
is a candidate column index. It is a **KV block id** in `0..lc/8-1`; with
`n_blocks=2,048` candidate columns and `lc/8=16,384` KV blocks, a dense
`(n_blocks, n_tiles)` table has the wrong key space. The implemented builder
enumerates valid `(row, block-column)` pairs, stable-sorts
`key = block*n_tiles + row//row_tile`, and compresses the active keys:

- `offsets[n_segments+1]`, `seg_block[p]`, `seg_tile[p]` (int32);
- `entry_row`/`entry_col` (int32) scatter results to original candidate slots;
- `_block_major_kernel` grid `(n_segments,)`, K tile loaded once per segment,
  `-inf` prefill inside the timed closure, exact pinned fold, int64 output
  address.

`bench/candidate_index.py` adds the stdlib CSR reference;
`bench/test_candidate_index.py` (28/28) covers unsorted blocks, duplicates,
`-1`, short rows, partial newest, rows not divisible by the tile, segment
boundaries, same block across tiles, stable row-major order, and rejections.
`bench/test_block_major.py` (70/70) statically checks the CSR, kernel,
launcher, W clamp, and roofline provenance. `bench/test_timed_path.py`
(37/37) covers both launcher closures. `bench/test_kernel_fold.py` (16/16)
retains the exact-fold/split-tree checks.

### C500 block-major measurements (GPU 5, NON-DEPLOY)

Tail `tail_lc131k_m1024_b512m`, 7 trials, 256 stratified rows, PASSED:

```
ROW_TILE 512 : event 0.1557 wall 0.1570  sched 2149.9 us fill 57.9 us
               kernel 23574.3 us  baseline 4004.1 us  effective 25724.2 us
ROW_TILE 1024: event 0.1487 wall 0.1501  (1 trial screen)
ROW_TILE 2048: event 0.1487 wall 0.1501  (1 trial screen)
DOT_M 8      : event 0.1479 wall 0.1493  (1 trial screen)
```

The 64-row block-major edge (1 trial) is correct but 0.1157 event / 0.1201
wall; the sort/CSR build alone is ~0.9 ms and the kernel ~1.64 ms.

Why block-major loses: on this tail the schedule has 2,097,152 entries and
~32,768 active `(block,row_tile)` segments at `ROW_TILE=512`. The modeled
traffic is `entries*32*128 = 8.0 GiB` of q loads (each entry reloads a 4 KiB
q row) and `segments*8*128 = 32 MiB` of K loads. Per-row order instead reads
a 4 MiB q table once and streams the 2.0 GiB candidate K logical load volume
per call. The 8 MiB L2 holds the 4 MiB q table but not the 16 MiB unique K
bytes; the
block-major kernel is dominated by q/L2 traffic and a tiny `DOT_M=16` MMA
shape, not K reuse. The measured kernel is 23.5 ms vs the per-row 2.5 ms and
the deployed 3.98 ms. This is a design-level NO-GO for the one-dimensional
block-major schedule, not a tuning miss.

## BS-19 — wall Stats and final-code edge

- Result records now carry `baseline_wall`/`candidate_wall` Stats,
  `candidate_effective_wall_us`, and `wall_speedup`; the linter checks their
  ratio and the fill/fallback rules (`scripts/check_results.py` 77/77).
- Final-code edge `edge_partial_newest_block`, 7 trials, all 64 rows compared,
  per-row identity BN=256/BM=4: PASSED event 1.6819 / wall 1.6541; kernel
  172.0 us, baseline 289.3 us. Evidence:
  `runs/c500_smoke/edge_r8_final/`.
- The round-7 tail headline is corrected to wall 1.5680 (event 1.5695 is
  explanatory); wall is the AC-9 judging metric.

## BS-21 — roofline provenance

`scripts/perf_roofline.py` now asserts device identity before timing and
records `run_id`, `task_code_sha256`, `physical_gpu_id`, `pci_bus_id`,
`gpu_uuid`, `hostname`, `idle_before`/`idle_after`, the exact command, and
python/torch/torch_cuda/triton/deep_gemm/MACA/driver/mx-smi versions. It adds
the block-major kernel/traffic section and the 8 MiB L2 working-set comparison.
`bench/test_block_major.py` statically checks these fields. The C500 rerun
(`runs/c500_smoke/roofline_r8/`, JSON sha256
`e6a51c2c8a42683c6eaacad4ad1dcef33da1ff69d42860140ff0c5d3cbac925e`)
asserts GPU 5 (PCI `0000:38:00.0`, UUID
`GPU-70ba8e4c-4a89-6389-109e-62b40e13fd13`) and records idle 0% / 866 MiB
before and 0% / 1,441 MiB after. It measures copy 784.1 us (1,369.3 GB/s),
stable sort 394.2 us, block-major CSR build 2,220.3 us, K-load-only 1,210.5 us,
best per-row kernel 2,500.7 us (1.6041), block-major kernel 23,540.2 us
(effective 25,760.5, 0.1557), and `_block_major_kernel` 70,264.8 us / 3 calls
(23,421.6 us/call). L2 8 MiB: q table 4 MiB fits; unique K 16 MiB does not.
`no_go=true`; this is the quantitative block-major design result.

## C500 aggregate

The 16-chunk aggregate is run with `KDA_CANDIDATE_SCHEDULE=block_major`,
`ROW_TILE=512`, `DOT_M=16`, 7 trials, 256 stratified correctness rows. The
first attempt was stopped after chunk 1 when the new traffic fields were
added to the adapter; the second was stopped after chunk 3 to rerun on the
frozen final code (including the block-major `pos0 < kcols` K-load mask). The
final run writes `runs/c500_smoke/aggregate_r8_bm512/`; its chunk provenance
task hash is `dabd3e4da03c63fcc5322040149d64462744de9eb98217551a9e2e2709851069`,
matching the local worktree. Results are recorded in `docs/results.md` and the
round-8 summary; the verdict is a design-complete C500 NON-DEPLOY performance
NO-GO with the q/K traffic and 8 MiB L2 working set.

Final aggregate result (all 16 chunks PASSED, PARTIAL by evidence class):

```
event_speedup 0.12354395565191925
wall_speedup  0.12403619671105623
target 1.5, meets False, gate PARTIAL, evidence non_deploy, gpu_arch C500
chunks 16, eligible 13, production True, trials 7, correctness 256 stratified
block_major traffic entries 204076194, segments 2107568
  q 835896090624 B (~778.5 GiB), K 2158149632 B (~2.01 GiB)
  stores 6530438208 B, L2 8388608 B
chunk8k_c03: event 0.0631 / wall 0.0638, kernel 179.8 ms, schedule 11.9 ms
```

The aggregate is 10x below the per-row 1.2458 and 12x below the 1.5 target;
the one-dimensional block-major design is rejected by measurement.

Command shape (local workstation; the container receives a bash script over
stdin, so no interactive shell and no service action):

```bash
ssh -F /dev/null -i ~/.ssh/win_id_rsa -o BatchMode=yes ailab@10.201.6.8 \
  'docker exec -i kezengxiang_sglang bash -s' <<'EOF'
cd /mnt2/kezengxiang/kda-tasks/dsv41_flash__indexer_consume_candidate_scan_metax
KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=5 REMOTE_GPU_ID=5 \
CUDA_VISIBLE_DEVICES=5 MACA_VISIBLE_DEVICES=5 \
KDA_CANDIDATE_SCHEDULE=block_major KDA_CANDIDATE_ROW_TILE=512 \
KDA_CANDIDATE_DOT_M=16 TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS=0 \
/opt/conda/bin/python -I bench/aggregate_consume.py --plan /tmp/idx01_r8_plan_final.json \
  --run --out /tmp/idx01_r8_aggregate_final.jsonl --num-trials 7 \
  --correctness-rows 256 --correctness-stratified
EOF
```

The tail/edge/row probes use the same SSH shape with `bench/benchmark.py
--only ... --out /tmp/...`; the roofline uses `scripts/perf_roofline.py --out
/tmp/...`. Every copied evidence file is content-addressed with `sha256sum` in
the local `runs/c500_smoke/*/SHA256SUMS` manifest. Stopping an interrupted run
is done by verified PID + `/proc/<pid>/cwd` only; no `pkill`/`killall` and no
service/container action.

## Verification (round 8)

Local workstation and the C500 container (`/opt/conda/bin/python -I`):

```text
bench/correctness.py                          -> 22/22
bench/test_contract.py                        ->  9/9
bench/test_candidate_index.py                 -> 28/28
bench/test_block_major.py                     -> 70/70
bench/test_kernel_fold.py                     -> 16/16
bench/test_timed_path.py                      -> 37/37
bench/test_result_schema.py                   -> 36/36
bench/test_aggregate_run.py                   -> 13/13
bench/aggregate_consume.py --self-test        -> 28/28
scripts/check_results.py --self-test          -> 77/77
scripts/candidate_route_audit.py --self-test  -> 18/18
bench/benchmark.py --dry-run                  -> exit 0; lint PASS
```

All C500 records are `evidence_class=non_deploy`, `gpu_arch=C500`; the
aggregate is `PARTIAL` by evidence class. The performance verdict is a C500
NON-DEPLOY NO-GO, not a C550 promotion decision.

---

# Round 9 (2026-12-14 22:45–23:xx) — tile-major CSR and q-tile/HBM accounting

Round contract: `.humanize/rlcr/2026-12-14_15-50-07/round-9-contract.md`.
Mainline BS-22/BS-23/BS-24: replace the block-first key with tile-major,
complete the 7-trial ROW_TILE grid, and separate logical q loads from modeled
HBM q traffic. C500 NON-DEPLOY only; no C550 claim.

## Tile-major CSR

- `build_block_major_schedule` now stable-sorts
  `key = tile_idx * key_bound + block_ids` with `key_bound =
  max(valid block)+1`, returns `key_bound`, and decodes
  `seg_tile = key // key_bound`, `seg_block = key % key_bound`. The
  compressed active-key CSR (`offsets[n_segments+1]`, int32 entries) is
  unchanged. The validator checks `key_bound`, seg-block bounds, and seg-tile
  bounds.
- `bench/candidate_index.py` mirrors the same key/decode; docstrings now say
  tile-major.
- `bench/test_candidate_index.py` (28/28) adds the four-row/four-block/two-tile
  ordering case `(0,0),(1,0),(2,0),(3,0),(0,1),(1,1),(2,1),(3,1)` and asserts
  tile 0/tile 1 occupy contiguous record ranges. The old block-first key
  fails this test.
- `bench/test_block_major.py` (70/70) replaces the old key check with
  `builder_key_is_tile_major`, rejects `block_ids * n_tiles`, and checks the
  key_bound/decode literals.
- `bench/adapter.py`/`bench/benchmark.py`/`bench/result_schema.py` carry
  `candidate_k_unique_bytes`; aggregate `work_model.block_major_traffic`
  carries row_tile, q per entry, logical q, q tile/table, L2 fits, modeled HBM
  q, and K unique.
- `scripts/perf_roofline.py` records the same q-tile/table/L2/logical/HBM
  terms and the block-major profiler.

## C500 tile-major tail grid (GPU 5, 7 trials, 256 stratified)

```
ROW_TILE 512 : PASSED event 0.1632 / wall 0.1653; schedule 2085.1 us,
               fill 56.8 us, kernel 22719.2 us; entries 2,097,152 / 32,768
ROW_TILE 1024: PASSED event 0.1504 / wall 0.1522; schedule 2208.3 us,
               kernel 24603.4 us
ROW_TILE 2048: PASSED event 0.1490 / wall 0.1507; schedule 2193.4 us,
               kernel 24589.8 us
```

All variants: 256 stratified rows, `max_abs 0.125`, 4,194,304 cells, zero
invalid/tolerance/multiset failures. Best tile 512. `DOT_M=8` is excluded as a
non-authoritative one-trial screen, not rerun.

## C500 tile-major roofline (GPU 5, NON-DEPLOY)

`runs/c500_smoke/roofline_r9/` (JSON `a5a064fd…`, `no_go=true`):
copy 789.2 us (1360.5 GB/s), stable sort 403.7 us, tile-major CSR build
2211.8 us, K-load-only 1213.1 us, baseline 3967.5 us, best per-row 2499.2 us
(1.5875), tile-major kernel 22670.3 us (effective 24882.2, 0.1595),
`_block_major_kernel` 22,543.8 us/call, q tile 2 MiB fits L2, q table 4 MiB
fits L2, modeled HBM q 4 MiB (`q_table_once`), unique K 16 MiB does not fit.
The logical q load volume remains 8.0 GiB.

## C500 tile-major aggregate

The 16-chunk aggregate (ROW_TILE=512, 7 trials, 256 stratified) writes
`runs/c500_smoke/aggregate_r9_t512/`:

```
event_speedup 0.1477587437353298
wall_speedup  0.14832880579438584
target 1.5, meets False, gate PARTIAL, evidence non_deploy, gpu_arch C500
chunks 16, eligible 13, production True, task 00faef5f...
q logical 835,896,090,624 B; q tile 2,097,152 B fits L2
q table 434,044,928 B (sum; q_table_fits_l2 false)
modeled HBM q 434,044,928 B (q_table_once); unique K 138,919,936 B
K segment bytes 2,158,149,632; stores 6,530,438,208; L2 8,388,608
```

The first eligible chunk c03 is 0.0742 event / 0.0747 wall (kernel 152.7 ms,
schedule 10.3 ms) vs a 12.2 ms baseline. The logical q load volume is still
835.9 GB; at the target candidate time (222.6 ms) the required sustained L2
read bandwidth is a target-demand estimate of ~3.75 TB/s (per-chunk
2.43-7.97, median 3.77; not a measured hardware ceiling), so the
one-dimensional tile-major design is rejected by measurement.

## Verification (round 9)

Local workstation and C500:

```
bench/correctness.py                          -> 22/22
bench/test_contract.py                        ->  9/9
bench/test_candidate_index.py                 -> 28/28
bench/test_block_major.py                     -> 70/70
bench/l2_working_set.py --self-test           -> 19/19
bench/validate_workloads.py --self-test       -> 15/15
bench/compare_selected.py --self-test         ->  7/7
bench/aggregate_consume.py --self-test        -> 28/28
bench/test_result_schema.py                   -> 36/36
bench/test_timed_path.py                      -> 37/37
bench/epilogue_contracts.py                   -> 16/16
bench/test_aggregate_run.py                   -> 13/13
bench/test_kernel_fold.py                     -> 16/16
scripts/candidate_route_audit.py --self-test  -> 18/18
scripts/check_results.py --self-test          -> 77/77
```

All C500 records are `evidence_class=non_deploy`, `gpu_arch=C500`; the
aggregate is `PARTIAL` by evidence class. No C550 claim.

---

# Round 10 — two-dimensional q/K window tile and final verdict

## Re-anchor and contract

Read order: `.humanize/kernel-agent/refined-plan.md`,
`.humanize/rlcr/2026-12-14_15-50-07/goal-tracker.md` (v21), the round-9
review, and `.humanize/bitlesson.md`. The round contract is
`.humanize/rlcr/2026-12-14_15-50-07/round-10-contract.md`: one mainline
objective (complete the G-AC-5 performance search with the 2-D q/K tile and
the bounded per-row tuning/dispatch sweep on final code, then record the
measured verdict), G-AC-5 + G-AC-4 targets, external C550 bundle as the only
blocking side issue, and the non-fit traffic model / validator / linter items
queued. BitLesson selector returned
`BL-20261214-sorted-schedule-scatter-roofline`,
`BL-20261214-block-major-q-traffic`,
`BL-20261214-correctness-vs-timed-fallback`,
`BL-20261214-measured-record-identity`, and
`BL-20261214-summary-fullfile-evidence-gate` for the three sub-tasks.

GPU state: GPU 0/1 first showed `sglang::schedul` processes, then the host
went fully idle; GPU 2/3 later showed sglang schedulers (not started by this
task, never touched). GPU 5 was idle for every run and was the only card used;
no service/container start/stop and no `pkill`/`killall`.

## Implementation

- `solution/candidate_scores.py` adds `build_window_schedule` /
  `build_window_schedule_with_timing`: each row is stable-sorted by
  `block >> bucket_shift` (default 8 = 256 KV blocks = 2,048 positions =
  256 KiB K window), `-1` padding sorts last via a per-row sentinel, and the
  result carries `(sorted_blocks, order)` plus `rank_of_col` (original block
  column -> sorted column). The inverse is a second `torch.argsort(order)`
  because a direct scatter of the arange costs ~1.0 ms on C500.
- `_candidate_row` is factored out of `_candidate_kernel`; with
  `OUT_SORTED=True` it stores traversal-rank-contiguous output and does not
  load the original slot index. `NUM_STAGES > 1` uses
  `tl.range(0, BM, num_stages=...)`; otherwise the original `tl.static_range`
  unroll is retained.
- `_permute_candidate` copies each original block column's eight scores from
  its sorted 32-byte segment to candidate order using `rank_of_col`.
- `make_candidate_launcher`/`candidate_scores_int8` support
  `schedule_mode="window"` with `out_sorted=True`, `rank_of_col`, and a bound
  `sorted_output`; the timed closure runs compute then permutation. The
  bucket sort/rank build is schedule cost and is added once by the harness.
- `bench/adapter.py` adds `KDA_CANDIDATE_SCHEDULE=window`,
  `KDA_CANDIDATE_BUCKET_SHIFT`, `KDA_CANDIDATE_WARPS`, and
  `KDA_CANDIDATE_STAGES`; it records bucket shift, n_tiles, K-window bytes,
  and permutation bytes. The result schema, benchmark record, and aggregate
  model carry the new fields; `_window_traffic` models q once per row per
  window, one K bucket sweep per chunk, and the permutation volume.

## Local CPU validation

```text
bench/test_candidate_index.py                  -> 32/32
bench/test_window.py                           -> 33/33
bench/test_block_major.py                      -> 70/70
bench/test_kernel_fold.py                      -> 16/16
bench/test_timed_path.py                       -> 38/38 (C500 container)
bench/aggregate_consume.py --self-test         -> 34/34
bench/correctness.py                           -> 22/22
bench/test_contract.py                         ->  9/9
bench/l2_working_set.py --self-test            -> 19/19
bench/validate_workloads.py --self-test        -> 15/15
bench/compare_selected.py --self-test          ->  7/7
bench/test_result_schema.py                    -> 36/36
bench/epilogue_contracts.py                    -> 16/16
bench/test_aggregate_run.py                    -> 13/13
scripts/candidate_route_audit.py --self-test   -> 18/18
scripts/candidate_route_audit.py --path solution -> PASS
scripts/check_results.py --self-test           -> 77/77
bench/benchmark.py --dry-run                   -> exit 0; lint PASS
```

The static tests were updated for the helper refactor (the W clamp and fold
checks now read `_candidate_row`) and for the int64-safe sorted store; no
check was weakened.

## C500 compile/correctness smoke (GPU 5, NON-DEPLOY)

`edge_partial_newest_block`, 1 trial, 64 correctness rows, window
BM=4/BN=256/warps=4/stages=1: `PASSED speedup 0.5019`, kernel 169.2 us,
schedule 160 us, `max_abs` within the frozen tolerance. The first window
compile proves `tl.range`/reshape/split/permute and the rank gather lower on
MACA 3.10.1.11.

## Tail screen (`tail_lc131k_m1024_b512m`, 3 trials, 256 stratified)

All rows PASSED correctness; times are microseconds, `eff = kernel + schedule`.

| config (BM,BN,warps,stages) | kernel | schedule | eff | speedup |
|---|---|---|---|---|
| 4,256,4,1 | 2,364.9 | 1,605.9 | 3,970.8 | 1.0045 |
| 8,256,4,1 | 2,337.0 | 1,664.0 | 4,001.0 | 0.9942 |
| 2,256,4,1 | 2,432.8 | 1,652.7 | 4,085.5 | 0.9749 |
| 1,256,4,1 | 2,478.3 | 1,633.5 | 4,111.9 | 0.9705 |
| 4,256,8,1 | 3,825.2 | 1,659.1 | 5,484.3 | 0.7249 |
| 4,256,2,1 | 4,686.1 | 1,638.7 | 6,324.7 | 0.6308 |
| 2,512,4,1 | 4,890.9 | 1,674.5 | 6,565.4 | 0.6083 |
| 4,512,4,1 | 5,579.0 | 1,633.3 | 7,212.3 | 0.5538 |
| 8,128,4,2 | 5,805.8 | 1,633.0 | 7,438.8 | 0.5347 |
| 4,64,4,2 | 5,977.3 | 1,625.6 | 7,602.9 | 0.5226 |
| 4,128,4,3 | 6,048.3 | 1,638.1 | 7,686.4 | 0.5212 |
| 4,128,4,2 | 6,039.6 | 1,637.6 | 7,677.2 | 0.5184 |

`BN=256/stages=2/3` fails compilation with
`OutOfResources: shared memory, Required: 98304, Hardware limit: 65536`.
`BN=128` fits stages 2/3 but is ~2.6x slower. Warps 2/8 lose. The window
compute is ~2.34 ms versus the identity per-row 2.54 ms, but the bucket sort
plus permutation costs more than the 0.2 ms kernel gain.

## Schedule and permutation calibration (GPU 5, tail)

Measured with CUDA events, median of five, after one warm build:

```text
div bucket                 29.4 us
where padding sentinel     55.8 us
argsort bucket key        328.4 us
argsort raw blocks        331.8 us
gather sorted blocks       73.2 us
order int32 contiguous     35.8 us
scatter inverse           1006.8 us   (initial builder, rejected)
argsort inverse            384.8 us   (final builder)
gather permutation         223.9 us
scatter permutation       4188.0 us   (rejected)
```

The initial 1,605.9 us schedule was dominated by the scatter inverse; the
final builder uses the argsort inverse and measures 996.4 us on the 7-trial
window tail (the remaining cost is the two 2M-element argsorts plus the
bucket gather). The permutation gather is 0.22 ms; a scatter of the same
32-byte segments is 4.19 ms and was rejected. A direct launcher diagnostic
on the same tail measures the window closure at 2,307.2 us with the exact
fold (2,083.3 us compute + 223.9 us permutation); the identity kernel is
2,544.9 us in the 7-trial run, so the locality gain is ~460 us before the
schedule/permutation overhead.

## Final-code 7-trial tail (GPU 5, NON-DEPLOY, 256 stratified)

```text
identity per-row BM=4/BN=256/w4/s1: PASSED event 1.5653 / wall 1.5548
  baseline 3983.6 us, kernel 2544.9 us, schedule 0.0, eff 2544.9, max_abs 0.125
window BM=8/BN=256/w4/s1:           PASSED event 1.1933 / wall 1.1896
  baseline 3977.0 us, kernel 2336.5 us, schedule 996.4, eff 3332.9, max_abs 0.125
```

Evidence: `runs/c500_smoke/tail_r10_final/` (`r10_final_ident.jsonl` sha256
`37fa44c9…b741c5`, `r10_final_window.jsonl` sha256 `d3b52169…58c0d1`, logs
hashed in the same manifest). This closes MG-R9-2 for the tail: the final-code
per-row speedup is 1.5548 wall / 1.5653 event, matching the round-7
1.5680/1.5695 direction, and the 2-D window tile is slower end-to-end.

## Aggregate (final code, identity per-row)

Command shape (GPU 5, NON-DEPLOY; 16 chunks, 7 trials, 256 stratified):

```bash
/opt/conda/bin/python -I bench/aggregate_consume.py --plan /tmp/r10_plan.json
/opt/conda/bin/python -I bench/aggregate_consume.py --plan /tmp/r10_plan.json \
  --run --out /tmp/r10_aggregate_ident.jsonl --num-trials 7 \
  --correctness-rows 256 --correctness-stratified
```

Plan sha256 `e0c23a9719ae60db7c607ce1a20b8290a38036349a6ed74f5bbc256d7000778f`
(identical to round 9). Result: 16 chunks, 13 eligible, 105,968 eligible
rows, all PASSED; event **1.2418581239081** / wall **1.2416195926701188**,
target 1.5, `meets_target=false`, `PARTIAL`, `non_deploy`, task
`ac2d94b6…f99d`. The aggregate exits 1 because wall is below target.

Per-chunk wall speedups (chunk, lc, speedup): 0/8,368/0.9976,
1/16,736/0.9936, 2/25,104/1.0019, 3/33,472/0.6503, 4/41,840/0.6232,
5/50,208/0.9309, 6/58,576/0.7431, 7/66,944/0.9557, 8/75,312/1.3560,
9/83,680/1.0229, 10/92,048/1.6317, 11/100,416/1.7607,
12/108,784/1.3119, 13/117,152/2.0465, 14/125,520/1.7069,
15/131,072/1.5598. The candidate wins only after `lc ≈ 75k`; the low-lc
eligible chunks keep the aggregate below 1.5.

Post-hoc dispatch analysis (`scripts/dispatch_analysis.py`, measured chunk
medians only, not a new run): oracle `min(baseline, candidate)` wall bound
1.346522; best `lc >= T` threshold (T=70,000) 1.3464 wall; parity lc
75,312. Even a perfect per-chunk dispatch cannot reach 1.5 with this kernel.

The window design is not aggregated because its tail is already slower and
its schedule+permutation overhead grows with chunk rows.

## Final roofline (GPU 5, NON-DEPLOY)

```text
copy 786.2 us -> 1,365.8 GB/s (read+write)
stable sort 389.6 us; window schedule 1,051.9 us; block-major CSR 2,167.0 us
K-load-only 1,215.4 us; baseline 3,974.1 us
best per-row kernel 2,514.3 us (1.5806)
window kernel 2,299.1 us + schedule 1,051.9 = 3,351.0 us (1.1859)
window q logical 268,435,456 B; K window 262,144 B; modeled K HBM 16,777,216 B
window profiler: _candidate_kernel and _permute_candidate
no_go=true
```

Evidence: `runs/c500_smoke/aggregate_r10_ident/` (JSONL sha256
`c4069552…27c35`, log, plan `e0c23a97…`, 16 chunk records,
`dispatch_analysis.json` sha256 `331eb9f1…324b5`, manifest `b7ff5f0a…72a8`)
and `runs/c500_smoke/roofline_r10/` (JSON sha256 `9a51f782…0baf`, log,
manifest `f96741b7…af2d`). Tail manifest `bac2045e…f93d`.

---

# Round 11 — per-row grid, production dispatch, window aggregate

## Re-anchor and contract

Read order: `.humanize/kernel-agent/refined-plan.md`,
`.humanize/rlcr/2026-12-14_15-50-07/goal-tracker.md` (v23), the round-10
review, and `.humanize/bitlesson.md`. Contract:
`.humanize/rlcr/2026-12-14_15-50-07/round-11-contract.md` — one mainline
objective (close the final-code per-row/dispatch/window evidence gaps),
G-AC-5 + G-AC-4 targets, external C550 bundle and the non-monotonic baseline
medians blocking, and the linter/P1/cleanup items queued. BitLesson selector
returned the window/schedule, aggregate identity/coverage, measured-record,
route-pin, and full-file evidence lessons.

## Implementation

- `bench/dispatch_policy.py` (stdlib): `DEFAULT_MIN_LC = 70,000` and
  `dispatch_decision(lc_max, min_lc, hard_eligible, plan_fallback)` returning
  `candidate` / `fallback_dispatch` / `fallback_ineligible` /
  `fallback_plan`. No host sync; the decision uses the scalar `lc_max`.
  `bench/test_dispatch_policy.py` 6/6 (66,944 fallback, 75,312 candidate,
  70,000 boundary, hard guard separate, plan fallback, min_lc=0).
- `bench/adapter.py`: computes `hard_eligible` with the contract guard, then
  the performance policy; records `candidate_dispatch_path`,
  `candidate_dispatch_min_lc`, `candidate_hard_eligible`; increments
  `dispatch_fallback` for a performance fallback. `candidate_bn_k_bytes =
  bn*128` (32 KiB at BN=256) and `candidate_bucket_k_bytes =
  bucket_blocks*8*128` (256 KiB) are separate; `candidate_k_window_bytes`
  aliases the bucket bytes.
- `solution/candidate_scores.py`: public `validate_window_schedule` now
  checks the schedule metadata and the `rank_of_col`/`order` bijection
  inverse; the adapter calls it after the timed build. The
  `bucket_shift=None` path sorts by raw block id with padding last.
- `bench/candidate_index.py`: `window_alignment` measures exact windows,
  pairwise Jaccard, buckets per row-window, and distinct buckets per window.
  Deterministic 1,024-row independent draw: 0/64 exact, Jaccard 0.5622,
  1.9511 buckets/row-window, 5.5625 distinct (64-row: 0.5452 / 1.9568 /
  4.6719). Aligned table: 64/64 exact, Jaccard 1.0.
- `bench/aggregate_consume.py`: work model now derives eligible
  chunks/rows/work from the measured plan (a dispatch plan has fewer eligible
  chunks), `_window_traffic` uses bucket bytes and records `bn_k_bytes` /
  `bucket_k_bytes`; `bench/test_aggregate_run.py` drives a fake 2-chunk window
  aggregate end to end and verifies the traffic fields, linter, and the
  plan-derived required-operator-speedup field (22/22).
- `scripts/check_results.py`: a production plan may have any consistent
  eligible count (0..16); plan/work-model/chunk flags must agree. Aggregate
  window chunks require `work_model.window_traffic` with positive q/K/permute
  fields and non-empty byte lists (82/82).
- `scripts/dispatch_analysis.py`: eligible-only oracle (ineligible chunks
  keep the baseline), explicit `lc_max`, dispatch-path mix, self-test 5/5.
- `scripts/window_calibration.py`: committed calibration artifact for the
  inverse/permutation variants and the closure split.
- Docs: cross-row sharing corrected to “within-row bucket grouping; partial
  cross-row overlap (Jaccard ~0.56)”; BN K tile vs bucket separated;
  `docs/results.md:26` K-load-only wording fixed.

## Identity grid (final code `9809affc…`, 3 trials)

16 configs on the frozen tail, 3 trials, 256 stratified, GPU 5; event
speedups (candidate effective us in parentheses):

```text
BM=4 BN=256 w4 s1   1.5638 (2545.9)   <- winner
BM=8 BN=256 w4 s1   1.5542 (2558.2)
BM=2 BN=256 w4 s1   1.5153 (2635.3)
BM=1 BN=256 w4 s1   1.4502 (2735.9)
BM=4 BN=256 w8 s1   0.9421 (4225.8)
BM=8 BN=64  w4 s1   0.8003 (4963.3)
BM=4 BN=256 w2 s1   0.7018 (5692.4)
BM=2 BN=512 w4 s1   0.6798 (5843.5)
BM=4 BN=512 w4 s1   0.5988 (6656.3)
BM=8 BN=128 w4 s2   0.5927 (6712.1)
BM=4 BN=128 w4 s3   0.5815 (6899.7)
BM=4 BN=128 w4 s2   0.5754 (6903.3)
BM=4 BN=64  w4 s2   0.5657 (7012.4)
```

Compile/shared-memory outcomes: `BN=256 w4 s2` and `s3` fail with
`OutOfResources: shared memory, Required: 98304, Hardware limit: 65536`;
`BN=1024 w4 s1` fails with `Required: 131072`. The winner is unchanged:
BM=4/BN=256/w4/s1. Seven-trial rerun: event **1.5616** / wall **1.5561**,
candidate closure 2,539.5 us, `max_abs 0.125`, dispatch path `candidate`,
hard eligible true, min_lc 70,000. Evidence
`runs/c500_smoke/tail_r10_identity_grid/` (32 files, manifest
`5e27e55d…d163e`) and `runs/c500_smoke/tail_r11_winner/` (JSONL
`c8160955…a736a`, manifest `b1de88b1…8106`).

## Dispatch aggregate

`aggregate_consume.py --plan /tmp/r11_plan_dispatch.json
--dispatch-min-lc 70000 --run --out /tmp/r11_aggregate_dispatch.jsonl
--num-trials 7 --correctness-rows 256 --correctness-stratified`, GPU 5,
`KDA_CANDIDATE_MIN_LC=70000`, per-row BM=4/BN=256/w4/s1:

```text
PLAN chunks=16 rows=131072 eligible=8 sha256=28f8b3ef…24a9
AGGREGATE event 1.346492 wall 1.345747 target 1.5 meets=False PARTIAL
work full 8,590,000,128 eligible 6,349,217,088 ineligible 2,240,783,040
candidate_work 1,050,673,152 reduction 2.6098 required S 1.8214
paths c00–c02 fallback_ineligible; c03–c07 fallback_dispatch; c08–c15 candidate
eligible weighted wall S 1.5516 (239,966.4 / 154,655.2 us)
```

The first dispatch pass wrote `work_model.required_operator_speedup` as
`candidate_work / denominator` (0.3014); the correct plan-derived value is
`eligible_work / denominator` (1.8214). Fixed before committing, with a new
`window_required_speedup_plan_derived` end-to-end check
(`bench/test_aggregate_run.py` 22/22), and the aggregate was rerun from
scratch (new run ids; 01:38–01:56). The run command, plan, log, 16 chunk
records, and analysis are committed under
`runs/c500_smoke/aggregate_r11_dispatch/`.

The round-11 analysis initially used the plan's `eligible` flag (the 70k
policy) instead of `candidate_hard_eligible`, so it masked the hard-eligible
sub-threshold chunks. Corrected analysis: the record's candidate-side wall
is **1.345747**, the production policy estimator at `dispatch_min_lc=70,000`
is **1.346772**, and the hard-eligible oracle is **1.347103**. Hard-eligible
`lc` thresholds: 50k 1.346808, 60k 1.346619, 70k 1.346772, 80k 1.309657,
90k 1.307475, 100k 1.245350, 110k 1.150806. The first hard-eligible win is
lc 50,208 (1.0034, single-sample noise); the first consistent win is lc
75,312 (>1.01 suffix). No threshold reaches 1.5. In round 12 the record was
rebuilt metadata-only from the same chunk JSONLs (`--reaggregate`;
`production=true`, `hard_gate_plan=false`, `dispatch_min_lc=70000`, timings
and run ids unchanged). Current hashes: JSONL `9061cdfd…6ca2f`, analysis
`ea26eaf2…ac6a`, manifest `9b616eba…b991f`, plan `28f8b3ef…24a9`.

## Window aggregate

`aggregate_consume.py --plan /tmp/r11_window_plan.json --run --out
/tmp/r11_aggregate_window.jsonl --num-trials 7 --correctness-rows 256
--correctness-stratified`, GPU 5, window BM=8/BN=256/w4/s1,
`KDA_CANDIDATE_MIN_LC=0`:

```text
PLAN chunks=16 rows=131072 eligible=13 sha256=e0c23a97…7788f
AGGREGATE event 0.692260 wall 0.693067 target 1.5 meets=False PARTIAL
eligible 13 chunks 105,968 rows; weighted wall S 0.6822
schedule 10.3 ms/chunk (7.1 ms last chunk); kernel 23.2–28.6 ms
work_model.window_traffic entries 204,076,194
q logical/HBM 27,778,875,392 B (q table 434,044,928 B > 8 MiB L2)
k logical 208,974,022,656 B; k unique/HBM 138,919,936 B
permute 13,889,437,696 B; sorted store 6,944,718,848 B
bn_k_bytes [32768]; bucket_k_bytes [262144]; bucket_shift 8
```

The 1,024-row tail's 1.19 does not extrapolate to production chunks: the
per-row bucket sorts grow to ~10.3 ms per 8,368-row chunk, and the window
kernel (23.2–28.6 ms) is already slower than most baselines before the
schedule is added. This is the end-to-end rejection the round-10 tail
needed. The modeled K HBM term is an optimistic lower bound (actual
traffic is higher when bucket occupancy does not align). Evidence
`runs/c500_smoke/aggregate_r10_window/` (JSONL sha256 `649098c2…479846`,
log `bae527fc…13236d`, plan `e0c23a97…7788f`, manifest `6c63b5e2…7278f`);
the aggregate was rebuilt metadata-only in round 12 (`production=true`,
`hard_gate_plan=true`, `dispatch_min_lc=0`, timings/run ids unchanged), lints
clean, 16 distinct chunk run ids, idle 0% after.

## Baseline chunk medians

The 7-trial dispatch rerun reproduces the round-10 non-monotonic baseline
medians: c12 26,549.6 us (r10 26,486.8), c13 41,625.0 (41,586.7), c14
34,827.3 (34,673.9), c15 21,269.6 (21,238.8), all within 0.4%. The oracle
bound is record-specific but reproducible; the dispatch verdict is the
measured 1.345747, not the oracle. Five fallback chunks c03–c07 stay within
±0.7% of the deployed baseline.

## Calibration

`scripts/window_calibration.py` on GPU 5, code `9809affc…`, idle 0% before
and after:

```text
bucket schedule total        1053.4 us
scatter inverse              1036.8 us   (rejected)
argsort inverse               383.5 us   (final builder)
torch sort blocks             359.2 us
gather permutation            225.2 us   (final)
segment-scatter permutation  4187.8 us   (rejected)
window closure               2303.5 us
  _candidate_kernel          2075.8 us
  _permute_candidate          207.4 us
```

Evidence `runs/c500_smoke/calibration_r11/` (JSON sha256
`a8d5f784…f304bb`, log, manifest `b25080f7…5c90d`).

## Round-11 final verification (historical)

Final code is task hash
`9809affc081040cd175bdc8285a77baa788335aebdd55f5ac63acfd1c74fe0f7`
(unchanged). Local suites on the final worktree:

```
correctness 22/22; contract 9/9; index 36/36; window 36/36;
dispatch policy 6/6; block-major 70/70; L2 19/19; workloads 15/15;
comparator 7/7; aggregate 38/38; result_schema 36/36; timed_path 41/41;
epilogue 16/16; aggregate_run 22/22; kernel_fold 16/16;
route audit 18/18; dispatch analysis 5/5; linter 82/82;
dry-run exit 0 + lint PASS.
```

`bench/results.jsonl` was regenerated after the final code change:
sha256 `1761b2079de25f36217b43fb007b5dc0e18505e1e877f5b18638c4315634759b`,
lints clean. Round-11 evidence manifests: dispatch
`4ac0321e…d5cb1`, window `b5b47e7b…d11dec`, identity grid
`5e27e55d…d163e`, winner `b1de88b1…8106`, calibration
`b25080f7…5c90d`, screens `21e03578…4cd15` (NOTE `5828e515…6544d`). Both GPU aggregates ended with
idle 0%, no compute processes, and GPU 5 only; no service/container action.
Round 12 later regenerated `bench/results.jsonl` (`b170975f…`) and rebuilt
both aggregate records metadata-only with corrected plan/analysis metadata;
the hashes above are the round-11 historical values.

## Round 12 - dispatch evidence consistency

Round-11 review (`CHANGES REQUIRED`) found four consistency gaps:
the dry-run/adapter dispatch table ignored the 70k policy, the dispatch
analysis used plan eligibility instead of the hard guard, the aggregate
linter skipped the 8-eligible dispatch plan because `plan.production`
required 13 eligible chunks, and two model strings were inverted. Round 12
re-anchored on `refined-plan.md`, the v25 tracker, and the round-11 review,
wrote `round-12-contract.md`, and selected BitLessons
`BL-20261214-stdlib-bench-preflight`,
`BL-20261215-dispatch-required-speedup-denominator`,
`BL-20261214-aggregate-identity-coverage`, and
`BL-20261214-block-major-q-traffic`.

### Dispatch table and linter

`dispatch_policy.min_lc_from_env()` is now the single env reader (unset or
empty -> 70,000). `bench/benchmark.py::_pre_dispatch_table` loads the policy
module in the stdlib preflight and emits `path`, `hard_eligible`, `lc_max`,
`n_blocks`, `min_lc`, `candidate`, `fallback` from `dispatch_decision`;
`bench/adapter.py::dispatch_table` is identical. `scripts/check_results.py`
validates all four paths and their hard/threshold invariants for every
`cpu_only` dispatch row.

```text
bench/test_dispatch_policy.py       -> 8/8
  preflight dry-run: 33,472 and 32,768 -> fallback_dispatch
                     131,072/131,069   -> candidate
scripts/check_results.py --self-test -> 87/87
python3 -I bench/benchmark.py --dry-run --out bench/results.jsonl -> exit 0
  lint PASS; sha256 b170975feaa186b7c64363b7ddbd10b8dc6d6ef4f89bd4ebf11f06c2b4e0b4d2
```

The dry-run record now lists the two hard-eligible sub-70k workloads as
`fallback_dispatch`; `docs/results.md` has the path/hard-eligible table and
the hard-guard vs policy paragraph.

### Dispatch analysis (hard eligibility, stated estimators)

`scripts/dispatch_analysis.py` now uses `candidate_hard_eligible` for the
oracle, threshold selection, and parity; keys on `lc_max`; and reports
candidate-side, policy, and oracle estimators plus both parity definitions.
Self-test 10/10 covers a hard-eligible/plan-fallback chunk whose candidate
wins.

```text
python3 -I scripts/dispatch_analysis.py \
  --aggregate runs/c500_smoke/aggregate_r11_dispatch/r11_aggregate_dispatch.jsonl \
  --out runs/c500_smoke/aggregate_r11_dispatch/dispatch_analysis.json
measured candidate-side wall 1.3457465
policy wall at min_lc=70000 1.3467720
hard-eligible oracle wall   1.3471028
thresholds 50k 1.3468079, 60k 1.3466187, 70k 1.3467720,
           80k 1.3096574, 90k 1.3074752, 100k 1.2453504, 110k 1.1508059
first_hard_eligible_win_lc 50208 (1.0034, noise)
first_consistent_win_lc    75312 (>1.01 suffix)
```

The earlier "50k/60k/70k identical" and oracle 1.346772 were plan-masked and
are superseded; the NO-GO conclusion is unchanged.

### Aggregate plan metadata and linter

`run_plan` now records `plan.production` from geometry (16 chunks and
131,072 rows), `plan.hard_gate_plan` from 13 eligible/105,968 rows, and
`plan.dispatch_min_lc` from the per-chunk values (asserting one value), and
adds `lc_max` to each chunk row. `check_results.py` runs the 16-chunk
eligibility consistency checks and per-chunk path validation independently
of `plan.production`; `bench/test_aggregate_run.py` drives a fake 16-chunk,
8-eligible dispatch plan end to end and checks production/hard-gate/min_lc,
all three paths, and a clean lint (25/25).

Both committed GPU records were rebuilt **metadata-only** from their
original chunk JSONLs with `--reaggregate` (no timing re-measurement; run ids
preserved):

```text
python3 -I bench/aggregate_consume.py \
  --plan runs/c500_smoke/aggregate_r11_dispatch/r11_plan.json \
  --reaggregate runs/c500_smoke/aggregate_r11_dispatch/chunks \
  --out runs/c500_smoke/aggregate_r11_dispatch/r11_aggregate_dispatch.jsonl \
  --num-trials 7 --correctness-rows 256 --correctness-stratified
  -> event 1.3465 / wall 1.3457 (exit 1, target not met)
python3 -I bench/aggregate_consume.py \
  --plan runs/c500_smoke/aggregate_r10_window/r11_plan.json \
  --reaggregate runs/c500_smoke/aggregate_r10_window/chunks \
  --out runs/c500_smoke/aggregate_r10_window/r11_aggregate_window.jsonl \
  --num-trials 7 --correctness-rows 256 --correctness-stratified
  -> event 0.6923 / wall 0.6931 (exit 1, target not met)
```

Both records now carry `production=true`; dispatch `hard_gate_plan=false`,
`dispatch_min_lc=70000`; window `hard_gate_plan=true`,
`dispatch_min_lc=0`. Chunk timings, speedups, `window_traffic`, and run ids
are unchanged; both lint clean. New hashes: dispatch JSONL
`9061cdfd…6ca2f`, analysis `ea26eaf2…ac6a`, manifest
`9b616eba…b991f`; window JSONL `649098c2…479846`, manifest
`6c63b5e2…7278f`.

### Model wording

`bench/aggregate_consume.py` now calls the one-sweep K HBM term an
optimistic lower bound (actual traffic is higher when bucket occupancy does
not align); `solution/candidate_scores.py` states Jaccard 0.5622 at 1,024
rows / 0.5452 at 64 rows. `rg -n "upper bound|~0.60|0.60 mean Jaccard" bench
solution docs` has no model-wording hits (the unrelated `docs/gap0.md`
work-reduction sentence is not this model).

### Task hash note

The round-11 GPU records were measured on task hash
`9809affc081040cd175bdc8285a77baa788335aebdd55f5ac63acfd1c74fe0f7`. The
round-12 edits to hash-covered files are limited to the stdlib preflight
table and policy import (`bench/benchmark.py`), the env helper/dispatch table
(`bench/adapter.py`), and a docstring wording change
(`solution/candidate_scores.py`); no timed-path arithmetic changed. The
current task hash is
`f115a37d2ca1365169fdcae517a2905d18d40c818f595a24cea95626b6be2238`. No
GPU run was needed or performed in round 12; the records above remain the
original measured artifacts.

### Round-12 final verification

```text
correctness 22/22; contract 9/9; index 36/36; window 36/36;
dispatch policy 8/8; block-major 70/70; L2 19/19; workloads 15/15;
comparator 7/7; aggregate 38/38; result_schema 36/36; timed_path 41/41;
epilogue 16/16; aggregate_run 25/25; kernel_fold 16/16;
route audit 18/18; dispatch analysis 10/10; linter 87/87;
dry-run exit 0 + lint PASS.
```

`bench/results.jsonl` sha256
`b170975feaa186b7c64363b7ddbd10b8dc6d6ef4f89bd4ebf11f06c2b4e0b4d2`;
dispatch and window records lint clean with the new checks. All C500
records remain `non_deploy`; no C550 claim is made.
