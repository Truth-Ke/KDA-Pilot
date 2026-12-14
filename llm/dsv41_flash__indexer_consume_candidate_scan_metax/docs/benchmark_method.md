# Benchmark method — GAP-IDX-01 candidate-only consume score

Status: **CPU lane complete; formal C550 GPU lane BLOCKED; C500 NON-DEPLOY
functional smoke PASSED after the route/oracle correction (2026-12-14), and
the round-7 production-geometry performance run measured the best correct tail
at 1.5680 wall / 1.5695 event against the 2.0x target and the corrected
16-chunk aggregate wall
at 1.2458 against 1.5x. Round 9 implemented the tile-major CSR and measured the
full 7-trial ROW_TILE grid; the best tile-major tail is 0.1653 wall and the
16-chunk aggregate is 0.1483 wall (event 0.1478). The tile-major key makes the
q tile fit L2, but the kernel still issues 835.9 GB of logical q loads, so the
target-demand estimate rejects the one-dimensional design. The roofline-backed
NO-GO is recorded below; no C550 claim is made.** The
coordinator opened the shared C500 test host `10.201.6.8` / container
`kezengxiang_sglang` (8× MetaX C500 63 GiB, MACA 3.10.1.11, driver 2.15.9,
torch 2.10.0+metax3.10.1.3, mx-smi 3.100.0, triton 3.6.0+metax3.10.1.3,
deep_gemm 0.5.0+maca3.10.1.1). Every record from that host carries
`evidence_class = "non_deploy"`, `gpu_arch = "C500"`, and `gate_status` at most
`PARTIAL`; it is a harness smoke, **never** C550 Gate 1 evidence or a promotion
basis. The C550 deployment container 49477 remains stopped.

Any timing row must carry `measurement_status = gpu_measured` plus the
provenance below; a row without it is invalid.

## Baseline and candidate

| item | value |
|---|---|
| baseline kind | **binary/API** (no checkable source): the deployed `deep_gemm.int8_mqa_logits` via `flat_index_logits_tiles` |
| baseline package | C550 target: `deep_gemm 0.6.0+maca3.10.0.4.dsv41torch2.10` (container 49477, stopped); C500 test host: `deep_gemm 0.5.0+maca3.10.1.1torch2.10` — **a different wheel; not interchangeable** |
| baseline signature | `int8_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, backend='maca_c', schedule_meta=None)` — no `max_seqlen_k` |
| pinned C500 route | `DG_MQA_POLICY_DEBUG=1`: H32/SKV=131072 → `route=resident_kv256 block_kv=256`; H32/SKV=4096 → `route=merged block_kv=128`. The resident body is the shared kv384 K16 body; its epilogue is the packed TF32 fold, not the dense Standard contract |
| baseline tiling | deployed score budget `512 << 20` bytes; `rows = 1024` per tile at `lc = 131,072` |
| candidate | task-local mcTriton int8 scorer (`solution/candidate_scores.py`), score-only, candidate/block order output |
| candidate route | mcTriton (Reduction) unless the coordinator classifies the fused op as a GEMM, in which case MCTlassEx then MCTlass Base per `llm/docs/metax_kernel_optimization_rules.md` |
| output policy | the candidate writes into a preallocated `[rows, 8n]` fp32 buffer with no allocation in the timed path; the deployed API returns its own full-width output, so the baseline closure copies it into the preallocated baseline buffer. That allocation+copy is part of the baseline call and is reported as an allocation/copy cost; it is not hidden. The fallback **correctness** arm runs the deployed call into a preallocated scratch and gathers the candidate columns; the fallback **timed** arm runs only the deployed call, matching production. The candidate block schedule is built once per case and its measured cost is added to the candidate median |
| wrapper symmetry | both sides are **bound once per case** in `make_case`: `_bind_deployed` imports the wheel, inspects `max_seqlen_k` once, and fixes kwargs; `make_candidate_launcher` validates once and returns a zero-argument kernel closure. `call_baseline`/`call_candidate` only invoke those closures; `bench/test_timed_path.py` enforces statically that the timed bodies contain no import, `inspect`, validation, or grid construction. A Python-dispatch-heavy candidate that wins on event but loses on wall is reported as such |

## Deployed window and width contract

`bench/adapter.py` mirrors the deployed `flat_index_logits_tiles` call
(MX `python/sglang/kernels/ops/attention/dsv4/index_logits.py:152-160,218-243`):

- **Per-row varlen window**: `starts` is an int32 `[rows]` vector (all zero for
  the single-request `long1` case) and `ends = lens` per row. The deployed
  caller passes `starts[tile]` and `starts[tile] + lengths[tile]`, never a
  scalar.
- **Score width**: `ceil_align(max(lens), 64)`
  (`FLAT_LOGITS_WIDTH_ALIGN = 64`); `k_payload`, `k_scale`, and the baseline
  output are built at that width. The 64-column alignment covers the
  block-wise reads past a row's end.
- **`max_seqlen_k`**: passed as `width` only when the installed DeepGEMM
  exposes the parameter (mirrors `_max_seqlen_k_kwargs`); the live 0.6.0 wheel
  has no `max_seqlen_k`, so the adapter omits it there.
- **Output shape**: the returned tensor must be 2-D with
  `shape[0] == rows` and `shape[1] >= width`; the baseline closure slices
  `output[:, :width]`. A narrower result raises with both shapes instead of a
  silent `copy_` error. The C500 wheel returns exactly `(rows, width)`; the
  `>=` rule covers a wheel that pads the compact width.

The stdlib dry-run records an `adapter_window_contract` block for all 13
workloads (`window_vectors`, aligned width, per-row lengths), so the window
logic is exercised without torch.

## Timing policy (MACA)

- **Wall latency judges the standalone operator call cost; event latency
  explains the kernel change.** The two families are reported separately and
  never merged.
- One common inner-iteration count for both sides, chosen so the faster side
  still has a sufficient window; alternate A/B order per trial.
- Report median, mean, std, min, p10, p90 and keep raw per-row event/wall
  samples.
- JIT compile, autotune, and warmup are recorded separately from steady-state
  latency; formal rows exclude JIT.
- MACA exposes **no hardware counters**. The roofline uses `torch.profiler`
  per-kernel device time, `mcTracer` (`-t api,stream`) where useful, and a
  measured copy bandwidth. Unavailable metrics are reported as
  **"not measured"**, never invented.
- The selected card must be idle before and after a run; record the physical
  id, PCI bus id, UUID, and `mx-smi --show-process` state.

## Measured record schema and identity probes

`bench/result_schema.py` is the only writer of measured JSONL. It is
stdlib-only so the dry-run, the linter, and the tests share one schema:

| event | payload |
|---|---|
| `provenance` | common fields + `run_id`, `task_code_sha256`, `physical_gpu_id`, `pci_bus_id`, `gpu_uuid`, `idle_before`, `device_smi_before`, `settings`, `versions`, `gpu_arch`, `evidence_class`; **no timing** |
| `result` | common fields + the identity block + `id`, `status`, `production`, `headline`, `fallback`, both event `Stats` (`baseline`/`candidate`) **and both wall `Stats` (`baseline_wall`/`candidate_wall`)**, raw event/wall samples, `speedup`, `wall_speedup`, `correctness_rows`, `correctness_policy`, `schedule_us`/`schedule_median_us`, `candidate_kernel_median_us`, `candidate_effective_median_us`, `candidate_effective_wall_us`, `candidate_fill_us`, `candidate_bm`/`candidate_bn`/`candidate_schedule`/`candidate_row_tile`/`candidate_dot_m`/`candidate_entries`/`candidate_segments`/`candidate_bucket_shift`/`candidate_n_tiles`/`candidate_k_window_bytes`/`candidate_bn_k_bytes`/`candidate_bucket_k_bytes`/`candidate_permute_bytes`/`candidate_width`/`candidate_dispatch_path`/`candidate_dispatch_min_lc`/`candidate_hard_eligible`, `rows`; a `PASSED` row must carry both sides and positive event/wall speedups, and a fallback row may not be headline. `speedup = baseline.median_us / candidate_effective_median_us` and `wall_speedup = baseline_wall.median_us / candidate_effective_wall_us`, where the effective values add `schedule_median_us` to the kernel/wall sample; a fallback row's schedule and fill costs are zero. The block-major closure prefills `OUT` with `-inf` inside the timed call, so `candidate_fill_us` is diagnostic and is **not** added a second time |
| `summary` | common fields + identity + `idle_before`/`idle_after` + `headline` + `passed`/`total` + `eligible_passed` + `workload_count`/`workloads_total`/`selected_workload_ids` + `workloads_path`/`workloads_sha256` + `skipped_composite`. `gate_status = PASS` requires deployment-class evidence, `passed == total == workload_count == workloads_total`, the selected ids equal to the 12 frozen non-composite ids, `headline_workloads >= 1`, a positive geomean, no skipped composite row, and a workload hash matching the readable `workloads_path`; otherwise PARTIAL. A full 13-row single-call suite is therefore always PARTIAL (the composite is skipped); a deploy PASS needs a full 12-row non-composite file plus the separate aggregate record |
| `aggregate` | common fields + identity + `idle_after` + per-chunk rows + event and wall aggregate speedups + `target` + `meets_target` (wall vs target) + `work_model` (including `block_major_traffic` or `window_traffic` and the 8 MiB `l2_bytes`) + `plan` |

Common fields are `measurement_status`, `gate_status`, task, host, command, and
`versions`. Measured `versions` carries python, torch, torch_cuda, triton,
deep_gemm, MACA, kernel driver, mx-smi, and `task_code_sha256`; the C500 host
reports MACA 3.10.1.11 / driver 2.15.9 / mx-smi 3.100.0.

Identity is read from the machine, never synthesized:

- `mx-smi -L` is parsed **block-wise** (`GPU#0 MXC500 0000:08:00.0 Available
  (UUID: GPU-…)` starts a block; indented lines/table rows belong to it).
  `bench/result_schema.pci_bus_id_from_listing` and `uuid_from_listing` return
  exactly one match for the assigned physical id; a missing or ambiguous value
  is a `ValueError`.
- The torch device property on this MACA build returns the UUID **without**
  the `GPU-` prefix; the writer accepts it only when it matches
  `^GPU-[0-9a-fA-F-]+$` and otherwise falls back to the `mx-smi -L` UUID.
- A failed PCI or UUID probe writes a `blocked` record and exits 2 **before**
  any timing or tensor allocation.
- `evidence_class` is `deploy` only on a C550 host (or an explicit
  `KDA_EVIDENCE_CLASS`); C500 maps to `non_deploy` and unknown hosts to
  `unknown`. The linter rejects C500-as-`deploy`, and any
  `non_deploy`/`unknown` record with `gate_status = PASS`.

Every queue/JSON payload is filtered through `result_schema.public_workload`,
which drops every `_`-prefixed key (including the adapter's
`_generated_case` tensors) and keeps only JSON-safe workload fields. The
isolated runner reads the result queue **before** joining the worker and
terminates it on `queue.Empty`, so a large or unserializable payload cannot
deadlock the parent.

## Candidate schedules (rounds 8–10)

The adapter selects the candidate traversal with `KDA_CANDIDATE_SCHEDULE`:

- `per_row` (default) uses `KDA_CANDIDATE_SORTED` (`0` default, `1` stable
  sorted blocks), `KDA_CANDIDATE_BM` (4), and `KDA_CANDIDATE_BN` (256). The
  identity schedule is the measured best correct configuration: original block
  order, no sort and no slot scatter, so each row writes its candidate columns
  contiguously. The identity `SIDX` tensor is a harness convenience
  (`rows*n_blocks*4` bytes, 8 MiB at the 1,024-row tail and 68 MiB at an
  8,368-row chunk); it is allocated once outside the timed path and the
  recorded schedule cost is zero. Production needs no such tensor because
  `slot == rank`.
- `block_major` builds the row-tiled **tile-major** CSR and uses
  `KDA_CANDIDATE_ROW_TILE` (512/1024/2048) and `KDA_CANDIDATE_DOT_M` (16).
  `blocks[row, col]` holds a **KV block id** (0 .. lc/8-1), not a candidate
  column index. A dense `(n_blocks, n_tiles)` table is therefore not the key
  space: `n_blocks` is the number of candidate columns (2,048), while the KV
  block id ranges to 16,384. The builder enumerates valid `(row, block-column)`
  pairs, stable-sorts `key = tile_idx * key_bound + block` with
  `key_bound = max(block)+1`, and emits a
  **compressed active-key CSR**: `seg_block[p]`/`seg_tile[p]` identify segment
  `p`, `offsets[p] .. offsets[p+1]` bound its entries, and `entry_row`/
  `entry_col` scatter each result back to its original candidate slot. The
  tile-major key makes every block for one row tile adjacent, so the
  `ROW_TILE*32*128` q tile (2 MiB at 512, 4 MiB at 1024, 8 MiB at 2048) can
  stay in the 8 MiB L2. The literal `offsets[n_blocks*n_tiles+1]` shape in the
  round contract assumed block ids were column indices; it is impossible for
  this data and would allocate 16,384 x n_tiles segments. The compressed CSR
  preserves the tile-major grouping with `n_segments + 1` offsets and a
  `(n_segments,)` grid.
- The block-major timed closure prefills `OUT` with `-inf`, then launches one
  program per active segment. The K tile `[DOT_M=16, D]` is loaded once outside
  the entry loop; each entry loads q/W/lens, computes the exact pinned fold,
  applies the K scale, and stores to `int64(row)*width + col*BLOCK + off`.
  `schedule_median_us` is the CSR build; the fill is inside the kernel sample
  and `candidate_fill_us` is diagnostic only.
- `window` (round 10) implements the two-dimensional q/K tile. Each row is
  stable-sorted by `block >> KDA_CANDIDATE_BUCKET_SHIFT` (default 8: a 256-KV
  block, 2,048-position, 256 KiB K window; padding sorts last), producing
  `sorted_blocks` and `rank_of_col`. The kernel is the per-row kernel with
  `KDA_CANDIDATE_BM`/`KDA_CANDIDATE_BN`/`KDA_CANDIDATE_WARPS`; q is loaded
  once per row per BN window, and the tile-major launch order makes every row
  process its bucket-rank window `j` before `j+1`. Cross-row K reuse is exact
  only when every row's bucket occupancy aligns; independent synthetic block
  tables align partially (CPU diagnostic: 0/64 exact windows, mean pairwise
  Jaccard ~0.56, 1.95 buckets per row-window, 5.6 distinct buckets in the
  window union). The 32 KiB BN K tile (`bn*128` bytes, 32 blocks at BN=256)
  is distinct from the 256 KiB bucket (`bucket_blocks*8*128`).
  The kernel writes traversal-rank-contiguous output and a separate
  `_permute_candidate` gather copies each block column's eight scores to
  candidate order. `schedule_median_us` is the bucket sort plus the
  `argsort` inverse (two 2M-element sorts); the permutation runs inside the
  timed closure. `KDA_CANDIDATE_STAGES>1` uses `tl.range(num_stages=...)`;
  BN=256 needs 96 KiB of shared memory at two stages and fails the 64 KiB
  hardware limit, so the measured window design uses one stage.

The traffic model is derived from the schedule because MACA exposes no
hardware counters. `q_bytes_total`/`q_logical_bytes_total = entries * 32 * 128`
are **logical issued q load bytes**, not HBM traffic. The separate modeled HBM
q term is `q_table_bytes = rows*32*128` when the `q_tile_bytes =
ROW_TILE*32*128` tile fits L2 (`q_table_once`); otherwise it is
`q_table_bytes * n_tiles` (`q_table_per_tile`). `k_bytes_total = segments*8*128`
and `k_unique_bytes = k_columns*128`; `store_bytes_total = entries*8*4`.
The window model records `q_logical_bytes_total = rows*n_tiles*4096` (q once
per row per window), `q_table_bytes = rows*4096`, `bn_k_bytes = bn*128` (the BN K
tile), `bucket_k_bytes = bucket_blocks*8*128` (the bucket; 32 KiB vs
256 KiB at BN=256/shift=8), `k_logical_bytes_total = entries*8*128`,
`k_hbm_modeled_bytes` as an optimistic lower bound of one sweep of the
bucket regions (actual traffic is higher when bucket occupancy does not
align),
`permute_bytes_total = 2*rows*width*4`, and the sorted-store bytes. The model
makes the design tradeoff explicit: per-row order reuses q and streams the
candidate K logical load volume once per row, block-major reuses K but issues
a q row load per entry even when that q row is an L2 hit, and the window
design reuses q per window and the K bucket across rows but pays two sorts
plus a permutation pass. Measured at production chunk geometry, the two
per-row sorts grow to ~10.3 ms per 8,368-row chunk, so the 16-chunk window
aggregate is 0.6931 wall even though the 1,024-row tail is 1.19; the window
design is rejected end to end.

`scripts/dispatch_analysis.py` reads a measured aggregate record and reports
each chunk's measured speedup, the oracle `min(baseline, candidate)` bound,
and `lc >= T` dispatch thresholds. It is an analysis of already-measured
chunk medians, not a new benchmark run; wall latency is the judging metric.

## Performance dispatch

`KDA_CANDIDATE_MIN_LC` (default 70,000) is a host-side performance policy on
top of the hard `candidate_eligible` guard. The decision uses only the scalar
`lc_max` (no host sync): `candidate` requires the hard guard, `lc_max >=
min_lc`, and no plan fallback; otherwise the path is `fallback_dispatch`
(legal request below the threshold), `fallback_ineligible` (hard guard), or
`fallback_plan` (caller exclusion). The adapter records
`candidate_dispatch_path`, `candidate_dispatch_min_lc`, and
`candidate_hard_eligible`; a dispatch fallback increments both the fallback
and `dispatch_fallback` counters, and the correctness comparator still checks
the deployed/gather output. Default 70,000 is the measured wall-parity
threshold (75,312) rounded down; the C500 aggregate still misses 1.5 after
dispatch, so the policy is a truthful regression guard, not a promotion.

An aggregate plan for a dispatch run marks `fallback=True` for chunks below
the threshold; the aggregate work model derives eligible chunks/rows/work
from that plan rather than the hard-gate table, and the linter requires the
plan, work model, and chunk flags to agree.

## Frozen workloads

Source of truth: `bench/workloads.json`, derived from the M grid in
`docs/gap0.md` section 7 (13 unique rows: headline production, aggregate,
fallback controls, boundary rows, edge rows, and the conditional 2 GiB-budget
row).

Frozen workload sha256: `38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31`

Validation:

```bash
python3 -I bench/validate_workloads.py --self-test
```

The validator checks the id set, schema, gate arithmetic, fallback/headline
consistency, and the frozen hash, then applies deliberate mutations and
requires every one to be rejected. Changing any row invalidates the freeze:
delete old results and remeasure both sides.

## Tolerances (provisional until the GPU envelope is frozen)

| layer | rule |
|---|---|
| per-head dot | int8 x int8 -> int32, exact (K = 128 is overflow-free) |
| candidate vs model | target bitwise at candidate columns |
| candidate vs deployed baseline | the candidate implements the pinned resident fold with exact `tl.fma` chains, the model-order sequential add association, TF32 truncation, and the header's head grouping; a split-tree extractor removes the per-head reduction. The comparison remains the documented envelope (invalid cells exactly `-inf`, no NaN, valid-cell `max_abs`/`max_rel`, and the sorted finite score multiset per row); bitwise is not claimed. On C500 the frozen `0.15 / 1e-3` envelope passes with `max_abs` 0.0625 (64-row edge) and 0.125 (1,024-row tail, 256-row sample) |
| masking | every invalid candidate column exactly `-inf`, no NaN; a finite value at an invalid column fails |
| fallback rows | candidate not dispatched; the deployed path runs and the candidate columns are gathered for a bit-identical comparison (poisoned buffers) |
| current `atol`/`rtol` | `0.15` / `1e-3` in the workload file are provisional; they are re-frozen only after `E_baseline_oracle` is measured against the deployed operator |
| correctness sample | `--correctness-rows N` bounds the CPU comparator; timing still covers all rows. The default is 0 = all rows. With `--correctness-stratified`, the sample is the first N/2 and last N/2 rows (the longest-`lc` rows are included); otherwise it is a prefix. The aggregate driver uses 256 stratified rows because a full 8,368-row comparison is ~137M cells per trial. The result carries `correctness_rows`/`correctness_policy`; the aggregate record declares both |

The deployed int8 epilogue (int32 dot, integer ReLU, fp32 weighted head sum in
four contiguous quads, TF32 cross-quad reduction, K scale after the head sum)
is modeled by `bench/correctness.py`; the deployed operator remains the
authority. The intra-quad pair order and the sequential cross-quad order are
**assumptions** pending the Gate 1 `E_baseline_oracle` measurement; they are
recorded in `docs/codex_semantics_review.md`.

### Pinned route and epilogue contracts (NON-DEPLOY C500, 2026-12-14)

The round-4 reading ("the wheel's epilogue differs from the planned model")
was superseded by the coordinator's skeptical re-check. Pinning the route with
`DG_MQA_POLICY_DEBUG=1` and reading the installed headers gives:

| shape | route | epilogue |
|---|---|---|
| H32 / SKV 131,072 | `resident_kv256 block_kv=256` (shared kv384 K16 body) | packed TF32 fold: p0/p1 4-head FMA chains, TF32 **truncation**, eight partials in one fp32 MMA accumulation |
| H32 / SKV 4,096 | `merged block_kv=128` (dense KV128) | Standard: sequential 8-head FMA chain per lane quad, TF32 **truncation**, four partials summed in fp32 |

`bench/epilogue_contracts.py` and `bench/correctness.py` implement both; the
pre-pin contiguous-quad/RNE model is retained only as a wrong-contract
contrast. `scripts/epilogue_probe.py` validates against the installed baseline:

| model | max abs vs baseline |
|---|---:|
| resident fold (pinned, probe v5) | **0.0078125** |
| dense Standard (pinned, SKV=4096 control) | **6.103515625e-05** |
| dense model on resident cells (wrong route) | 83.25 |
| legacy contiguous/RNE | 112.375 |

The earlier `0.015625` / `0.00390625` values came from the brute-force search
and the v3 probe; the v4 run recorded `0.0` on its probe data. The committed
v5 artifact (`runs/c500_smoke/idx01_c500_epilogue_v5.json`) is the authority
for the table above; it reruns the comparison with the round-6 probe code that
adds the fold-order control.

The probe also adds a **fold-order control** with weights spanning
`1e-9 .. 1e6` and an alternating sign pattern. The installed baseline matches
the sequential eight-add fold (max abs 512) better than the pairwise or
grouped `(p0 + p1)` orders (both 2,048), so the model, contract, and kernel use
the sequential order.

The candidate kernel (`solution/candidate_scores.py`) implements the pinned
resident fold with exact `tl.fma` chains, two separate sequential adds per
quad, and a reshape/split head extractor (no per-head `tl.sum`). The frozen
`0.15 / 1e-3` envelope passes on two eligible C500 rows (max abs 0.0625 and
0.125, zero tolerance/multiset failures). The best correct per-row tail is
**1.5680 wall / 1.5695 event** (7 trials, BN=256/BM=4, original order); the
optional tile-major CSR is correct but only **0.1653 wall** (best ROW_TILE
512) because each entry still issues a 4 KiB q load. These are
functional/performance NON-DEPLOY numbers, not a C550 A/B claim. The tolerance remains provisional for the C550 deployment
wheel, where `E_baseline_oracle` must be repeated.

## Workload contract and re-freeze protocol

`bench/workloads.json` freezes the shape/dtype/stride/scalar contract for all
13 rows (including `blocks`/`lens` dtypes and `weights`/`k_scale`/`lens`
strides). The per-id values (`rows`, `lc_min`, `lc_max`, `n_blocks`,
`candidate_width`, fallback/headline flags, `reduction`) are pinned in
`bench/validate_workloads.py` independent of the file hash.

`atol`/`rtol` are **provisional** until Gate 1 measures `E_baseline_oracle`.
When the envelope is frozen:

```bash
# 1. update atol/rtol in bench/workloads.json only
# 2. validate the schema and rewrite the single frozen hash line
python3 -I bench/validate_workloads.py --refreeze
# 3. delete old results and remeasure both sides
```

`--refreeze` refuses unless the schema and the per-id table validate, rewrites
only the `Frozen workload sha256:` line in this document, and prints the old
and new hashes. The current freeze after the round-2 contract extension is
`38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31` (previous:
`9bef79663025e849ee04f85650ce252ee3211f1a1729c46dce2a5807c952d471`).

The `chunk_aggregate_8k` row is a **composite** row: the single-call harness
must run its per-chunk rows through `aggregate_consume.py --run` and aggregate
outside the harness. The dry-run records it as `aggregate: true`; a full-suite
single-call run skips it with a recorded `skipped_composite` list, and an
explicit `--only` on it exits before allocation with a clear message rather
than silently measuring one 131,072-row call.

## Aggregate driver (8,368-token chunks)

```bash
python3 -I bench/aggregate_consume.py --self-test
python3 -I bench/aggregate_consume.py --operator-speedup 2.0
python3 -I bench/aggregate_consume.py --plan /tmp/plan.json
KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=7 REMOTE_GPU_ID=7 \
  CUDA_VISIBLE_DEVICES=7 MACA_VISIBLE_DEVICES=7 \
  python3 -I bench/aggregate_consume.py --plan /tmp/plan.json --run \
  --out /tmp/aggregate.jsonl --correctness-rows 256
```

The driver splits the 131,072-row ramp into 8,368-row chunks (the last chunk
is partial), applies the request-level gate per chunk (13 of 16 chunks are
eligible; the first three keep the full-width score), and reports the
full-width work `Σ rows×lc_row`, the candidate work, the aggregate work
reduction (4.1876 in the model), the work-weighted aggregate speedup at a
given per-call `S`, and the minimum `S` for the 1.5x aggregate gate (1.5291).

`--plan PATH` writes the 16 production-geometry workloads
(`chunk_workloads`: 15×8,368 + 5,552 rows, `lc_min = start+1`,
`lc_max = end`, `n_blocks·8 = candidate_width`, `n_blocks` capped at 2,048).
`--run` executes each chunk through a fresh
`bench/benchmark.py --only <chunk> --correctness-rows N` subprocess, so the
device gate, idle checks, correctness gate, timing policy, and record schema
are exactly the single-call harness. It requires every chunk to pass; it
refuses to aggregate chunks whose `physical_gpu_id`, `pci_bus_id`, `gpu_uuid`,
`task_code_sha256`, `host`, or `hostname` differ (each chunk's own `run_id` is
recorded, not compared — every subprocess mints a fresh one), then writes one
`event="aggregate"` record with the summed-median event speedup and the
summed-median wall speedup. `plan.production` is geometry-derived: 16
chunks and 131,072 rows. `plan.hard_gate_plan` records the 13-eligible /
105,968-row hard-gate plan, and `plan.dispatch_min_lc` records the policy
threshold shared by every chunk. A plan that is not the 16-chunk geometry is
`production=false` and stays `PARTIAL`. `--reaggregate <chunks-dir>` rebuilds
the aggregate metadata from existing per-chunk JSONLs without re-measuring
timings or changing run ids, for linter/metadata-only changes. Only
deploy+production evidence can emit `PASS` (meets) or `NO-GO` (misses); a
non-deploy or non-production aggregate is always `PARTIAL`, even when it
misses the target. **Wall is the judging metric** (plan AC-9), so
`meets_target`/`gate_status` use wall; event is explanatory. A run whose chunks
fail correctness exits nonzero and writes no aggregate timing row — no
skipping and no synthetic fill.

### Measured aggregate result (C500 NON-DEPLOY)

The round-6 aggregate (event 0.6952 / wall 0.6960) is **superseded** by BS-17:
its fallback candidate closure ran the correctness-only gather, so the three
ineligible chunks were charged 19.2/30.6/35.1 ms instead of their deployed
times. The round-7 run uses the split correctness/timed closures and the best
correct candidate configuration (original slot order, BN=256/BM=4), 7 trials
per chunk and 256 stratified correctness rows. Its corrected result is
recorded in `docs/results.md` and the aggregate evidence directory; the old
record remains historical non-deploy evidence only.

The corrected round-7 aggregate completed all 16 chunks on C500 GPU 5 with 7
trials per chunk, the first-128/last-128 stratified correctness sample, and
the six identity keys matching: event **1.2459**, wall **1.2458**,
`meets_target=false`, `gate_status=PARTIAL` (non-deploy), 13 eligible chunks,
105,968 eligible rows, work reduction 4.1876, and required per-call operator
speedup 1.5291. The fallback chunks measure ~1.00 (candidate deployed-only
times 2,615.8/4,817.4/9,054.7 us vs baseline 2,590.2/4,844.5/9,114.1 us).
The eligible-only event speedup is 1.2620. The record is
`runs/c500_smoke/aggregate_r7_orig/idx01_r7_aggregate_orig.jsonl` sha256
`691523fbd91c560b9d508013e168455f582b95236f0f4636954e5f75b951b88e`; the log,
plan, 16 per-chunk records, and a `SHA256SUMS` manifest are in the same
directory.

The committed roofline artifact (`runs/c500_smoke/roofline_r7/`, `no_go=true`)
measures a 1 GiB copy at 787.5 us (1,363.6 GB/s read+write), stable schedule
construction at 370.7 us (one-shot 377.3 us), K-load-only 1,213.6 us, best
full kernel 2,501.4 us, and `torch.profiler` `_candidate_kernel` 7,472.1 us
over 3 calls (2,490.7 us/call). The earlier 2 GiB copy screen measured
1,436.3 GB/s. MACA has no hardware counters; these are measured copy,
load-only, and profiler device times.

The round-9 roofline artifact (`runs/c500_smoke/roofline_r9/`) repeats the
copy/load-only/profiler measurements on the tile-major code and adds the
tile-major kernel plus its modeled traffic. It asserts `REMOTE_GPU_ID`
against the single visible device before timing and records run id, task code
hash, physical GPU id, PCI bus id, UUID, hostname, idle state before/after,
command, and python/torch/torch_cuda/triton/deep_gemm/MACA/driver/mx-smi
versions. The tile-major section reports logical q load bytes, q tile/table
bytes, L2 fits, modeled HBM q, `segments*8*128` K bytes, and the 8 MiB L2
comparison; the q/K counts are modeled from the schedule because MACA exposes
no counters, while copy and profiler times are measured. Measured values:
copy 789.2 us (1,360.5 GB/s), stable sort 403.7 us, CSR build 2,211.8 us,
K-load-only 1,213.1 us, best per-row kernel 2,499.2 us (1.5875), tile-major
kernel 22,670.3 us (effective 24,882.2, 0.1595), `_block_major_kernel`
22,543.8 us/call; q tile 2 MiB and q table 4 MiB fit the 8 MiB L2, unique K
16 MiB does not, and the modeled HBM q term is the 4 MiB q table. The
committed artifact is `runs/c500_smoke/roofline_r9/idx01_r9_roofline.json`,
sha256 `a5a064fd95bc0eaac74ee5baa121c7b0add695c8d824e6f73127c8094896d101`,
with `no_go=true`.


The candidate is not faster at production chunk geometry: the per-chunk
speedup crosses 1.0 only around `lc >= 92k`, and the 8,368-row eligible chunks
take about 18.5–20.0 ms each in the best configuration. The measured
K-load-only kernel takes 1.22–1.35 ms for the tail's 2.15 GB payload with
L2 reuse (it is not a pure HBM floor); the measured copy bandwidth is
~1.44 TB/s and the exact fold adds ~0.96–1.15 ms.
The deployed baseline tiles many query rows over one KV tile and reuses K; the
candidate reloads candidate positions per row. The sorted-block/BM grouping
does not create cross-row reuse on the synthetic independent per-row block
tables, so the 4.19x work reduction is largely offset by K traffic. The best
correct tail is 1.5695x against the 2.0x target; the performance verdict is
NO-GO. A block-major sparse schedule is the next design, and it needs
production block tables to evaluate realistic cross-row overlap. The formal
C550 A/B remains blocked.

## Fallback dispatch counter

`bench/adapter.py` counts candidate dispatches and resets the counts per case.
`compare_outputs` fails an eligible row with zero eligible calls or any
fallback call, and a fallback row with zero fallback calls or any eligible
call, so a silently skipped or mis-dispatched launch is rejected. The fallback
path is split into two closures: the **correctness** closure runs the deployed
call and then gathers its candidate columns into the candidate buffer (a
comparator mapping, not production work); the **timed** closure runs only the
deployed call, matching the production fallback. The benchmark uses the
correctness closure for the initial verdict, resets the dispatch counters, then
uses the timed closure for warmup, calibration, and both timed sides. The
fallback row is excluded from the headline geomean (`fallback: true` rows
cannot be headline), and its timed candidate is the deployed call.

## Bench assets (resolved)

The official MetaX assets are resolved from the main KDA-Pilot repository
commit `9d37021` and copied into this task. The **source** hash is the
upstream file at `9d37021`; the **local copy** hash is the committed task
file (the benchmark copy also contains the stdlib preflight):

| task file | source | source sha256 | local copy sha256 |
|---|---|---|---|
| `bench/benchmark.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/standalone_metax_benchmark_template.py` | `887c31e6276f68a1e3af45a97959aadeb84ed0e9172fad959a986cc2278976c4` | `c241958fa585650e1580ddccf71b0bcf45bec73fbb624c70569d0b7dc775d7e5` |
| `bench/metax_gate.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/metax_gate.py` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` |
| `bench/metax_bench_common/README.md` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/README.md` | `61c963bbcdbb41db5ab88f4249dfa9ad0da205c4535ebd9d10d1eea2cfe002c0` | `61c963bbcdbb41db5ab88f4249dfa9ad0da205c4535ebd9d10d1eea2cfe002c0` |
| `bench/metax_bench_common/metax_gate.py` | same as `bench/metax_gate.py` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` | `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc` |
| `bench/metax_bench_common/summarize_results.py` | `/home/tk/work_new/data/KDA-Pilot/llm/docs/metax_bench_common/summarize_results.py` | `6fdb10952b183d68c246cb90a06831076f8b3ffe72f890e83232dbad1a90a9cc` | `6fdb10952b183d68c246cb90a06831076f8b3ffe72f890e83232dbad1a90a9cc` |

Gate 1 promotion additionally requires **production block tables** from the
coordinator capture; the adapter's synthetic tables (random with replacement
plus the newest block) are a scaffold-only deviation and cannot be promoted.

`platforms/metax.py` remains a main-worktree untracked file
(`/home/tk/work_new/data/KDA-Pilot/platforms/metax.py`, sha256
`293c71a6f5201206c90f00824364a427a492703aae51789affabc08de03511c9`) used only
for container environment setup; it is not copied because the runner does not
import it. The NVIDIA template is not substituted.

**Formal C550 GPU timing remains blocked** by the stopped deployment container
and the missing physical C550 slot, 128K `long1` trace/counter, operator
category decision, and production block tables. The C500 test host is a
separate, NON-DEPLOY harness environment; its records cannot satisfy those
missing items. `scripts/run_gpu7.sh` is a manual environment fallback from the
earlier single-GPU probe, not a replacement for the official platform probe.

Gate 1 also still needs a viable performance design: BS-17 is fixed and the
corrected production-geometry aggregate is 1.2458 wall, but the best correct
tail is 1.5680 wall, so the 2.0x/1.5x A/B gate is not met. Round 8 implemented
and measured the block-major sparse schedule (BS-18): it reuses K but reloads
q per entry (8.0 GiB modeled q traffic vs 32 MiB K on the 1,024-row tail), and
its 23.5 ms kernel is ~6x the deployed call. One-dimensional block-major is
rejected; a two-dimensional q/K tile with sparse membership (or production
block tables) is a new design. The C500 number is NON-DEPLOY evidence only.

## Commands (CPU-only, current phase)

```bash
python3 -I bench/correctness.py
python3 -I bench/test_contract.py
python3 -I bench/test_candidate_index.py
python3 -I bench/l2_working_set.py --self-test
python3 -I bench/validate_workloads.py --self-test
python3 -I bench/compare_selected.py --self-test
python3 -I bench/aggregate_consume.py --self-test
python3 -I bench/test_result_schema.py
python3 -I bench/test_timed_path.py
python3 -I scripts/candidate_route_audit.py --self-test
python3 -I scripts/candidate_route_audit.py --path solution
python3 -I bench/benchmark.py --dry-run --out bench/results.jsonl
python3 -I scripts/check_results.py --self-test
python3 -I scripts/check_results.py bench/results.jsonl
```

Measured invocation (identity contract above; `KDA_EVIDENCE_CLASS` defaults
from the GPU name):

```bash
python3 -I bench/benchmark.py --workloads bench/workloads.json \
  --only chunk_late_ramp_m1024 --out runs/<run>.jsonl
python3 -I bench/benchmark.py --dry-run --out /tmp/dry.jsonl   # no torch import
python3 -I scripts/check_results.py runs/<run>.jsonl           # event schemas
```

On the C500 test host every record carries `evidence_class = "non_deploy"` and
`gpu_arch = "C500"`; the linter rejects a C500 record labelled `deploy` or a
non-deploy record with `gate_status = PASS`. No C500 row is Gate 1 evidence.

The dry-run executes in a stdlib-only preflight **before** any torch import:
it validates and hashes the workload file, builds the candidate/fallback
dispatch table from the same `dispatch_decision` policy as the measured
adapter (`KDA_CANDIDATE_MIN_LC`, default 70,000), and writes one JSONL
record with `measurement_status = cpu_only`, `gate_status = BLOCKED`, the named missing
item, versions (torch/triton marked not imported), and artifact hashes. It
contains no timing or speedup field. A non-dry-run invocation without
`KDA_GPU_SLOT_ASSIGNED=1` and `KDA_GPU_ID` writes a `blocked` record and exits
nonzero instead of producing timing rows.

The Gate 1 environment must export the same identity contract that
`bench/metax_gate.assert_device_identity()` enforces, and the stdlib preflight
checks it **before** importing torch:

```bash
export KDA_GPU_SLOT_ASSIGNED=1
export KDA_GPU_ID=<physical id>
export REMOTE_GPU_ID=<same id>
export CUDA_VISIBLE_DEVICES=<same id>
export MACA_VISIBLE_DEVICES=<same id, or unset>
```

Any mismatch (missing `REMOTE_GPU_ID`, a different id, an ambiguous visible
device, or an unexpected `MACA_VISIBLE_DEVICES`) writes a `blocked` record
naming the exact error and exits 2 before allocation.

All CPU commands are stdlib-only and run without a GPU, SGLang, or network
access.
