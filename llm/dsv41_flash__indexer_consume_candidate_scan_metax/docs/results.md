# Results and gate ledger — GAP-IDX-01 candidate-only consume score

Status: **CPU-only (2026-12-14). No GPU measurement has been taken.** This
file is the evidence ledger; it records gate status, the CPU dry-run, the
candidate/fallback dispatch table, and artifact hashes. It contains **no
timing and no speedup claim**.

## Gate ledger

| gate | status | evidence / missing item |
|---|---|---|
| Gate 0 — CPU source/formula audit | **PASS** | `docs/gap0.md`: deployed identity/call chain, golden formula, gate arithmetic, 128K trace protocol, frozen M grid, conditional GO |
| Gate 1 Step 0 — legal route probe | **PARTIAL** | mcTriton int8 `tl.dot` bit-exact on xcore1004, no `lds_trans` (`runs/gate1_step0/probe.json`); MCTlassEx/Base inventory on MACA 3.10.0.10 and the coordinator's operator-category decision are pending |
| Gate 0.5 — 128K single-request trace/counter | **BLOCKED** | coordinator GPU service window + `_SCORE_TILE_STATS` counter (owner `indexer_score_stream`); never 8x128K |
| Gate 1 — GPU correctness and standalone A/B | **BLOCKED** | coordinator GPU recovery, physical `KDA_GPU_ID`, 128K trace; bench assets resolved from the main repo `9d37021`; `docs/gate1_route_inventory.md` defines the route proof |
| Gate 2 — guarded workspace integration | **BLOCKED** | Gate 1 promotion + P1 candidate-ordered selection interface |
| Gate 3 — coordinator e2e | **BLOCKED** | Gate 2 exit + coordinator single-instance window; this task never controls the service |

Round `measurement_status`: `cpu_only`.

## CPU dry-run record

Command:

```bash
python3 -I bench/benchmark.py --dry-run --out bench/results.jsonl
```

The record (`bench/results.jsonl`, one JSONL line) has
`event = dry_run`, `measurement_status = cpu_only`, `gate_status = BLOCKED`,
`missing_item = "coordinator GPU recovery and physical slot; 128K long1
trace/counter"`, `workload_count = 13`, a validated workload hash, artifact
hashes, versions (torch/triton marked not imported), the dispatch table below,
and an `adapter_window_contract` block for all 13 workloads (per-row
`starts`/`ends` lengths, starts-all-zero, ends min/max, and the
`ceil_align(lc_max, 64)` width). It has no timing or speedup field.
`scripts/check_results.py` accepts it; the linter self-test passes 14/14.

A non-dry-run invocation without the assigned-slot environment writes a
`blocked` record and exits 2 before importing torch. The preflight enforces
the same identity contract as `metax_gate.assert_device_identity`:
`KDA_GPU_SLOT_ASSIGNED=1`, `KDA_GPU_ID`, `REMOTE_GPU_ID == KDA_GPU_ID`, a
single `CUDA_VISIBLE_DEVICES` token equal to the id, and
`MACA_VISIBLE_DEVICES` equal when set. Two negative invocations were recorded:

```text
KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=3 python3 -I bench/benchmark.py
  -> exit 2; blocked; missing_item names REMOTE_GPU_ID

KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=3 REMOTE_GPU_ID=3 CUDA_VISIBLE_DEVICES=3 \
  python3 -I bench/benchmark.py
  -> exit 2; blocked; "torch unavailable"
```

Both blocked records pass the result linter.

## Candidate/fallback dispatch table (from the dry-run)

| workload | candidate | fallback | aggregate | lc_max | n_blocks |
|---|:---:|:---:|:---:|---:|---:|
| tail_lc131k_m1024_b512m | yes | no | no | 131072 | 2048 |
| tail_lc131k_m4096_b2g | yes | no | no | 131072 | 2048 |
| chunk_late_ramp_m1024 | yes | no | no | 131072 | 2048 |
| chunk_first_elig_ramp_m1024 | yes | no | no | 33472 | 2048 |
| chunk_aggregate_8k | yes | no | **yes** | 131072 | 2048 |
| boundary_lc32768_m4096 | yes | no | no | 32768 | 2048 |
| boundary_below_lc32767 | no | yes | no | 32767 | 2048 |
| fallback_lc15360 | no | yes | no | 15360 | 1920 |
| fallback_8k_tail_lc8384 | no | yes | no | 8384 | 1048 |
| edge_m1_lc131k | yes | no | no | 131072 | 2048 |
| edge_short_rows_lc131k | yes | no | no | 131072 | 2048 |
| edge_partial_newest_block | yes | no | no | 131069 | 2048 |
| edge_padded_blocks | yes | no | no | 131072 | 2048 |

The gate is request-level on `lc_max`: every row of an eligible request takes
the candidate path and short rows are masked by `pos < lens`. The
`chunk_aggregate_8k` row is composite; the single-call harness must run its
per-chunk rows and aggregate outside it.

## Frozen inputs and artifact hashes (dry-run snapshot)

- Workloads: `bench/workloads.json`,
  sha256 `38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31`
  (previous freeze `9bef7966…d471`, extended with `blocks`/`lens` dtypes and
  `weights`/`k_scale`/`lens` strides).
- `bench/correctness.py`:
  `960301adab4b2f8bce28fc2ffa390d920e018f17d3ad99a55f6e5ba27b56e25f`
- `bench/adapter.py`:
  `fce9d2728efec942434fc98cf9f2032048c0b9f097c4bf99232ec3c36807ac89`
- `bench/candidate_index.py`:
  `688690bc9750542ddff92a9b6056bab9ffb7e79454f90b8a87338697c9d9112d`
- `bench/aggregate_consume.py`:
  `1adc4605a680b218eded8ed9b79ebe3da2385eee16bd2fb1aeda0d6868426b4e`
- `bench/compare_selected.py`:
  `5e413b0abf69de2f5c5e1d8367e57fd2f4f93f227f3ec7b0214a35eeb31a5c4c`
- `solution/contract.py`:
  `f0a62156ee261e2a5f692274ff1de5a1c45fdfb3a8d99b542cec80012edc6a96`
- `solution/candidate_scores.py`:
  `ea9e80b7258c46cfee3b2ffa9c46dfd37e3286eee273b6a53997f4df88c47215`
- `bench/benchmark.py` (template + preflight):
  `dc885a779e437677d800cb1ffc6aa4e9b9fa518df697ccf25efa5a01dadd9ac2`
- `docs/gap0.md`:
  `453ab58f7aa997be95acc62a51b0793e4e2c573b7a9b55cc1f9c097e9f0322bc`
- `bench/results.jsonl` (this dry-run record):
  `986f536ce3938833473df5b8158410722bdf5725917fe219e6ffc61f4649a823`

The candidate kernel is **not bitwise-aligned** with the modeled pair-FMA /
sequential TF32 epilogue because its `tl.sum` reduction uses compiler-chosen
trees. The comparison contract is the documented fallback in
`docs/benchmark_method.md`: exact `-inf` masking, no NaN, valid-cell
`max_abs`/`max_rel`, and the sorted finite candidate-view score multiset per
row. Bitwise is not claimed.

## Round 3 harness readiness

- **BS-1 fixed**: the adapter uses per-row int32 `starts=0`/`ends=lens`, the
  production width `ceil_align(lc_max, 64)`, passes `max_seqlen_k=width` only
  when the installed wheel exposes it, and raises on an unexpected output
  shape. The stdlib index module adds `window_vectors`/`align_up` with tests
  (index 14/14), and the dry-run's `adapter_window_contract` covers all 13
  workloads.
- **BS-2 fixed**: the preflight enforces the full `metax_gate` identity
  contract before importing torch; the two negative invocations above produce
  blocked records and exit 2.
- **QS-2**: the adapter counts eligible/fallback candidate dispatches and
  fails an eligible row with zero candidate calls or a fallback row with a
  candidate call.
- **QS-3**: `bench/aggregate_consume.py` models the 8,368-token chunks
  (16 chunks, 13 eligible, 105,968 eligible rows), the aggregate work
  reduction 4.1876, the aggregate speedup 1.9292 at `S=2`, and the required
  `S ≈ 1.5291` for the 1.5× gate; self-test 15/15.
- **QS-1/QS-4**: the asset table now separates source and local-copy hashes;
  the Gate 1 promotion prerequisite requires production block tables rather
  than the adapter's synthetic scaffold tables.
- `measurement_status` remains `cpu_only`; no GPU timing exists.

## Non-claims

- No `S_operator`, e2e delta, TFLOPS, bandwidth, or activation number is
  claimed in this file.
- No GPU identity is claimed for the current phase. The historical Gate 1
  Step-0 card identity is recorded in `docs/run_log.md`; the current slot is
  `BLOCKED: coordinator GPU slot`.
- The L2 working-set model in `docs/l2_working_set.md` is synthetic and
  modeled; it is not a measurement.
