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
hashes, versions (torch/triton marked not imported), and the dispatch table
below. It has no timing or speedup field. `scripts/check_results.py` accepts
it; the linter self-test passes 14/14.

A non-dry-run invocation without `KDA_GPU_SLOT_ASSIGNED=1` and `KDA_GPU_ID`
writes a `blocked` record and exits nonzero instead of producing timing rows.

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
  `e866233c3a3cf799fd5c322578d1418b567b2bbb658e7b2e9a1bc9a678354529`
- `bench/compare_selected.py`:
  `5e413b0abf69de2f5c5e1d8367e57fd2f4f93f227f3ec7b0214a35eeb31a5c4c`
- `solution/contract.py`:
  `f0a62156ee261e2a5f692274ff1de5a1c45fdfb3a8d99b542cec80012edc6a96`
- `solution/candidate_scores.py`:
  `ea9e80b7258c46cfee3b2ffa9c46dfd37e3286eee273b6a53997f4df88c47215`
- `docs/gap0.md`:
  `453ab58f7aa997be95acc62a51b0793e4e2c573b7a9b55cc1f9c097e9f0322bc`

The candidate kernel is **not bitwise-aligned** with the modeled pair-FMA /
sequential TF32 epilogue because its `tl.sum` reduction uses compiler-chosen
trees. The comparison contract is the documented fallback in
`docs/benchmark_method.md`: exact `-inf` masking, no NaN, valid-cell
`max_abs`/`max_rel`, and the sorted finite candidate-view score multiset per
row. Bitwise is not claimed.

## Non-claims

- No `S_operator`, e2e delta, TFLOPS, bandwidth, or activation number is
  claimed in this file.
- No GPU identity is claimed for the current phase. The historical Gate 1
  Step-0 card identity is recorded in `docs/run_log.md`; the current slot is
  `BLOCKED: coordinator GPU slot`.
- The L2 working-set model in `docs/l2_working_set.md` is synthetic and
  modeled; it is not a measurement.
