# Results and gate ledger — GAP-IDX-01 candidate-only consume score

Status: **CPU lane complete; C500 NON-DEPLOY harness smoke measured
(2026-12-14); formal C550 Gate 1/2/3 remain BLOCKED.** This file is the
evidence ledger. The only GPU measurements are from the coordinator's C500
test host and are labelled `evidence_class = non_deploy`, `gpu_arch = C500`,
MACA 3.10.1.11, driver 2.15.9, torch 2.10.0+metax3.10.1.3. They are **not**
C550 Gate 1 evidence or a promotion basis. No candidate speedup is claimed.

## Gate ledger

| gate | status | evidence / missing item |
|---|---|---|
| Gate 0 — CPU source/formula audit | **PASS** | `docs/gap0.md`: deployed identity/call chain, golden formula, gate arithmetic, 128K trace protocol, frozen M grid, conditional GO |
| Gate 1 Step 0 — legal route probe | **PARTIAL** | mcTriton int8 `tl.dot` bit-exact on xcore1004, no `lds_trans` (`runs/gate1_step0/probe.json`); MCTlassEx/Base inventory on MACA 3.10.0.10 and the coordinator's operator-category decision are pending |
| Gate 0.5 — 128K single-request trace/counter | **BLOCKED** | coordinator GPU service window + `_SCORE_TILE_STATS` counter (owner `indexer_score_stream`); never 8x128K |
| Gate 1 — GPU correctness and standalone A/B | **BLOCKED** | stopped C550 deployment container, physical C550 slot, 128K trace, category decision, production block tables. C550 target wheel `deep_gemm 0.6.0+maca3.10.0.4.dsv41torch2.10` is not installed on the C500 test host |
| C500 NON-DEPLOY harness smoke | **PARTIAL (non_deploy)** | measured records serialize/lint clean; fallback row PASSED with timing; eligible row INCORRECT against a wheel whose epilogue differs from the planned model. Details below. Not a gate |
| Gate 2 — guarded workspace integration | **BLOCKED** | Gate 1 promotion + P1 candidate-ordered selection interface |
| Gate 3 — coordinator e2e | **BLOCKED** | Gate 2 exit + coordinator single-instance window; this task never controls the service |

Round `measurement_status`: `cpu_only` for the frozen CPU evidence;
`gpu_measured` only for the C500 NON-DEPLOY smoke artifacts under
`runs/c500_smoke/`.

## CPU dry-run record

Command:

```bash
python3 -I bench/benchmark.py --dry-run --out bench/results.jsonl
```

The record (`bench/results.jsonl`, one JSONL line, sha256
`3f8f14fa0324972d81a3fb1f28d8f58b2f7f7294a242b224abd5159999aa994f`) has
`event = dry_run`, `measurement_status = cpu_only`, `gate_status = BLOCKED`,
`missing_item = "coordinator GPU recovery and physical slot; 128K long1
trace/counter"`, `workload_count = 13`, a validated workload hash, artifact
hashes, versions (torch/triton marked not imported), the dispatch table below,
and an `adapter_window_contract` block for all 13 workloads (per-row
`starts`/`ends` lengths, starts-all-zero, ends min/max, and the
`ceil_align(lc_max, 64)` width). It has no timing or speedup field.
`scripts/check_results.py` accepts it; the linter self-test passes 42/42.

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

Both blocked records pass the result linter. The dry-run/preflight write path
is single-line (write mode), and `_pre_window_contract` asserts
`len(starts) == len(ends) == rows`.

## C500 NON-DEPLOY harness smoke (2026-12-14)

Environment (probed, not assumed): 8× MetaX C500 63 GiB, MACA 3.10.1.11,
kernel driver 2.15.9, mx-smi 3.100.0, torch 2.10.0+metax3.10.1.3,
triton 3.6.0+metax3.10.1.3, deep_gemm 0.5.0+maca3.10.1.1. GPU 7
(`0000:3c:00.0`, UUID `GPU-ac5d20bd-6443-f1fe-94cf-60ef8c9d5b72`) was idle
before and after every run (0 %, 864 MiB baseline, no compute process). Only
this task's own processes were started/stopped; no container or service was
touched. Identity contract: `KDA_GPU_SLOT_ASSIGNED=1`, `KDA_GPU_ID=7`,
`REMOTE_GPU_ID=7`, `CUDA_VISIBLE_DEVICES=7`, `MACA_VISIBLE_DEVICES=7`, and
explicit `KDA_EVIDENCE_CLASS=non_deploy`.

### Fallback-row measured smoke (PASSED, timing taken)

```bash
python3 -I bench/benchmark.py --only fallback_8k_tail_lc8384 \
  --correctness-rows 256 --num-trials 3 \
  --out /tmp/idx01_c500_smoke_fallback.jsonl
```

- Workload status **PASSED**; correctness sample 256 of 2,539 rows; 3 trials.
- Baseline median **1,044.992 µs**, candidate median **6,191.616 µs**
  (speedup 0.1688). The candidate side here is the fallback arm: deployed call
  plus the candidate-column gather. It is excluded from the headline
  (`fallback: true`, `headline_workloads = 0`) and is **not** a candidate
  performance claim; it proves that the measured path serializes, lints clean,
  runs the pre-bound call boundary, and records real identity/idle state.
- Records: `runs/c500_smoke/idx01_c500_smoke_fallback.jsonl`, sha256
  `51eb27075209528b5fe8c62ddbbfa3bf5ec9b9ce1c99f4b609805dbadd33d0a9`;
  linter PASS. Every line carries `evidence_class=non_deploy`,
  `gpu_arch=C500`, PCI `0000:3c:00.0`, UUID
  `GPU-ac5d20bd-6443-f1fe-94cf-60ef8c9d5b72`, `gate_status=PARTIAL`.

### Eligible-row smoke (INCORRECT, no timing)

```bash
python3 -I bench/benchmark.py --only edge_partial_newest_block \
  --out /tmp/idx01_c500_smoke1.jsonl
```

- Workload status **INCORRECT** after 7 trials: candidate calls ran
  (`candidate_calls.eligible = 1`, no fallback dispatch), records serialized,
  and no timing was written. Records:
  `runs/c500_smoke/idx01_c500_smoke1.jsonl`, sha256
  `cf837ed3b22258ad05c558f0cc24383ce0f738827eed4eb49aa867bc6dab6902`;
  stdout: `idx01_c500_smoke1.log`, sha256
  `c35f5a96714b394bee399b7639997371beefb04fd27b079902de650363b9d4fa`;
  both lint clean.
- Failure example: candidate `717.2775` vs reference `698.5613` at a cell
  whose exact fp32 value is between them. `max_abs` 911.1, 179,326 of
  1,048,360 valid cells outside the provisional `0.15 / 1e-3` envelope.

### Epilogue probe: why the wheel cannot be the oracle

`scripts/epilogue_probe.py` (sha256 `0e3da5a3…`) reruns the case, compares the
candidate with and without the TF32 cross-quad epilogue, computes exact
per-cell fp32 for 8 cells, and compares the installed baseline to that exact
math. Output: `runs/c500_smoke/idx01_c500_epilogue.json`, sha256
`2fb40067d1be403352949ec78544bb613285dbd54d58bee5e81a985554d5c234`.

| comparison | max abs (8 cells) |
|---|---:|
| candidate TF32 vs its own emulation | **0.0036** |
| candidate plain fp32 vs exact per-cell math | **0.0084** |
| installed `deep_gemm.int8_mqa_logits` vs exact per-cell math | **76.07** |
| installed baseline vs candidate plain (full row set) | **664.0** |

Conclusion: the candidate kernel implements the planned epilogue (it matches
its own emulation and the exact math), while the C500 wheel's epilogue is a
different low-precision reduction. Both deviate from exact fp32; neither
matches the other. The C500 wheel therefore cannot serve as the correctness
oracle for the C550 semantics, and the provisional `0.15 / 1e-3` envelope is
below that wheel's own epilogue spread on synthetic uniform-int8 data. The
frozen tolerance must be re-derived from `E_baseline_oracle` against the
deployment wheel. The eligible-row INCORRECT is a NON-DEPLOY finding, not a
candidate-kernel failure claim.

As a consequence the measured 8,368-chunk aggregate (`aggregate_consume.py
--run`) was **not** executed on C500: every eligible chunk would fail the
correctness gate, and the runner refuses to aggregate failed chunks. The
aggregate path is implemented and CPU-tested; it remains unmeasured.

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
per-chunk rows through `aggregate_consume.py --run` and aggregate outside it.

## Frozen inputs and artifact hashes

- Workloads: `bench/workloads.json`,
  sha256 `38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31`
  (previous freeze `9bef7966…d471`, extended with `blocks`/`lens` dtypes and
  `weights`/`k_scale`/`lens` strides).
- `bench/correctness.py`:
  `960301adab4b2f8bce28fc2ffa390d920e018f17d3ad99a55f6e5ba27b56e25f`
- `bench/adapter.py`:
  `13f61092f4b180cef3be89b0eb766a13eb78f2e93198ab81a09e9a9189299011`
- `bench/result_schema.py`:
  `72a196c0d6ccbecd8359c6f155dbb5992b2313db11c1ff4575dc0301c5a93e52`
- `bench/candidate_index.py`:
  `688690bc9750542ddff92a9b6056bab9ffb7e79454f90b8a87338697c9d9112d`
- `bench/aggregate_consume.py`:
  `af06ca1409abbbc74860a91219bc772d00464a2f99efaa4466ac6c589dc5b7c1`
- `bench/compare_selected.py`:
  `5e413b0abf69de2f5c5e1d8367e57fd2f4f93f227f3ec7b0214a35eeb31a5c4c`
- `bench/test_result_schema.py`:
  `d0e6ee7e49e926bd809325a39a9023dc2c32b2bfa92418ef137c0f0422c40246`
- `bench/test_timed_path.py`:
  `dae90091e940ea14b19d51ab4d4766ae2dcda5f1fe1c2fdb7328dbf2bcbb6bb0`
- `solution/contract.py`:
  `f0a62156ee261e2a5f692274ff1de5a1c45fdfb3a8d99b542cec80012edc6a96`
- `solution/candidate_scores.py`:
  `a2eeefbc04d4d837e3a3ba299bc12ea6854eefdab891626abdc66e910fa8ae81`
- `bench/benchmark.py` (template + preflight + record writers):
  `1a0f3434a20676f59b80025c293dc6d132fa04420f846a9ee98d894626831c58`
- `scripts/check_results.py` (event-specific linter):
  `eab353c60b3624b949d819f9954f0a8a766b7b40c45f7ca152fc8adda8997d95`
- `scripts/epilogue_probe.py`:
  `0e3da5a36ab370e08ad22db6b97e4b4b669abe735f058918ef66cacc7ad54d82`
- `docs/gap0.md`:
  `453ab58f7aa997be95acc62a51b0793e4e2c573b7a9b55cc1f9c097e9f0322bc`
- `bench/results.jsonl` (dry-run record):
  `3f8f14fa0324972d81a3fb1f28d8f58b2f7f7294a242b224abd5159999aa994f`
- C500 smoke evidence (NON-DEPLOY), `runs/c500_smoke/`:
  - `idx01_c500_epilogue.json`
    `2fb40067d1be403352949ec78544bb613285dbd54d58bee5e81a985554d5c234`
  - `idx01_c500_smoke_fallback.jsonl`
    `51eb27075209528b5fe8c62ddbbfa3bf5ec9b9ce1c99f4b609805dbadd33d0a9`
  - `idx01_c500_smoke1.jsonl`
    `cf837ed3b22258ad05c558f0cc24383ce0f738827eed4eb49aa867bc6dab6902`
  - `idx01_c500_smoke1.log`
    `c35f5a96714b394bee399b7639997371beefb04fd27b079902de650363b9d4fa`

The candidate kernel is **not bitwise-aligned** with the modeled pair-FMA /
sequential TF32 epilogue because its `tl.sum` reduction uses compiler-chosen
trees. The comparison contract is the documented fallback in
`docs/benchmark_method.md`: exact `-inf` masking, no NaN, valid-cell
`max_abs`/`max_rel`, and the sorted finite candidate-view score multiset per
row. Bitwise is not claimed.

## Round 4 harness changes (all CPU-verified)

- **BS-3 fixed**: every queued/JSON workload is filtered through
  `result_schema.public_workload` (drops `_generated_case` and every private
  key); the isolated runner reads the queue before joining and terminates on
  timeout. `bench/test_result_schema.py` **23/23**, including a deliberately
  unserializable `_generated_case`.
- **BS-4 fixed**: provenance/result/summary/aggregate records are built by
  `bench/result_schema.py` with common fields, versions, PCI/UUID probed from
  the machine, idle state, `gpu_arch`, and `evidence_class`; a missing PCI or
  UUID writes a blocked record and exits 2 before timing.
  `scripts/check_results.py` now has event-specific schemas and C500/NON-DEPLOY
  rules, **42/42** self-test.
- **BS-5 fixed**: the adapter binds the deployed callable/kwargs and the
  candidate launcher once per case; `call_baseline`/`call_candidate` are single
  closure calls. `bench/test_timed_path.py` **20/20** static checks.
- **MG-1 fixed (CPU)**: `chunk_workloads` (16 rows, 13 eligible, 105,968
  eligible rows), `--plan`, and a `--run` driver that reuses
  `bench/benchmark.py` per chunk and writes a lint-clean `event="aggregate"`
  record with wall-judged `meets_target`. Aggregate self-test **28/28**. The
  measured run is blocked by the C500 epilogue finding above.
- **Adjacent queued items fixed**: dry-run write mode, window-contract length
  assertion, baseline `shape[1] >= width` slice, dispatch-counter
  `fallback >= 1`, headline selection excluding fallback, and the
  `chunk_aggregate_8k` doc id.

## Verification (this round)

Local workstation (Python 3.12.3, stdlib only):

```
bench/correctness.py                            -> 22/22 checks passed
bench/test_contract.py                          ->  9/9 checks passed
bench/test_candidate_index.py                   -> 14/14 checks passed
bench/l2_working_set.py --self-test             -> 19/19 model checks passed
bench/validate_workloads.py --self-test         -> 15/15 rejection checks passed
bench/compare_selected.py --self-test           ->  7/7 comparator checks passed
bench/aggregate_consume.py --self-test          -> 28/28 aggregate checks passed
bench/test_result_schema.py                     -> 23/23 checks passed
bench/test_timed_path.py                        -> 20/20 checks passed
scripts/candidate_route_audit.py --self-test    -> 18/18 audit checks passed
scripts/candidate_route_audit.py --path solution -> PASS no forbidden routes
bench/benchmark.py --dry-run                    -> exit 0; 13 window rows; no timing
scripts/check_results.py --self-test            -> 42/42 lint checks passed
scripts/check_results.py bench/results.jsonl    -> PASS
```

C500 container (`/opt/conda/bin/python -I`, updated task copy staged by tar
excluding `.humanize/.git/runs/__pycache__`): the same suite passes —
22/22, 9/9, 14/14, 19/19, 15/15, 7/7, 28/28, 18/18, route audit PASS, 42/42,
23/23, 20/20 — and the dry-run record lints clean. GPU smoke results are the
two runs and the probe above.

## Non-claims

- No `S_operator`, e2e delta, TFLOPS, bandwidth, or activation number is
  claimed for the candidate. The fallback smoke's 0.1688 is the
  deployed-plus-gather arm, excluded from the headline.
- No C550 measurement, GPU identity, or promotion claim exists. The C500
  records are explicitly `non_deploy`; the linter rejects C500-as-`deploy` and
  non-deploy `gate_status = PASS`.
- The measured 8,368-chunk aggregate is not executed; its 1.5× wall gate is
  unmeasured.
- The L2 working-set model in `docs/l2_working_set.md` is synthetic and
  modeled; it is not a measurement.
