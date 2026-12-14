# Results and gate ledger — GAP-IDX-01 candidate-only consume score

Status: **CPU lane complete; C500 NON-DEPLOY functional smoke PASSED after the
route/oracle correction (2026-12-14); formal C550 Gate 1/2/3 remain BLOCKED.**
The only GPU measurements are from the coordinator's C500 test host and are
labelled `evidence_class = non_deploy`, `gpu_arch = C500`, MACA 3.10.1.11,
driver 2.15.9, torch 2.10.0+metax3.10.1.3. They are **not** C550 Gate 1
evidence or a promotion basis. The C500 speeds are functional-smoke values,
not a performance claim.

## Gate ledger

| gate | status | evidence / missing item |
|---|---|---|
| Gate 0 — CPU source/formula audit | **PASS** | `docs/gap0.md`: deployed identity/call chain, golden formula, gate arithmetic, 128K trace protocol, frozen M grid, conditional GO. The epilogue formula is now route-qualified (see below) |
| Gate 1 Step 0 — legal route probe | **PARTIAL** | mcTriton int8 `tl.dot` bit-exact on xcore1004, no `lds_trans` (`runs/gate1_step0/probe.json`); MCTlassEx/Base inventory on MACA 3.10.0.10 and the coordinator's operator-category decision are pending |
| Gate 0.5 — 128K single-request trace/counter | **BLOCKED** | coordinator GPU service window + `_SCORE_TILE_STATS` counter (owner `indexer_score_stream`); never 8x128K |
| Gate 1 — GPU correctness and standalone A/B | **BLOCKED** | stopped C550 deployment container, physical C550 slot, 128K trace, category decision, production block tables. The C550 target wheel is not installed on the C500 host |
| C500 NON-DEPLOY functional smoke | **PASSED (non_deploy, PARTIAL gate)** | route pinned (`resident_kv256`); pinned emulation matches baseline; corrected candidate PASSED two eligible rows at the frozen tolerance; summary is PARTIAL by evidence class |
| Gate 2 — guarded workspace integration | **BLOCKED** | Gate 1 promotion + P1 candidate-ordered selection interface |
| Gate 3 — coordinator e2e | **BLOCKED** | Gate 2 exit + coordinator single-instance window; this task never controls the service |

Round `measurement_status`: `cpu_only` for the frozen CPU evidence;
`gpu_measured` only for the C500 NON-DEPLOY artifacts under
`runs/c500_smoke/`.

## C500 route pin and oracle correction (2026-12-14, round 5)

The round-4 conclusion ("the C500 wheel's epilogue differs from the planned
model, so the wheel cannot be the oracle") was **withdrawn**. The coordinator's
skeptical re-check showed the route had never been pinned. The corrected
findings:

### Route pin

With `DG_MQA_POLICY_DEBUG=1` on the installed `deep_gemm
0.5.0+maca3.10.1.1torch2.10`:

```text
H32 / SKV=131072 -> mqa_policy: family=nonpaged_int8 route=resident_kv256 reduce=Tf32 store=Unguarded sync=CtaBarrier block_kv=256
H32 / SKV=4096   -> mqa_policy: family=nonpaged_int8 route=merged         reduce=Tf32 store=Unguarded sync=CtaBarrier block_kv=128
```

The C500 `resident_kv256` route is implemented by the shared
`xcore1600_mqa_logits_resident_kv384` K16 body (`block_kv=256`); the merged
route is dense KV128 Standard.

### Pinned epilogue contracts (installed headers)

- **Resident KV256 packed fold** (`xcore1600_mqa_logits_resident_kv384.hpp`
  K16 branch + `mqa_reduce.hpp::mqa_quad_reduce_tf32_fold`): head =
  fragment*16 + quad*4 + i; `p0` chains i in {0,2} over both fragments,
  `p1` chains i in {1,3}; each partial is converted to TF32 by **truncation**
  and the eight values are folded in one fp32 MMA accumulation.
- **Dense KV128 Standard** (`dense_kv128.hpp` Standard branch +
  `mqa_reduce.hpp::mqa_quad_reduce_tf32(FLOAT2)`): one sequential fp32 FMA
  chain over `q*4+0..3, 16+q*4+0..3` per lane quad; four TF32-truncated
  partials summed in fp32.

The round-4 CPU model used contiguous 8-head quads, pair-FMA order, and
**RNE** TF32 rounding — the wrong grouping and the wrong conversion. The
truncating pinned models were validated by `scripts/epilogue_probe.py` on the
same 8 cells:

| model | max abs vs installed baseline |
|---|---:|
| resident KV256 fold (pinned) | **0.00390625** |
| dense KV128 Standard (pinned, SKV=4096 control) | **0.00006103515625** |
| dense Standard model on resident cells (wrong route) | 28.0–74.6 |
| legacy contiguous/RNE (wrong contract) | 72.3–136.0 |

### Candidate correction and smoke

`solution/candidate_scores.py` was updated to the pinned resident fold
(exact `tl.fma` chains, head grouping, TF32 truncation). With the frozen
tolerance (`atol 0.15`, `rtol 1e-3`):

| run | status | correctness |
|---|---|---|
| `edge_partial_newest_block` (64 rows, 7 trials) | **PASSED** | max abs 0.0625; 0 tolerance failures; 0 multiset mismatches; 1,048,348 cells |
| `tail_lc131k_m1024_b512m` (1,024 rows, 3 trials, 256 correctness rows) | **PASSED** | max abs 0.125; 0 tolerance failures; 0 multiset mismatches; 4,194,304 cells |

Both runs report real identity/idle state and `evidence_class=non_deploy`; the
summaries are `PARTIAL` by evidence class. The measured speeds (0.209 and
0.181) are **slower than baseline** because the exact-chain epilogue uses 32
row reductions per tile; this is a functional smoke, not a performance claim.
The performance optimization is tracked as BS-9.

Evidence (all fetched from the C500 container; GPU 5, PCI `0000:38:00.0`,
UUID `GPU-70ba8e4c-4a89-6389-109e-62b40e13fd13`):

- `runs/c500_smoke/idx01_c500_epilogue_v4.json`
  sha256 `910622adb42954a9d7c9fb3cf03522fba802bae97e3278b35e3d3252957da25a`
- `runs/c500_smoke/idx01_c500_smoke5.jsonl`
  sha256 `d38bb98a2dc3937349b2240acdecb47dc66dd4b84ae3e02f07f988ff721558fb`
- `runs/c500_smoke/idx01_c500_smoke5.log`
  sha256 `d3d7ec170b6f31ecd11d11f335db0d632451d1d152f3f479dbabecd6f9a615ba`
- `runs/c500_smoke/idx01_c500_tail.jsonl`
  sha256 `3cfe3c3e646970cc88ad42edae83d37d69eace5f6b89277436cb034116e0c051`
- `runs/c500_smoke/idx01_c500_tail.log`
  sha256 `4504ee448fa63d756146744d21b77d8f9e7c22ee1ecec8378c9cb770862e15fd`
- `runs/c500_smoke/idx01_c500_skip_test.jsonl` (composite skipped in a
  two-row file; summary PARTIAL with `skipped_composite`):
  sha256 `0ac2967ebf6f125e52a58648d68eb8f9bc946e7e3d2ea924e260928e03651852`
- `runs/c500_smoke/idx01_c500_skip_test.log`:
  sha256 `21a5ee1736baf9703930587a0e20f218038262940df8aad5cf02e277ab8971d5`

The earlier round-4 files (`idx01_c500_epilogue.json`, `idx01_c500_smoke1.*`,
`idx01_c500_smoke_fallback.jsonl`) remain as historical evidence of the
pre-pin run; their "wheel differs" interpretation is superseded by the route
pin above. They remain lint-clean and NON-DEPLOY labelled.

## CPU dry-run record

Command:

```bash
python3 -I bench/benchmark.py --dry-run --out bench/results.jsonl
```

The record (`bench/results.jsonl`, one JSONL line, sha256
`467f7421022177b5f0a67e9e2c5a8a576e578921db04ad8afdc491a868c6296f`) has
`event = dry_run`, `measurement_status = cpu_only`, `gate_status = BLOCKED`,
`missing_item = "coordinator GPU recovery and physical slot; 128K long1
trace/counter"`, `workload_count = 13`, a validated workload hash, artifact
hashes, versions, the dispatch table below, and an `adapter_window_contract`
block for all 13 workloads. It has no timing or speedup field. The linter
accepts it; the linter self-test passes 56/56.

A non-dry-run invocation without the assigned-slot environment writes a
`blocked` record and exits 2 before importing torch. The preflight enforces
`KDA_GPU_SLOT_ASSIGNED=1`, `KDA_GPU_ID`, `REMOTE_GPU_ID == KDA_GPU_ID`, a
single `CUDA_VISIBLE_DEVICES` token equal to the id, and
`MACA_VISIBLE_DEVICES` equal when set. Both preflight negatives were recorded
and lint clean.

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

The gate is request-level on `lc_max`; the `chunk_aggregate_8k` row is
composite and is skipped by a full-suite single-call benchmark with a recorded
`skipped_composite` list (an explicit `--only` on it errors before
allocation). Its per-chunk rows are measured by `aggregate_consume.py --run`.

## Frozen inputs and artifact hashes

- Workloads: `bench/workloads.json`,
  sha256 `38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31`
- `bench/correctness.py` (pinned route contracts):
  `d0ae7e1a64bea1faa97015d6af354976fb4a1c6e1d57042963350ffdee7937dd`
- `bench/epilogue_contracts.py`:
  `a3bae1dd50c2b6c0b0cc715cad0a7f4d3a467e85de16db7e4ba25e31c8f94db9`
- `bench/adapter.py`:
  `13f61092f4b180cef3be89b0eb766a13eb78f2e93198ab81a09e9a9189299011`
- `bench/result_schema.py`:
  `fa709795825da7de366d65f5a2507f55a2c3c12b6e15733ccff7dfd7a90f65f0`
- `bench/aggregate_consume.py`:
  `43808ca23afba658e34349539e661d6664d81c512ed1807cb87769ae26864584`
- `bench/test_result_schema.py`:
  `5016dc3fa65945750b48c87de431b505efe3f59db64ea59f17e3b764bbb0b31c`
- `bench/test_timed_path.py`:
  `dae90091e940ea14b19d51ab4d4766ae2dcda5f1fe1c2fdb7328dbf2bcbb6bb0`
- `bench/test_aggregate_run.py`:
  `899930048bce19f4f400e722fcb3707a6f60be8ae13ade214fc0cc08433b438c`
- `solution/candidate_scores.py` (pinned fold kernel):
  `80ea2eee8846353e0a3d996a28d4ef7ffe956c19d6edb04443759353bc6d1f93`
- `solution/contract.py`:
  `b20e42539401fc16ec3e1e3a2faaa5b35e83fadb392d8eea0e7c1cb1e9b67c3a`
- `bench/benchmark.py`:
  `cb81cf3eed564e40692272c2066de365174d47cc7baef986e85e5228441dbe59`
- `scripts/check_results.py`:
  `e8638fd8e533efd1f2ebee6bb5e4507a7730d2397475f4c6e6999646499e1524`
- `scripts/epilogue_probe.py`:
  `83cba97b9bc9c800c4a3b7e5abad94a6c402b4e145dd62b3837fb1f0661e2f38`
- `bench/results.jsonl`:
  `467f7421022177b5f0a67e9e2c5a8a576e578921db04ad8afdc491a868c6296f`

## Round 5 harness changes (CPU-verified)

- **BS-6 route/oracle correction**: `bench/epilogue_contracts.py` and
  `bench/correctness.py` implement the pinned resident-fold and dense-Standard
  contracts (TF32 truncation); `scripts/epilogue_probe.py` pins the route with
  `DG_MQA_POLICY_DEBUG` and verifies both models plus the controlled SKV=4096
  shape. `solution/candidate_scores.py` and `solution/contract.py` implement
  the pinned resident fold. The pre-pin conclusion is withdrawn.
- **BS-7 fixed**: `_check_same_device` compares physical id, PCI, UUID, task
  code hash, host, and hostname; each chunk records its own `run_id`; a
  committed fake-benchmark test drives a two-chunk plan with distinct run ids
  and a mixed-PCI refusal (`bench/test_aggregate_run.py`, 11/11).
- **BS-8 fixed**: `summary_record` carries `workload_count`,
  `workloads_sha256`, `eligible_passed`, and `skipped_composite`; PASS requires
  deploy evidence, `passed == total`, `total == workload_count`, a workload
  hash, at least one eligible passed row, and no skipped composite row. The
  linter rejects fallback-only/subset/skipped-composite PASS, unknown-arch
  PASS, eligible PASSED without `correctness.ok`, aggregate plan-coverage and
  gate/`meets_target` mismatches. Self-test 56/56.
- **Queued items fixed where touched**: eligible PASSED rows carry the
  `correctness` verdict; aggregate plan coverage is linted; the composite
  `chunk_aggregate_8k` row is skipped by full-suite single-call runs and
  recorded; the docs overclaims are corrected.
- **BS-9 (new, performance)**: the exact-chain candidate is correct but
  slower than baseline on C500 (0.209/0.181). Gate 1 A/B needs a vectorized
  fold epilogue without the 32 row-reduction scans; not a current-round
  correctness issue.

## Verification (round 5)

Local workstation (Python 3.12.3, stdlib only) and the C500 container
(`/opt/conda/bin/python -I`):

```text
bench/correctness.py                          -> 22/22
bench/test_contract.py                        ->  9/9
bench/test_candidate_index.py                 -> 14/14
bench/l2_working_set.py --self-test           -> 19/19
bench/validate_workloads.py --self-test       -> 15/15
bench/compare_selected.py --self-test         ->  7/7
bench/aggregate_consume.py --self-test        -> 28/28
bench/test_result_schema.py                   -> 31/31
bench/test_timed_path.py                      -> 20/20
bench/epilogue_contracts.py                   -> 16/16
bench/test_aggregate_run.py                   -> 11/11
scripts/candidate_route_audit.py --self-test  -> 18/18
scripts/candidate_route_audit.py --path solution -> PASS
scripts/check_results.py --self-test          -> 56/56
bench/benchmark.py --dry-run                  -> exit 0; lint PASS
```

## Non-claims

- No candidate speedup is claimed. The C500 smoke speeds (0.209, 0.181) are
  below baseline and are recorded as a functional result only; BS-9 tracks the
  performance work.
- No C550 measurement, GPU identity, or promotion claim exists. The C500
  records are `non_deploy`; the linter rejects C500-as-`deploy` and
  non-deploy/skipped-composite `gate_status = PASS`.
- The measured 8,368-chunk aggregate is not executed (its chunks now pass
  correctness on C500, but the aggregate run is still gated by the C550
  deployment wheel/tolerance and BS-9 performance).
- The L2 working-set model is synthetic and modeled; it is not a measurement.
