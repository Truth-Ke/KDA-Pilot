# Results and gate ledger — GAP-IDX-01 candidate-only consume score

Status: **CPU lane complete; C500 NON-DEPLOY functional smoke PASSED after the
route/oracle correction, and the round-6 performance re-measurement is
complete but the C500 aggregate wall speedup is 0.6960, below the 1.5x target;
formal C550 Gate 1/2/3 remain BLOCKED.** The only GPU measurements are from the
coordinator's C500 test host and are labelled `evidence_class = non_deploy`,
`gpu_arch = C500`, MACA 3.10.1.11, driver 2.15.9, torch 2.10.0+metax3.10.1.3.
They are **not** C550 Gate 1 evidence or a promotion basis. The C500
functional-smoke and aggregate numbers characterize the harness and the
kernel; they do not satisfy the C550 A/B gate.

## Gate ledger

| gate | status | evidence / missing item |
|---|---|---|
| Gate 0 — CPU source/formula audit | **PASS** | `docs/gap0.md`: deployed identity/call chain, golden formula, gate arithmetic, 128K trace protocol, frozen M grid, conditional GO. The epilogue formula is now route-qualified (see below) |
| Gate 1 Step 0 — legal route probe | **PARTIAL** | mcTriton int8 `tl.dot` bit-exact on xcore1004, no `lds_trans` (`runs/gate1_step0/probe.json`); MCTlassEx/Base inventory on MACA 3.10.0.10 and the coordinator's operator-category decision are pending |
| Gate 0.5 — 128K single-request trace/counter | **BLOCKED** | coordinator GPU service window + `_SCORE_TILE_STATS` counter (owner `indexer_score_stream`); never 8x128K |
| Gate 1 — GPU correctness and standalone A/B | **BLOCKED** | stopped C550 deployment container, physical C550 slot, 128K trace, category decision, production block tables, and the C550 `E_baseline_oracle`/tolerance. The C550 target wheel is not installed on the C500 host |
| C500 NON-DEPLOY functional + performance characterization | **PARTIAL (non_deploy)** | route pinned (`resident_kv256`); pinned emulation matches baseline; corrected candidate PASSED two eligible rows at the frozen tolerance; split-tree speedups 1.169 (64-row edge) and 1.017 (1,024-row tail); the 16-chunk measured aggregate is event 0.6952 / wall 0.6960 against the 1.5 target, so the Gate 1 A/B speedup is still unmet and the gate is PARTIAL |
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
| resident KV256 fold (pinned, probe v5) | **0.0078125** |
| dense KV128 Standard (pinned, SKV=4096 control) | **6.103515625e-05** |
| dense Standard model on resident cells (wrong route) | 83.25 |
| legacy contiguous/RNE (wrong contract) | 112.375 |

The earlier values are superseded intermediate runs, not current evidence:
the original brute-force search reported `0.015625`, probe v3 reported
`0.00390625`, and probe v4 reported `0.0` on its probe data. The committed v5
artifact (`runs/c500_smoke/idx01_c500_epilogue_v5.json`) is the authority for
the table above; it reruns the comparison with the round-6 probe code that adds
the fold-order control, and the measured residual is one fp32-ulp-scale value,
not a route-contract mismatch.

The probe also adds a **fold-order control** with weights spanning
`1e-9 .. 1e6` and an alternating sign pattern. The installed baseline matches
the sequential eight-add fold (max abs 512) better than the pairwise or
grouped `(p0 + p1)` orders (both 2,048), so the model, contract, and kernel use
the sequential order.

## Candidate correction and C500 NON-DEPLOY measurements

`solution/candidate_scores.py` implements the pinned resident fold with exact
`tl.fma` chains, two separate sequential `total = total +` adds per quad, TF32
truncation, and a reshape/split head extractor (no per-head `tl.sum`). With
the frozen tolerance (`atol 0.15`, `rtol 1e-3`):

| run | geometry | status | correctness |
|---|---|---|---|
| `edge_partial_newest_block` | 64 rows, lc 131,069, 7 trials | **PASSED** | max abs 0.0625; 0 tolerance failures; 0 multiset mismatches; 1,048,348 cells; speedup **1.169** |
| `tail_lc131k_m1024_b512m` | 1,024 rows, lc 131,072, 3 trials, 256 correctness rows | **PASSED** | max abs 0.125; 0 tolerance failures; 0 multiset mismatches; 4,194,304 cells; speedup **1.017** |

Both runs report real identity/idle state and `evidence_class=non_deploy`; the
summaries are `PARTIAL` by evidence class. These two rows are functional
smokes at small row counts. They are not a production-geometry performance
claim; the aggregate below is the production chunk geometry.

### Measured 16-chunk aggregate (C500, NON-DEPLOY)

The aggregate plan splits the 131,072-row ramp into the 16 production chunks
(15×8,368 + 5,552 rows), applies the request-level gate per chunk at
`lc_max = end` (13 of 16 chunks are eligible; the first three keep the
full-width score), and runs every chunk through a fresh
`bench/benchmark.py --only <chunk> --correctness-rows 256` subprocess. The
run completed all 16 chunks on C500 GPU 5, with distinct per-chunk `run_id`
values and the six identity keys
(`physical_gpu_id`, `pci_bus_id`, `gpu_uuid`, `task_code_sha256`, `host`,
`hostname`) matching across chunks.

| quantity | value |
|---|---:|
| chunks / eligible chunks | 16 / 13 |
| eligible rows | 105,968 |
| full work Σ rows×lc_row | 8,590,000,128 |
| candidate work (16,384 columns on eligible rows) | 2,051,297,672 |
| aggregate work reduction | 4.1876 |
| target aggregate wall speedup | 1.5 |
| required per-call operator S at the target | 1.5291 |
| measured event aggregate speedup | **0.6952** |
| measured wall aggregate speedup | **0.6960** |
| `meets_target` / gate status | **False** / **PARTIAL** (non-deploy) |

Per-chunk speedups (same order as the plan; c0–c2 are ineligible fallback
chunks and c3–c15 are eligible):

```text
c00 0.1395  c01 0.1591  c02 0.2575  c03 0.3970  c04 0.3886
c05 0.5895  c06 0.4709  c07 0.6045  c08 0.8701  c09 0.6639
c10 1.0447  c11 1.1342  c12 0.8480  c13 1.3252  c14 1.1100
c15 1.0237
```

The candidate is **not** faster than the deployed baseline at production
chunk geometry. The 64-row and 1,024-row smoke speedups improve with the
split-tree epilogue, but they do not extrapolate to 8,368-row chunks. The
measured candidate median is about 30.2–31.4 ms for each 8,368-row eligible
chunk and 20.7 ms for the 5,552-row last chunk; the baseline median grows from
12.0 ms to 41.6 ms across the same chunks. The candidate's per-chunk time is
consistent with streaming the candidate K payload per query row at roughly
560–580 GB/s (`rows × 16,384 × 128 bytes / candidate time`; this is an
arithmetic-intensity inference from the measured times, not a hardware-counter
measurement). The deployed baseline tiles many query rows over one KV tile and
reuses K; the candidate kernel reloads the candidate positions for every row,
so the 4.19x work reduction is largely offset by the K-traffic increase. The
c3–c14 curve crosses 1.0 only when the baseline's full-width work is large
enough (roughly `lc >= 92k`).

Conclusion: the correct candidate is functionally validated on C500, but the
Gate 1 A/B speedup gate is not met at the production chunk geometry. A
follow-up (BS-16) must add cross-row K reuse / candidate-block grouping or an
equivalent tiling change before the aggregate can approach 1.5x. This is a
NON-DEPLOY finding; the formal C550 A/B remains blocked.

### Round-6 evidence

All fetched from the C500 container; primary records and logs are committed
under `runs/c500_smoke/` and `runs/c500_smoke/aggregate_r6/`. The manifest
`runs/c500_smoke/aggregate_r6/SHA256SUMS` hashes every aggregate file
(including the 16 per-chunk JSONL records).

- `runs/c500_smoke/idx01_c500_epilogue_v5.json`
  sha256 `7c1a4de6c4b513e156fdf9b00716641b26fd8dd0e90f2bce79d3e43e9b91c359`
- `runs/c500_smoke/idx01_c500_epilogue_v5.log`
  sha256 `8d4b6988b76814b66a04542b3a14d131655a71da8fbdff2322d8e2b32c8735e9`
- `runs/c500_smoke/idx01_c500_r6_edge.jsonl`
  sha256 `4cab93c6935b529b9fbb1c69d296543b49f5750a2ad8be8f2a79aefbee07867c`
- `runs/c500_smoke/idx01_c500_r6_edge.log`
  sha256 `856b969c8ca169a71347627263a752723d4452fd569eeac149f909e691f1435d`
- `runs/c500_smoke/idx01_c500_r6_tail.jsonl`
  sha256 `5fe7164a95163c0f25d0fd038674c06083fc814f107df8749b65418e8d7017be`
- `runs/c500_smoke/idx01_c500_r6_tail.log`
  sha256 `e5fdbaa2da2db68ff82ea39b4ba3ea2505a3bc4954be488a0a1f811d8a40758d`
- `runs/c500_smoke/aggregate_r6/idx01_c500_r6_aggregate.jsonl`
  sha256 `d41e29f0b381def8d9b4a2458e62c7be64b6ddf02914af39cbdb045ef4fe275a`
- `runs/c500_smoke/aggregate_r6/idx01_c500_r6_aggregate.log`
  sha256 `d403f95b098ef1621e3fa066b47b2bba8299df7b4ab1149f58a633d72aa4ff13`
- `runs/c500_smoke/aggregate_r6/idx01_r6_plan.json`
  sha256 `e0c23a9719ae60db7c607ce1a20b8290a38036349a6ed74f5bbc256d7000778f`

The round-4 and round-5 files remain as historical evidence. Their hashes and
the pre-pin "wheel differs" interpretation are superseded by the route pin and
the v5 probe; they remain NON-DEPLOY labelled.

## CPU dry-run record

Command:

```bash
python3 -I bench/benchmark.py --dry-run --out bench/results.jsonl
```

The record (`bench/results.jsonl`, one JSONL line, sha256
`57ae798121d3293815704079a5e09c5b3262f50df8692ad931391ba66c0b1d3c`) has
`event = dry_run`, `measurement_status = cpu_only`, `gate_status = BLOCKED`,
`missing_item = "coordinator GPU recovery and physical slot; 128K long1
trace/counter"`, `workload_count = 13`, a validated workload hash, artifact
hashes, versions, the dispatch table below, and an `adapter_window_contract`
block for all 13 workloads. It has no timing or speedup field. The linter
accepts it; the linter self-test passes 68/68.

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
`skipped_composite` list (an explicit `--only` on it exits before allocation).
Its per-chunk rows are measured by `aggregate_consume.py --run`.

## Frozen inputs and artifact hashes

- Workloads: `bench/workloads.json`,
  sha256 `38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31`
- `bench/correctness.py` (pinned route contracts):
  `d0ae7e1a64bea1faa97015d6af354976fb4a1c6e1d57042963350ffdee7937dd`
- `bench/epilogue_contracts.py`:
  `a3bae1dd50c2b6c0b0cc715cad0a7f4d3a467e85de16db7e4ba25e31c8f94db9`
- `bench/adapter.py`:
  `7095f2dd76c5d9aef7cabc9b729987868393f48d3119c94c4af0aea6daba1ce6`
- `bench/result_schema.py`:
  `6474476a12b2f290a31d6081dd6ad7e3f18b24ac052adfb59d2fabc4280cf23c`
- `bench/aggregate_consume.py`:
  `a52fb810de896d144aa5051159243eb4f929b1089a993950bb539b8e689d0637`
- `bench/benchmark.py`:
  `0092d9e39be79299b1d57375bc915539456963c54948971f5780dbe1fb21610c`
- `bench/test_result_schema.py`:
  `37e8f1d64c06c63d8258b1233bc8cf5d3d8c542ef5440dea1d4d7de4ede83aa7`
- `bench/test_timed_path.py`:
  `6e0943c8f78dfaae1d9360b77d1d908b4d7547f7a1e1e04aec130add085f9553`
- `bench/test_aggregate_run.py`:
  `4272cfd0d1fe298caede0e3b03e480408543ad08d5e4ed8420af3fdbc919f75a`
- `bench/test_kernel_fold.py`:
  `dfd9aa3940ceabbd0e9db6686ef30b01837f2e51c7edbdb30702f8b6c8da4ace`
- `solution/candidate_scores.py` (pinned fold kernel):
  `d756dcc12352721e930aa5226ee2cdadf8faaad2aee4643a93bbfdd1cc33e02d`
- `solution/contract.py`:
  `b20e42539401fc16ec3e1e3a2faaa5b35e83fadb392d8eea0e7c1cb1e9b67c3a`
- `scripts/check_results.py`:
  `f73a9bbc61c02965c7ef8b5f169d62cd58129f421b4696559bb879811061dd08`
- `scripts/epilogue_probe.py`:
  `92eda30fc9bb8337186f261a71106c211ac974e8efb7f986835c6d93a89f86be`
- `bench/results.jsonl`:
  `57ae798121d3293815704079a5e09c5b3262f50df8692ad931391ba66c0b1d3c`

## Round-6 harness and correctness changes (CPU-verified)

- **BS-9 performance (split-tree extraction)**: the int8 dot is computed in
  `[BN, H]` orientation (`tl.dot(k, tl.trans(q))`) and the 32 head vectors are
  extracted by nested `tl.reshape`/`tl.split` (head =
  `fragment*16 + quad*4 + i`), replacing 32 masked `tl.sum` row scans. The
  exact `tl.fma` chains, TF32 truncation, and sequential fold are unchanged.
  `bench/test_kernel_fold.py` (11/11) asserts the model's sequential fold on
  an adversarial tuple where sequential and grouped differ by 2,048, replays
  the split-tree head mapping, and statically rejects `tl.sum` in the FOLD
  branch or a `p0 + p1` grouping.
- **BS-10 summary coverage**: `bench/benchmark.py` records `workloads_total`
  and `selected_workload_ids`; `summary_record` passes only when deploy
  evidence, `passed == total == workload_count == workloads_total`, the 12
  frozen non-composite ids, `headline_workloads >= 1`, a positive geomean, no
  skipped composite, a 64-hex workload hash, and an eligible passed row all
  hold. The linter mirrors the rule and checks the hash against the readable
  workload path. An eligible `--only` subset or a zero-headline run is
  PARTIAL; a full 13-row single-call suite is also PARTIAL because the
  composite is skipped.
- **BS-11 fold association**: the kernel now performs two separate
  `total = total + _tf32_trunc(...)` adds per quad in model order; the probe's
  wide-exponent control selects sequential (512) over pairwise/grouped
  (2,048).
- **BS-12 aggregate evidence class**: `aggregate_record` emits PASS only for
  deploy+production+meets, NO-GO only for deploy+production+miss, and PARTIAL
  otherwise. The linter rejects non-deploy PASS/NO-GO and NO-GO on a
  non-production plan.
- **BS-13 evidence consistency**: docs quote the committed v5 probe values and
  the regenerated `bench/results.jsonl` hash; earlier probe values are
  labelled superseded.
- **BS-14 chunk identity**: `hostname` is in `CHUNK_IDENTITY_KEYS` and the
  six-key comparison is unconditional; the fake multi-chunk benchmark refuses
  missing and different hostnames.
- **BS-15 aggregate memory defect**: `_bind_deployed` captured the mutable
  `inputs` dict, so `inputs["baseline_launch"]` created a reference cycle that
  pinned each trial's 8.453 GiB until a later GC; the aggregate OOMed at chunk
  14. The closure now captures `q`, `kv`, `weights`, `starts`, and `ends` as
  locals. `bench/test_timed_path.py` statically rejects capturing `inputs`.

## Verification (round 6)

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
bench/test_result_schema.py                   -> 36/36
bench/test_timed_path.py                      -> 22/22
bench/epilogue_contracts.py                   -> 16/16
bench/test_aggregate_run.py                   -> 13/13
bench/test_kernel_fold.py                     -> 11/11
scripts/candidate_route_audit.py --self-test  -> 18/18
scripts/candidate_route_audit.py --path solution -> PASS
scripts/check_results.py --self-test          -> 68/68
bench/benchmark.py --dry-run                  -> exit 0; lint PASS
scripts/check_results.py bench/results.jsonl  -> PASS
```

## Remaining blockers

- **Formal C550 Gate 1**: the C550 deployment container/wheel, physical slot,
  128K trace/counter, operator-category decision, production block tables, and
  the C550 `E_baseline_oracle`/tolerance are missing. The C500 records are
  NON-DEPLOY only.
- **BS-16 performance follow-up**: the candidate reloads K per query row and
  the measured aggregate wall speedup is 0.6960, below the 1.5 target. The
  next performance step is cross-row K reuse / candidate-block grouping or an
  equivalent tiling change; the Gate 1 A/B speedup cannot pass before it.
- Gate 0.5 and Gate 2/3 remain BLOCKED as listed in the gate ledger.
