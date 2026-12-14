# Results and gate ledger — GAP-IDX-01 candidate-only consume score

Status: **CPU lane complete; C500 NON-DEPLOY functional smoke PASSED after the
route/oracle correction. Round 7 fixed the fallback timed path, measured the
best correct tail at 1.5695x against the 2.0x target, and recorded a
roofline-backed C500 performance NO-GO; the corrected aggregate is recorded
below. Formal C550 Gate 1/2/3 remain BLOCKED.** The only GPU measurements are
from the coordinator's C500 test host and are labelled
`evidence_class = non_deploy`, `gpu_arch = C500`, MACA 3.10.1.11, driver
2.15.9, torch 2.10.0+metax3.10.1.3. They are **not** C550 Gate 1 evidence or a
promotion basis. The C500 functional-smoke and performance numbers
characterize the harness and the kernel; they do not satisfy the C550 A/B
gate.

## Gate ledger

| gate | status | evidence / missing item |
|---|---|---|
| Gate 0 — CPU source/formula audit | **PASS** | `docs/gap0.md`: deployed identity/call chain, golden formula, gate arithmetic, 128K trace protocol, frozen M grid, conditional GO. The epilogue formula is now route-qualified (see below) |
| Gate 1 Step 0 — legal route probe | **PARTIAL** | mcTriton int8 `tl.dot` bit-exact on xcore1004, no `lds_trans` (`runs/gate1_step0/probe.json`); MCTlassEx/Base inventory on MACA 3.10.0.10 and the coordinator's operator-category decision are pending |
| Gate 0.5 — 128K single-request trace/counter | **BLOCKED** | coordinator GPU service window + `_SCORE_TILE_STATS` counter (owner `indexer_score_stream`); never 8x128K |
| Gate 1 — GPU correctness and standalone A/B | **BLOCKED** | stopped C550 deployment container, physical C550 slot, 128K trace, category decision, production block tables, and the C550 `E_baseline_oracle`/tolerance. The C550 target wheel is not installed on the C500 host |
| C500 NON-DEPLOY functional + performance characterization | **NO-GO (performance, non_deploy)** | route pinned (`resident_kv256`); pinned emulation matches baseline; corrected candidate PASSED the eligible rows at the frozen tolerance. Best correct tail (BN=256/BM=4, original slot order): **1.5695x** (2,535.9 vs 3,980.0 us, 7 trials); the sorted-block schedule with direct slot scatter is 0.6805 because the sort costs 0.40 ms and the scatter adds ~3 ms. The corrected 16-chunk aggregate is recorded in the round-7 section; both it and the tail miss the 2.0/1.5 targets. Roofline: copy 1,436 GB/s, K-load-only floor 1.22–1.35 ms, full kernel 2.18–2.50 ms. This is a C500 diagnostic NO-GO, not a C550 promotion decision |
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

### Measured 16-chunk aggregate (C500, NON-DEPLOY, round 6 — superseded)

> **Superseded by round 7 (BS-17).** This round-6 record timed the fallback
> candidate closure, which ran the deployed call **and** the correctness-only
> `_fill_candidate_from_baseline` gather. Production fallback runs the deployed
> call only. The three ineligible chunks were therefore charged 19.2/30.6/35.1
> ms instead of their ~2.6/4.9/9.1 ms deployed times. The 0.6952/0.6960 values
> below are retained as historical evidence, not as the production-geometry
> measurement. The round-7 corrected aggregate is in the next section.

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

### Round 7: fallback timed path and K-reuse measurements (C500, NON-DEPLOY)

Round 7 fixed BS-17 and implemented the directed sorted-block/BM schedule with
schedule-cost accounting. The fallback **correctness** closure still runs the
deployed call plus the gather so the comparator can check bit identity; the
fallback **timed** closure runs the deployed call only. The 16-chunk aggregate
is therefore a clean production-path measurement, unlike the round-6 record
above.

The best correct tail configuration is original slot order with BN=256/BM=4;
the sorted-block schedule was measured but loses because the stable sort costs
0.36–0.40 ms and the direct slot scatter adds ~3 ms:

| tail run (7 trials, stratified 256 rows) | speedup | kernel / effective |
|---|---:|---:|
| original order, BN=256/BM=4 | **1.5695** | 2,535.9 us / 2,535.9 us |
| sorted blocks, direct scatter, BN=256/BM=4 | 0.6805 | 5,458.4 us / 5,856.3 us (incl. 397.8 us schedule) |

Roofline diagnostics on GPU 5: an earlier 2 GiB copy screen measured 2,990.3
us = 1,436.3 GB/s; the committed roofline artifact measures a 1 GiB copy at
787.5 us (1,363.6 GB/s read+write), schedule 370.7 us (one-shot 377.3 us),
K-load-only 1,213.6 us, best kernel 2,501.4 us, and `torch.profiler`
`_candidate_kernel` 7,472.1 us over 3 calls (2,490.7 us/call); `no_go=true`.
The earlier full-kernel screen measured 2,182.5 us (sorted contiguous) and
2,495.2 us (original contiguous). The candidate's 2.15 GB K payload has a
~1.5 ms streaming floor at the measured copy bandwidth, and the exact fold
adds ~0.96–1.15 ms. Per-row random block tables have only ~12.5% overlap;
BM=4's union is ~7.16 MiB vs four independent 2 MiB payloads (8 MiB), so the
sorted/BM grouping does not create cross-row K reuse and BM=1/2/4/8 were all
~7.2–7.5 ms at BN=64 with direct scatter.

Roofline evidence: `runs/c500_smoke/roofline_r7/idx01_r7_roofline.json` sha256
`48165fa03d2dbee065a8181aca373913a06d1bfae65c3854394bfe7fc7df8ac7`, log
`eb835273d143cc9e581832183ef97b2d45781bb750fb0e1bbffc0b4701c50042`, manifest
`5807ba534812be54c8907235b63eff65dad7a32f5ecc203a458a7068cc0d2ea4`.

The corrected 16-chunk aggregate completed all 16 chunks on C500 GPU 5 with
7 trials per chunk, the collected `first 128 + last 128` stratified
correctness sample, distinct per-chunk run ids, and the six identity keys
matching. The fallback chunks now measure the deployed call only:

| quantity | value |
|---|---:|
| chunks / eligible chunks | 16 / 13 |
| eligible rows | 105,968 |
| full work Σ rows×lc_row | 8,590,000,128 |
| candidate work (16,384 columns on eligible rows) | 2,051,297,672 |
| aggregate work reduction | 4.1876 |
| target aggregate wall speedup | 1.5 |
| required per-call operator S at the target | 1.5291 |
| measured event aggregate speedup | **1.2459** |
| measured wall aggregate speedup | **1.2458** |
| eligible-only event speedup | 1.2620 |
| fallback-chunk event speedup | 1.0037 |
| `meets_target` / gate status | **False** / **PARTIAL** (non-deploy) |

Per-chunk speedups (c0–c2 are corrected fallback chunks; c3–c15 eligible):

```text
c00 0.9902  c01 1.0056  c02 1.0066  c03 0.6483  c04 0.6209
c05 0.9322  c06 0.7448  c07 0.9542  c08 1.3571  c09 1.0280
c10 1.6398  c11 1.7742  c12 1.3235  c13 2.0558  c14 1.7141
c15 1.5728
```

The fallback chunks are now ~1.00 (candidate 2,615.8/4,817.4/9,054.7 us vs
baseline 2,590.2/4,844.5/9,114.1 us), confirming that the round-6 0.6960
distortion is gone. The eligible candidate is 18.5–20.2 ms per 8,368-row
chunk and 13.48 ms for the 5,552-row last chunk; the baseline is
11.6–41.5 ms and 21.2 ms respectively. The aggregate is still below the 1.5
target because the small-lc eligible chunks are slower than the baseline;
the curve crosses parity around `lc ≈ 80–90k`.

The aggregate record is
`runs/c500_smoke/aggregate_r7_orig/idx01_r7_aggregate_orig.jsonl` sha256
`691523fbd91c560b9d508013e168455f582b95236f0f4636954e5f75b951b88e`;
the log is `90e308dfa856ecc8942b4062213e79c79bd091c09ce6596207f1e07ed4d92c67`,
the plan `e0c23a9719ae60db7c607ce1a20b8290a38036349a6ed74f5bbc256d7000778f`,
and the manifest `159618811d05136854049dec0635f90374aff3a98b490fb3b89d2a81e749ea00`.
The 16 per-chunk JSONL records are in the same directory.

Tail evidence is under `runs/c500_smoke/tail_r7/`:
`idx01_r7_tail_orig7.jsonl` sha256
`283331f396bf4cf3fe4fae8de3248f4d83531bf7b65626afc149016915d9bbf9`,
its log `19de46678b6bbc6a56efcc70478f3a210c84d0deb256968f6899900990d0e7a5`,
the sorted control `idx01_r7_tail_sorted7.jsonl` sha256
`039abb77ded80feed5e99c65624c288f8264ff5fabe547b898331396d0099e35`, its log
`ce1a9332c0cbbde5c032aca3d78a6595c7bdf78248e3e76c8b7b286550a2172e`, and the
BM=1/2/4/8 screening records in the same directory with a `SHA256SUMS`
manifest (`d163d1fefb82a4d251775a4dd8d17fd4f90f24ddded047ed76da66c92feef379`).


The performance verdict against the plan targets is therefore **NO-GO**
(tail 1.5695 < 2.0; aggregate below 1.5). This is a C500 NON-DEPLOY diagnostic;
the formal C550 Gate 1/2/3 remain blocked. A block-major sparse schedule that
groups rows by candidate block is the next design, but it needs production
block tables to evaluate realistic cross-row overlap.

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
`afd628cbfbe5b4d2a65d26bf5537e1ac12abb976f153bc78d182eba8435c1938`) has
`event = dry_run`, `measurement_status = cpu_only`, `gate_status = BLOCKED`,
`missing_item = "coordinator GPU recovery and physical slot; 128K long1
trace/counter"`, `workload_count = 13`, a validated workload hash, artifact
hashes, versions, the dispatch table below, and an `adapter_window_contract`
block for all 13 workloads. It has no timing or speedup field. The linter
accepts it; the linter self-test passes 74/74.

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
  `6fc0ac59f8dd348bbe18f63c599397036b1fff87848e94acce4a574d42cabfc2`
- `bench/candidate_launch.py` (correctness vs timed fallback factories):
  `21831b73845c7f3b52e395282fb71339708adbecde04024dfd8472408cc0e064`
- `bench/candidate_index.py` (sorted-block scatter reference):
  `e1001418ade43b2e71d062da2c93568683ca9009c89c70218c9b865a3a665f1b`
- `bench/result_schema.py`:
  `c9fa1c80dc760b2b8988d3436072c4dfdb6f498f617ec70b54732ca65f463df4`
- `bench/aggregate_consume.py`:
  `91da814f4213b81af9130e4e2967c3540c4c3d67e98272a51a5bfa2765b71866`
- `bench/benchmark.py`:
  `c241958fa585650e1580ddccf71b0bcf45bec73fbb624c70569d0b7dc775d7e5`
- `bench/test_result_schema.py`:
  `37e8f1d64c06c63d8258b1233bc8cf5d3d8c542ef5440dea1d4d7de4ede83aa7`
- `bench/test_timed_path.py`:
  `8035fe9d6388e73873421595085739e686ee2f218f00e17b207f15d4f939db30`
- `bench/test_aggregate_run.py`:
  `4272cfd0d1fe298caede0e3b03e480408543ad08d5e4ed8420af3fdbc919f75a`
- `bench/test_kernel_fold.py`:
  `671982418e44cddb27600143eb0e276eeba7119ff96381a6788be7d2cd741a37`
- `bench/test_candidate_index.py`:
  `b9dc1b44bd903cd05e6584fa2f578780eb8398881f0783922b37846d9734991d`
- `solution/candidate_scores.py` (pinned fold + BM schedule kernel):
  `58f94de0ca48a8d646457c73642fa675868a4aa3d2a8ed4c1aac017b7a9ab45c`
- `solution/contract.py`:
  `b20e42539401fc16ec3e1e3a2faaa5b35e83fadb392d8eea0e7c1cb1e9b67c3a`
- `scripts/check_results.py`:
  `a1db345cdbd6b83f90a32ef275b9f367c7a7fbe5b85a2ddf2f8e141088cf3afe`
- `scripts/epilogue_probe.py`:
  `92eda30fc9bb8337186f261a71106c211ac974e8efb7f986835c6d93a89f86be`
- `scripts/perf_roofline.py`:
  `84fd3cd90d1de023b13999a9444ea0e3c7631eafec696b7184b03ad0bf92f0c8`
- `bench/results.jsonl`:
  `afd628cbfbe5b4d2a65d26bf5537e1ac12abb976f153bc78d182eba8435c1938`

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

## Round-7 harness and kernel changes (CPU-verified)

- **BS-17**: `bench/candidate_launch.py` provides separate correctness and
  timed factories; the adapter binds `candidate_correctness_launch` (deployed
  + gather) and `candidate_timed_launch` (deployed only for fallback), and
  `bench/benchmark.py` uses the correctness closure for the initial verdict,
  resets counters, then times the timed closure. Static and runtime spy tests
  are in `bench/test_timed_path.py` (35/35). The corrected aggregate fallback
  chunks measure ~1.00.
- **BS-16**: `solution/candidate_scores.py` builds stable sorted blocks and
  original slot indices, uses a `(cdiv(rows, BM), cdiv(width, BN))` grid and
  the exact `[BN,H]` dot/split-tree/TF32 fold, and accounts for the measured
  schedule cost. `bench/test_candidate_index.py` (18/18) covers the sorted
  slot scatter; `bench/test_kernel_fold.py` (16/16) adds the static SB/SIDX/
  BM/slot-store checks. The best correct configuration for the synthetic
  tables is original order, BN=256/BM=4, with no sort cost.
- **Stratified sampling**: `--correctness-stratified` compares the first N/2
  and last N/2 rows; the sample policy is carried in the result and aggregate
  records. `bench/benchmark.py` uses `row_indices` in the adapter comparator.
- **Linter**: `scripts/check_results.py` (74/74) adds the schedule/effective/
  speedup consistency checks and the fallback-zero-schedule rule.
- **Performance verdict**: best correct tail 1.5695 < 2.0 and corrected
  aggregate wall 1.2458 < 1.5. This is a C500 NON-DEPLOY NO-GO; the formal
  C550 assets remain blocked.

## Verification (round 7)

Local workstation (Python 3.12.3, stdlib only) and the C500 container
(`/opt/conda/bin/python -I`):

```text
bench/correctness.py                          -> 22/22
bench/test_contract.py                        ->  9/9
bench/test_candidate_index.py                 -> 18/18
bench/l2_working_set.py --self-test           -> 19/19
bench/validate_workloads.py --self-test       -> 15/15
bench/compare_selected.py --self-test         ->  7/7
bench/aggregate_consume.py --self-test        -> 28/28
bench/test_result_schema.py                   -> 36/36
bench/test_timed_path.py                      -> 35/35
bench/epilogue_contracts.py                   -> 16/16
bench/test_aggregate_run.py                   -> 13/13
bench/test_kernel_fold.py                     -> 16/16
scripts/candidate_route_audit.py --self-test  -> 18/18
scripts/candidate_route_audit.py --path solution -> PASS
scripts/check_results.py --self-test          -> 74/74
bench/benchmark.py --dry-run                  -> exit 0; lint PASS
scripts/check_results.py bench/results.jsonl  -> PASS
```

## Remaining blockers

- **Formal C550 Gate 1**: the C550 deployment container/wheel, physical slot,
  128K trace/counter, operator-category decision, production block tables, and
  the C550 `E_baseline_oracle`/tolerance are missing. The C500 records are
  NON-DEPLOY only.
- **Performance verdict (C500 NON-DEPLOY)**: the corrected aggregate wall is
  1.2458 and the best correct tail is 1.5695, below the 1.5/2.0 targets. The
  copy/load-only roofline shows the candidate-only per-row K-streaming design
  cannot close the gap on independent synthetic block tables. A **block-major
  sparse schedule** (group rows by candidate block) is the deferred next
  design; it needs production block tables to evaluate realistic cross-row
  overlap and a new kernel. The Gate 1 A/B speedup cannot pass before it.
  This is not a C550 promotion decision; the C550 assets remain blocked.
- Gate 0.5 and Gate 2/3 remain BLOCKED as listed in the gate ledger.
