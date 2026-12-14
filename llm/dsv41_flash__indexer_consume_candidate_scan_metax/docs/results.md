# Results and gate ledger — GAP-IDX-01 candidate-only consume score

Status: **CPU lane complete; C500 NON-DEPLOY functional smoke PASSED after the
route/oracle correction. Round 7 fixed the fallback timed path, measured the
best correct tail at 1.5680 wall / 1.5695 event against the 2.0x target, and
recorded a roofline-backed C500 performance NO-GO; rounds 8-9 implemented and
measured the tile-major CSR, which is correct but loses at 0.1653 wall (best
tile) because every entry still issues a q load. The tile-major 16-chunk
aggregate is 0.1483 wall. Formal C550 Gate 1/2/3 remain BLOCKED.**
The only GPU measurements are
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
| C500 NON-DEPLOY functional + performance characterization | **NO-GO (performance, non_deploy)** | route pinned (`resident_kv256`); pinned emulation matches baseline; corrected candidate PASSED the eligible rows at the frozen tolerance. Best correct tail (BN=256/BM=4, original slot order, round-7 code `251d5745`): **1.5680 wall / 1.5695 event** (2,535.9 vs 3,980.0 us, 7 trials); the sorted-block schedule with direct slot scatter is 0.6805 because the sort costs 0.40 ms and the scatter adds ~3 ms. Round 9 tile-major CSR is correct but **0.1653 wall** (best ROW_TILE 512; q tile fits L2, but 8.0 GiB logical q loads remain); its 16-chunk aggregate is event 0.1478 / wall 0.1483 (PARTIAL, non-deploy), recorded in the round-9 section. Round 10 added the two-dimensional bucket-window tile: it is correct but 1.1896 wall (kernel 2,336.5 us, schedule 996.4 us), so the bucket sort + permutation overhead exceeds the ~18% kernel gain, and its production 16-chunk aggregate is **0.6931 wall** because the sorts grow to ~10.3 ms per 8,368-row chunk; the final-code identity per-row tail is 1.5548 wall / 1.5653 event (7-trial winner 1.5561 wall); the 16-chunk production `lc>=70k` dispatch is 1.3457 wall (candidate-side; policy estimator 1.3468, hard-eligible oracle 1.3471), within 0.1% of the oracle and below 1.5. Both the per-row and one-dimensional tile-major designs miss the 2.0/1.5 targets; ~3.75 TB/s is the sustained L2 read demand at the 1.5x aggregate target, a target-demand estimate rather than a measured hardware ceiling. Roofline: copy 1,360–1,436 GB/s, K-load-only 1.21–1.35 ms measured with L2 reuse (not a pure HBM floor), full kernel 2.18–2.50 ms. This is a C500 diagnostic NO-GO, not a C550 promotion decision |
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
consistent with streaming the candidate K logical load volume per query row at roughly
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
2,495.2 us (original contiguous). The candidate's 2.15 GB K logical load
volume has a ~1.5 ms copy-bandwidth estimate; the measured 1.21–1.35 ms
load-only kernel benefits from L2 reuse and is not a pure HBM floor. The exact
fold adds ~0.96–1.15 ms. Per-row random block tables have only ~12.5% overlap;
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

Round-8 evidence:

- `runs/c500_smoke/tail_r8_bm512/idx01_r8_tail_bm512_final.jsonl` sha256
  `b9642f6c4e4eff3beb56ffbf9f13523ea854950c77ff643cba8f6e5920c8f67b`;
  log `d9d801dc162d8eff1e5e858b36ba5d319e5c9a9d00854d8adede3c37a6b2d038`;
  manifest `f2640cb208dc7f64eb20bf0b1e9ffd6f3187d965c92f1740ca9e784cc961787a`.
- `runs/c500_smoke/edge_r8_final/idx01_r8_edge_final_7_v2.jsonl` sha256
  `64976f4fd5a41d1bf33b974ec2e3006c46a29f621274a0d03e10dd90ee9f3208`;
  log `788c497c6503f01a7d95880578f018aee6d05f25a90acf47b66cdb12cdee0f2f`;
  manifest `fe7c3cb4e3c117d37ac45941e8d98f5e50cfd9c052a3d6abb1b9d0653f2b6c18`.
- `runs/c500_smoke/rows_r8/` per-row and block-major 5/6/7-row probes; manifest
  `9550e1781eefd8c596e9a4f0137cea9c1b2bde5a043efe260978d1fdae3e989d`.
- `runs/c500_smoke/aggregate_r8_bm512/idx01_r8_aggregate_final.jsonl` sha256
  `64abe774a94d2cef1dc98657bfecbdf6ba980f2fd07329168834cc1bc4564a05`;
  log `a36261f7a45feacd3c1b14dad7be87be541d17a3ea4e3f2621b337a9977fc895`;
  plan `e0c23a9719ae60db7c607ce1a20b8290a38036349a6ed74f5bbc256d7000778f`;
  manifest `b6b3de498f1e71f0be89ed244b1f62503c454b486afde92802a8a98718cf9edd`.
- `runs/c500_smoke/roofline_r8/idx01_r8_roofline.json` sha256
  `e6a51c2c8a42683c6eaacad4ad1dcef33da1ff69d42860140ff0c5d3cbac925e`;
  log `ede24b24b27cc138d17579b9592b9d140982a52ec3b67b86e4ab085c8e68642d`;
  manifest `6796914f213af43b158ba5490aefc35547bda3199a714ca818e6337fb403ac40`.


The performance verdict against the plan targets is therefore **NO-GO**
(round-7 code `251d5745`: tail 1.5680 wall / 1.5695 event < 2.0, aggregate
1.2458 wall; the final-code reruns are in the round-10 section). This is a C500
NON-DEPLOY diagnostic; the formal C550 Gate 1/2/3 remain blocked. Round 9
implemented and measured the tile-major CSR: the q tile fits L2, but every
entry still issues a 4 KiB q load (835.9 GB logical q across the aggregate;
tail 8.0 GiB), and the tiny `DOT_M=16` MMA shape keeps the kernel at ~22.7 ms.
One-dimensional tile-major is rejected (tail 0.1653 wall, aggregate 0.1483
wall); a two-dimensional q/K tile with sparse membership (or production
block tables) would be a new design.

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
`b170975feaa186b7c64363b7ddbd10b8dc6d6ef4f89bd4ebf11f06c2b4e0b4d2`) has
`event = dry_run`, `measurement_status = cpu_only`, `gate_status = BLOCKED`,
`missing_item = "coordinator GPU recovery and physical slot; 128K long1
trace/counter"`, `workload_count = 13`, a validated workload hash, artifact
hashes, versions, the dispatch table below, and an `adapter_window_contract`
block for all 13 workloads. It has no timing or speedup field. The linter
accepts it; the linter self-test passes 87/87.

A non-dry-run invocation without the assigned-slot environment writes a
`blocked` record and exits 2 before importing torch. The preflight enforces
`KDA_GPU_SLOT_ASSIGNED=1`, `KDA_GPU_ID`, `REMOTE_GPU_ID == KDA_GPU_ID`, a
single `CUDA_VISIBLE_DEVICES` token equal to the id, and
`MACA_VISIBLE_DEVICES` equal when set. Both preflight negatives were recorded
and lint clean.

## Candidate/fallback dispatch table (from the dry-run)

The table is path-derived, not just the hard gate: `hard_eligible` is
`candidate_eligible(lc_max, block_size, n_blocks, 1)`, and the production
performance policy applies `KDA_CANDIDATE_MIN_LC=70,000` (an environment
override is recorded in the `min_lc` column). `fallback_dispatch` is a
hard-eligible request below the policy threshold; `fallback_ineligible`
fails the hard guard. The stdlib preflight and the measured adapter call the
same `dispatch_decision`, and the dry-run linter validates the path
invariants.

| workload | path | candidate | fallback | hard_eligible | aggregate | lc_max | n_blocks | min_lc |
|---|---|:---:|:---:|:---:|:---:|---:|---:|---:|
| tail_lc131k_m1024_b512m | candidate | yes | no | yes | no | 131072 | 2048 | 70000 |
| tail_lc131k_m4096_b2g | candidate | yes | no | yes | no | 131072 | 2048 | 70000 |
| chunk_late_ramp_m1024 | candidate | yes | no | yes | no | 131072 | 2048 | 70000 |
| chunk_first_elig_ramp_m1024 | fallback_dispatch | no | yes | yes | no | 33472 | 2048 | 70000 |
| chunk_aggregate_8k | candidate | yes | no | yes | yes | 131072 | 2048 | 70000 |
| boundary_lc32768_m4096 | fallback_dispatch | no | yes | yes | no | 32768 | 2048 | 70000 |
| boundary_below_lc32767 | fallback_ineligible | no | yes | no | no | 32767 | 2048 | 70000 |
| fallback_lc15360 | fallback_ineligible | no | yes | no | no | 15360 | 1920 | 70000 |
| fallback_8k_tail_lc8384 | fallback_ineligible | no | yes | no | no | 8384 | 1048 | 70000 |
| edge_m1_lc131k | candidate | yes | no | yes | no | 131072 | 2048 | 70000 |
| edge_short_rows_lc131k | candidate | yes | no | yes | no | 131072 | 2048 | 70000 |
| edge_partial_newest_block | candidate | yes | no | yes | no | 131069 | 2048 | 70000 |
| edge_padded_blocks | candidate | yes | no | yes | no | 131072 | 2048 | 70000 |

The `chunk_aggregate_8k` row is composite and is skipped by a full-suite
single-call benchmark with a recorded `skipped_composite` list (an explicit
`--only` on it exits before allocation). Its per-chunk rows are measured by
`aggregate_consume.py --run`.

## Round-0 frozen inputs and artifact hashes (snapshot)

These are the round-0 snapshot hashes; later rounds' measured artifacts and
manifests are recorded in `docs/process.md` and the per-evidence
`SHA256SUMS` files. The current dry-run `bench/results.jsonl` hash is the
b170975f value above.

- Workloads: `bench/workloads.json`,
  sha256 `38b1960ef829168749883e9e9492e92e43639d84aadca962ad03443a94ab4b31`
- `bench/correctness.py` (pinned route contracts):
  `d0ae7e1a64bea1faa97015d6af354976fb4a1c6e1d57042963350ffdee7937dd`
- `bench/epilogue_contracts.py`:
  `a3bae1dd50c2b6c0b0cc715cad0a7f4d3a467e85de16db7e4ba25e31c8f94db9`
- `bench/adapter.py`:
  `1cbb92759975f774301326ed9cb594875d9296b911739b539b055ea710a919aa`
- `bench/candidate_launch.py` (correctness vs timed fallback factories):
  `21831b73845c7f3b52e395282fb71339708adbecde04024dfd8472408cc0e064`
- `bench/candidate_index.py` (sorted-block + tile-major CSR reference):
  `40bcd07b82385df4f1b0a5ee3efea2bc051e74d0c725b50756eb9b30fc573f54`
- `bench/result_schema.py`:
  `ec270589e2d1840038ee2ad357af999c9ac42885be09ddc77b0f67ae44ea1476`
- `bench/aggregate_consume.py`:
  `821ec8b5edfa928833411bcc28574de22c782acfa07793202e75f6f4348c8473`
- `bench/benchmark.py`:
  `7ea88354c2a3fe10c01d70fbf6b7c568108ea13f582b98e7d8c758881086d48a`
- `bench/test_result_schema.py`:
  `37e8f1d64c06c63d8258b1233bc8cf5d3d8c542ef5440dea1d4d7de4ede83aa7`
- `bench/test_timed_path.py`:
  `767af48d6e8e61b52667bdee337c47b0c4855043a851f006454116d5f7772885`
- `bench/test_aggregate_run.py`:
  `4272cfd0d1fe298caede0e3b03e480408543ad08d5e4ed8420af3fdbc919f75a`
- `bench/test_kernel_fold.py`:
  `e15b7120bd13c8bbc4fd5f916848e27e0fc78316cfbcbd29a7ba94631e951511`
- `bench/test_candidate_index.py`:
  `453ff4ac649a2d4437a95fcc77782444fda1bf3cb5f4f3a805d24c8642d8df6f`
- `bench/test_block_major.py` (block-major static checks):
  `d22d37533488998282fe400da038258026d74e079a58e03c62db61a6e349bbbd`
- `solution/candidate_scores.py` (pinned fold + per-row/block-major kernels):
  `a99b49c0cc658136e21d4993caf173867835471e46c459e3f89e56f77be96a8b`
- `solution/contract.py`:
  `b20e42539401fc16ec3e1e3a2faaa5b35e83fadb392d8eea0e7c1cb1e9b67c3a`
- `scripts/check_results.py`:
  `6dde29232498e6b1156bd761ab888ac4f727c1e1902bc146b410e883475aab8b`
- `scripts/epilogue_probe.py`:
  `92eda30fc9bb8337186f261a71106c211ac974e8efb7f986835c6d93a89f86be`
- `scripts/perf_roofline.py`:
  `93a214747c865e3a8208a63573523ae2ff2088ab252ae4821c4914b5456f6a44`
- `bench/results.jsonl`:
  `b170975feaa186b7c64363b7ddbd10b8dc6d6ef4f89bd4ebf11f06c2b4e0b4d2`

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

## Round-8 harness and kernel changes (CPU-verified + C500 NON-DEPLOY)

- **BS-20**: the per-row `_candidate_kernel` computes
  `wrow = tl.minimum(row, rows - 1)` and uses it for the fold and non-fold W
  loads; the block kernel does the same. `bench/test_block_major.py` rejects a
  raw `W + row * H` load. The C500 row-count probe compares all rows at
  `rows=5/6/7` against the deployed oracle; both per-row and block-major
  PASSED with `max_abs 0.0625`, zero invalid/tolerance/multiset failures
  (`runs/c500_smoke/rows_r8/`).
- **BS-18 block-major CSR**: `build_block_major_schedule(blocks, row_tile)`
  enumerates valid `(row, block-column)` pairs, stable-sorts
  `block*n_tiles + row//row_tile`, and emits a compressed active-key CSR
  (`offsets[n_segments+1]`, `seg_block`, `seg_tile`, `entry_row`,
  `entry_col`). The literal `n_blocks*n_tiles+1` shape in the contract was
  wrong because `blocks` stores KV block ids (0..lc/8-1), not candidate column
  indices; a dense table would allocate 16,384 x n_tiles segments. The
  `_block_major_kernel` grid is `(n_segments,)`; it loads the K tile once per
  segment, prefills `OUT` with `-inf` inside the timed closure, applies the
  exact pinned fold/scale, and stores with an int64 address to the original
  candidate slot. CPU reference/tests: `test_candidate_index.py` 28/28,
  `test_block_major.py` 70/70, `test_timed_path.py` 37/37,
  `test_kernel_fold.py` 16/16. **Round 9 supersedes this block-first key** with
  the tile-major key; the round-8 block-first code `dabd3e4d` measurements
  (0.1570 tail / 0.1240 aggregate) are historical block-first evidence, not
  the tile-major design verdict.
- **BS-19 wall evidence**: result records carry `baseline_wall`/
  `candidate_wall` Stats, `candidate_effective_wall_us`, and `wall_speedup`;
  the linter checks the wall ratio, fill, and fallback-zero rules
  (77/77). The final-code 64-row edge with all rows compared is PASSED at
  event 1.6819 / wall 1.6541 (`runs/c500_smoke/edge_r8_final/`).

### Block-major performance (C500 NON-DEPLOY, GPU 5)

Tail `tail_lc131k_m1024_b512m`, 7 trials, 256 stratified rows:

```text
ROW_TILE 512 : PASSED event 0.1557 / wall 0.1570
               schedule 2149.9 us, fill 57.9 us, kernel 23574.3 us
               baseline 4004.1 us (event), 4054.2 us (wall)
ROW_TILE 1024: 0.1487 / 0.1501 (1-trial screen)
ROW_TILE 2048: 0.1487 / 0.1501 (1-trial screen)
DOT_M 8      : 0.1479 / 0.1493 (1-trial screen)
```

The block-major schedule is not a tuning miss. On this tail the CSR has
2,097,152 entries and ~32,768 active `(block,row_tile)` segments at
`ROW_TILE=512`; the modeled traffic is 8.0 GiB of q loads (4 KiB per entry)
plus 32 MiB of K loads (1 KiB per segment). Per-row order instead reads a
4 MiB q table and streams the 2.0 GiB candidate K logical load volume. The
8 MiB L2 holds q (4 MiB) but not the 16 MiB unique K bytes, so the block-major kernel is
dominated by q/L2 traffic and a tiny `DOT_M=16` MMA shape. The measured
23.5 ms kernel is ~9x the per-row 2.5 ms and ~5.9x the deployed 4.00 ms; the
64-row block-major edge is correct but 0.1157/0.1201. The one-dimensional
block-major schedule is rejected by measurement.

### C500 16-chunk aggregate

The block-major aggregate (`ROW_TILE=512`, 7 trials, 256 stratified rows) is
recorded in `runs/c500_smoke/aggregate_r8_bm512/`:

```text
event_speedup 0.12354395565191925
wall_speedup  0.12403619671105623
target 1.5, meets False, gate PARTIAL, evidence non_deploy, gpu_arch C500
chunks 16, eligible 13, production True
correctness_rows 256, policy stratified_first_last, trials 7
block-major traffic: entries 204,076,194; segments 2,107,568
  q 835,896,090,624 B (~778.5 GiB); K 2,158,149,632 B (~2.01 GiB)
  stores 6,530,438,208 B; L2 8,388,608 B
```

The first eligible chunk (`chunk8k_c03_lc33472`) is representative: event
0.0631 / wall 0.0638, kernel 179.8 ms, schedule 11.9 ms, 14,998,358 entries /
63,096 segments vs a 12.1 ms deployed baseline. The aggregate is 10x below
the per-row 1.2458 and 12x below the 1.5 target; this is the measured
one-dimensional block-major design failure, not a tuning gap. The verdict is
a design-complete C500 NON-DEPLOY NO-GO; no C550 claim.

### Roofline/profile (round 8)

`runs/c500_smoke/roofline_r8/idx01_r8_roofline.json` asserts GPU 5 identity
before timing and records idle 0% / 866 MiB before and 0% / 1,441 MiB after;
it has `no_go=true`:

```text
copy 1 GiB: 784.1 us -> 1369.3 GB/s (read+write)
stable sort 394.2 us (one-shot 400.4); block-major CSR build 2220.3 us
K-load-only 1210.5 us; baseline 4011.5 us
best per-row kernel 2500.7 us (1.6041 vs baseline)
block-major kernel 23540.2 us; effective 25760.5 us; 0.1557 vs baseline
torch.profiler _block_major_kernel 70264.8 us / 3 calls = 23421.6 us/call
L2 8 MiB: q table 4 MiB fits; unique K 16 MiB does not fit
```

This is the quantitative design result: the 4 MiB candidate q table is
reloaded once per entry (8.0 GiB on the tail), while the 32 MiB K segment set
is reused; the tiny `DOT_M=16` MMA shape and q/L2 traffic dominate. Copy,
load-only, and profiler times are measured; q/K counts are modeled from the
schedule because MACA exposes no hardware counters.



## Round 9 — tile-major CSR and q-tile/HBM accounting

Round 8 sorted by `block*n_tiles + tile`, which is block-first; the round-8
review rejected that traversal because all blocks for one row tile were not
adjacent, so the q tile could not stay in L2. Round 9 changes the key to
`tile_idx * key_bound + block` (`key_bound = max(block)+1`), keeping the
compressed active-key CSR and exact kernel. CPU tests
`test_candidate_index.py` 28/28 and `test_block_major.py` 70/70 include the
four-row/four-block/two-tile adjacency case that fails on the old key.

### Tile-major tail grid (C500 NON-DEPLOY, GPU 5, 7 trials, 256 stratified)

```text
ROW_TILE 512 : PASSED event 0.1632 / wall 0.1653
               schedule 2085.1 us, fill 56.8 us, kernel 22719.2 us,
               effective 24804.4 us; entries 2,097,152 / segments 32,768
ROW_TILE 1024: PASSED event 0.1504 / wall 0.1522
               schedule 2208.3 us, fill 56.8 us, kernel 24603.4 us
ROW_TILE 2048: PASSED event 0.1490 / wall 0.1507
               schedule 2193.4 us, fill 57.6 us, kernel 24589.8 us
```

All variants compare 256 stratified rows, `max_abs 0.125`, 4,194,304 cells,
zero invalid/tolerance/multiset failures. Best tile: 512. `DOT_M=8` is not
retained; it is excluded from this authoritative grid.

### Tile-major roofline

`runs/c500_smoke/roofline_r9/` (`no_go=true`, task `00faef5f…`):

```text
copy 1 GiB: 789.2 us -> 1360.5 GB/s (read+write)
stable sort 403.7 us (one-shot 415.5); tile-major CSR build 2211.8 us
K-load-only 1213.1 us; baseline 3967.5 us
best per-row kernel 2499.2 us (1.5875)
tile-major kernel 22670.3 us; effective 24882.2 us; 0.1595
traffic: q logical 8.0 GiB; q tile 2 MiB fits L2; q table 4 MiB fits L2;
         modeled HBM q 4 MiB (q_table_once); K unique 16 MiB does not fit
```

The tile-major key improves tail wall from 0.1570 to 0.1653 but cannot change
the issued-load count: 2,097,152 entries × 4 KiB q = 8.0 GiB of logical q
loads. The q tile now fits L2, so the modeled HBM q term drops to the 4 MiB q
table; the 16 MiB unique K bytes still exceed the 8 MiB L2. The measured
kernel remains ~22.7 ms, ~9x the per-row 2.5 ms.

### Tile-major 16-chunk aggregate

`runs/c500_smoke/aggregate_r9_t512/` (7 trials, 256 stratified rows,
`ROW_TILE=512`):

```text
event_speedup 0.1477587437353298
wall_speedup  0.14832880579438584
target 1.5, meets False, gate PARTIAL, evidence non_deploy, gpu_arch C500
chunks 16, eligible 13, production True, task 00faef5f…
q logical 835,896,090,624 B; q tile 2,097,152 B (fits L2)
q table 434,044,928 B (per-chunk sum; q_table_fits_l2 false)
modeled HBM q 434,044,928 B (q_table_once); unique K 138,919,936 B
K segment bytes 2,158,149,632; stores 6,530,438,208; L2 8,388,608
```

The first eligible chunk (`chunk8k_c03_lc33472`) is 0.0742 event / 0.0747
wall, kernel 152.7 ms, schedule 10.3 ms vs a 12.2 ms deployed baseline. The
tile-major key improves the aggregate over block-first (0.1240 → 0.1483) but
remains 10x below the 1.5 target. Even with a perfect q-tile L2 hit, the
kernel still issues 204,076,194 × 4 KiB = 835.9 GB of logical q loads; at the
target candidate time (baseline/1.5 = 222.6 ms) that would require a
target-demand estimate of ~3.75 TB/s of
sustained L2 read bandwidth (per-chunk range 2.43–7.97 TB/s, median 3.77).
The design is rejected by measurement; a two-dimensional q/K tile that loads
q once per tile and reuses it across blocks is a new design.

Round-9 evidence (all C500 NON-DEPLOY, task `00faef5f…`):

- `runs/c500_smoke/tail_r9_tiles/idx01_r9_tail_t512.jsonl` sha256
  `f2b699e17bff7a8164668703c309c631a3822ba7ccc896aa774e760095483057`;
  1024 `a8a6132254cd020e1adf3cb6049b776cf23d62eac8769424c260b27f553cf79e`;
  2048 `884f38cc7de9ec9b8bdda4e7855e036488fc72058e0b23d675588f448aaab6fb`;
  manifest `9d6890dc7ab414ff61e141a2dca90d8171d5db0f7a5859d19bd188bc2a95d3ad`.
- `runs/c500_smoke/roofline_r9/idx01_r9_roofline.json` sha256
  `a5a064fd95bc0eaac74ee5baa121c7b0add695c8d824e6f73127c8094896d101`;
  log `95426a148f148b90a5089554562f26e3c0d96756e50a7146b51d3e55a2325039`;
  manifest `85e147ff3e37d7bbbbc70b630e00a0e100408649899ebaed2295f109735bfe50`.
- `runs/c500_smoke/aggregate_r9_t512/idx01_r9_aggregate_t512.jsonl` sha256
  `12c0d129cdbd7adc463686dbb8f633c22f3e31bb4de34df817e23b08e1f5425f`;
  log `b9e3e3ce5df2d7e7237e8b82b8431f9ccfe1027e22a3e157a4ce0b309933fc98`;
  plan `e0c23a9719ae60db7c607ce1a20b8290a38036349a6ed74f5bbc256d7000778f`;
  manifest `a9197f24e61facae13c24c8bf591a72b2518134bef27a7a7957411ddbbb90264`.

## Verification (round 9)

Local workstation (Python 3.12.3, stdlib only) and the C500 container
(`/opt/conda/bin/python -I`):

```text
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
scripts/candidate_route_audit.py --path solution -> PASS
scripts/check_results.py --self-test          -> 77/77
```

The new C500 records lint clean:
`runs/c500_smoke/tail_r8_bm512/idx01_r8_tail_bm512_7.jsonl`,
`runs/c500_smoke/edge_r8_final/idx01_r8_edge_final_7.jsonl`, and
`runs/c500_smoke/rows_r8/*.jsonl`. All are `evidence_class=non_deploy`,
`gpu_arch=C500`; no C550 claim.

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

## Round 10 — two-dimensional q/K window tile (final code)

Round 10 implemented the remaining design: a bucket-sorted per-row K window
(`bucket_shift=8`, 256 KV blocks = 2,048 positions = 256 KiB) with q loaded
once per row per BN window, tile-major launch order so each row processes its
bucket-rank window before moving on (cross-row K reuse is exact only when
bucket occupancy aligns; the independent synthetic tables used here align
partially, mean Jaccard ~0.56), and a separate candidate-order permutation
(rank gather). The inverse permutation is a second `argsort` (384.8 us) after
a direct scatter measured 1,006.8 us; the gather permutation is 223.9 us and
a segment scatter is 4,188.0 us, both rejected.

Final-code C500 NON-DEPLOY tail (`tail_lc131k_m1024_b512m`, 7 trials, 256
stratified, GPU 5):

```text
identity per-row BM=4/BN=256/w4/s1: PASSED event 1.5653 / wall 1.5548
  baseline 3983.6 us, kernel 2544.9 us, schedule 0.0, eff 2544.9, max_abs 0.125
window BM=8/BN=256/w4/s1:           PASSED event 1.1933 / wall 1.1896
  baseline 3977.0 us, kernel 2336.5 us, schedule 996.4, eff 3332.9, max_abs 0.125
```

A direct launcher diagnostic measures the window closure at 2,307.2 us with
the exact fold; subtracting the 223.9 us permutation gives a ~2.08 ms compute
kernel, ~18% faster than the identity kernel. The two bucket sorts plus the
permutation consume ~1.2 ms and reverse the gain. The tuning grid (BM 1/2/4/8, BN 64/128/256/512,
warps 2/4/8, stages 1/2/3) finds BN=256/one stage best; BN=256 at two or three
stages fails the 64 KiB shared-memory limit (96 KiB required), and BN=64/128
with stages 2/3 or BN=512 are 2.4–2.6x slower in kernel time than the
BN=256 one-stage config. Warps 2/8 lose. The 2-D window
design is rejected by measurement; the identity per-row order remains the
best correct configuration at 1.5548 wall, below the 2.0 target.

Evidence: `runs/c500_smoke/tail_r10_final/` (identity JSONL sha256
`37fa44c9…b741c5`, window JSONL `d3b52169…58c0d1`). The 16-chunk aggregate on
the final-code identity path is recorded in the round-10 aggregate subsection
and the round-10 summary; the window path is not aggregated because its tail
is slower and its fixed sort/permutation overhead grows with chunk rows.

### Round-10 16-chunk aggregate

The final-code identity aggregate uses the frozen 16-chunk plan (sha256
`e0c23a97…0778f`, 8,368-token chunks, 13 eligible, 105,968 eligible rows),
7 trials and 256 stratified correctness rows on GPU 5. All 16 chunks PASSED;
the aggregate is event **1.241858** / wall **1.241620**, target 1.5,
`meets_target=false`, `PARTIAL`, `non_deploy`, task
`ac2d94b6…f99d`. Per-chunk wall speedups span 0.62–2.05: the candidate wins
only after `lc ≈ 75k` (chunk 8; wall parity 75,312), and the low-lc eligible
chunks drag the aggregate below target.

A post-hoc dispatch analysis (`scripts/dispatch_analysis.py`, an analysis of
the measured chunk medians, not a new run) reports the oracle
`min(baseline, candidate)` wall bound **1.346522** and the best `lc >= T`
threshold (T=70,000) at **1.3464** wall; both are below 1.5. No production
lc threshold with this kernel can meet the aggregate target, so the final
NO-GO does not depend on the missing dispatch path.

Roofline (GPU 5, NON-DEPLOY): copy 786.2 us = 1,365.8 GB/s; K-load-only
1,215.4 us; baseline 3,974.1 us; best per-row kernel 2,514.3 us (1.5806);
window kernel 2,299.1 us + schedule 1,051.9 us = 3,351.0 us (1.1859);
`no_go=true`. Window traffic: q logical 256 MiB, K window 256 KiB, modeled
K HBM 16 MiB, permutation 128 MiB. Evidence:
`runs/c500_smoke/aggregate_r10_ident/` (JSONL sha256 `c4069552…27c35`,
plan `e0c23a97…`; `dispatch_analysis.json` sha256 `331eb9f1…324b5`;
manifest `SHA256SUMS` sha256 `b7ff5f0a…72a8`) and
`runs/c500_smoke/roofline_r10/` (JSON sha256 `9a51f782…0baf`; manifest
`f96741b7…af2d`). The tail manifest is `bac2045e…f93d`.

## Round 11 — per-row grid, production dispatch, window aggregate

Round 11 closes the round-10 evidence gaps on final code (task hash
`9809affc…`): the identity per-row tuning grid, the host-side
`KDA_CANDIDATE_MIN_LC=70,000` performance dispatch, the window 16-chunk
aggregate with end-to-end traffic, and the cross-row bucket-alignment /
BN-tile-vs-bucket model correction.

### Identity per-row tuning grid (final code, 3 trials)

16 configs on the frozen 131K tail, GPU 5, 256 stratified rows. Event
speedups: BM=4/BN=256/w4/s1 **1.5638** (2,545.9 us), BM=8/BN=256 **1.5542**,
BM=2 **1.5153**, BM=1 **1.4502**, warps 8 **0.9421**, BM=8/BN=64
**0.8003**, warps 2 **0.7018**, BM=2/BN=512 **0.6798**, BM=4/BN=512
**0.5988**, BM=8/BN=128/s2 **0.5927**, BN=128/s3 **0.5815**, BN=128/s2
**0.5754**, BM=4/BN=64/s2 **0.5657**. BN=256 stages 2/3 fail with
`Required 98304 > 65536` shared memory; BN=1024 fails with
`Required 131072 > 65536`. The winner is unchanged; its 7-trial rerun is
event **1.5616** / wall **1.5561** (candidate 2,539.5 us, `max_abs 0.125`).
Evidence `runs/c500_smoke/tail_r10_identity_grid/` (manifest
`5e27e55d…d163e`) and `runs/c500_smoke/tail_r11_winner/` (JSONL
`c8160955…a736a`, manifest `b1de88b1…8106`).

### Production dispatch aggregate (final code, 7 trials)

`KDA_CANDIDATE_MIN_LC=70,000` (host-side scalar `lc_max`, with the hard
`candidate_eligible` guard kept separate) marks 8/16 chunks and 64,128 rows
candidate: c00–c02 are `fallback_ineligible`, c03–c07 are
`fallback_dispatch` (hard-eligible but below the threshold), and c08–c15 run
the candidate. Measured aggregate: event **1.346492** / wall **1.345747**
(target 1.5, `meets_target=false`, PARTIAL, non-deploy C500, task
`9809affc…`, plan `28f8b3ef…`).

Per-regime wall times (microseconds) and wall speedup; the right-hand time
is the candidate-side sample (for fallback rows it is the harness
re-measurement of the deployed path, not the baseline arm):

| chunk | lc_max | path | baseline wall | candidate-side wall | candidate-side S |
|---:|---:|---|---:|---:|---:|
| 0 | 8,368 | fallback_ineligible | 2,651.6 | 2,624.5 | 1.0103 |
| 1 | 16,736 | fallback_ineligible | 4,858.0 | 4,878.3 | 0.9958 |
| 2 | 25,104 | fallback_ineligible | 9,115.9 | 9,208.1 | 0.9900 |
| 3 | 33,472 | fallback_dispatch | 12,012.9 | 12,096.9 | 0.9931 |
| 4 | 41,840 | fallback_dispatch | 11,726.1 | 11,750.7 | 0.9979 |
| 5 | 50,208 | fallback_dispatch | 17,937.4 | 17,877.0 | 1.0034 |
| 6 | 58,576 | fallback_dispatch | 14,379.4 | 14,405.2 | 0.9982 |
| 7 | 66,944 | fallback_dispatch | 18,678.8 | 18,706.8 | 0.9985 |
| 8 | 75,312 | candidate | 26,835.4 | 19,863.5 | 1.3510 |
| 9 | 83,680 | candidate | 20,356.7 | 19,934.5 | 1.0212 |
| 10 | 92,048 | candidate | 32,777.4 | 20,136.0 | 1.6278 |
| 11 | 100,416 | candidate | 35,725.5 | 20,172.8 | 1.7710 |
| 12 | 108,784 | candidate | 26,549.6 | 20,244.9 | 1.3114 |
| 13 | 117,152 | candidate | 41,625.0 | 20,318.7 | 2.0486 |
| 14 | 125,520 | candidate | 34,827.3 | 20,407.3 | 1.7066 |
| 15 | 131,072 | candidate | 21,269.6 | 13,577.6 | 1.5665 |

The eight candidate chunks run at weighted wall speedup **1.5516**, while
the plan work model requires S **1.8214**
(`eligible_work / (full_work/1.5 - ineligible_work)`) to reach the 1.5
aggregate, so the production dispatch misses. Three estimators are reported
explicitly: the record's **candidate-side** aggregate wall **1.345747**
(fallback chunks use the candidate-arm re-measurement), the production
**policy** estimator at the recorded `dispatch_min_lc=70,000`
(deployed baseline for `fallback_*` chunks, candidate arm for `candidate`
chunks) **1.346772**, and the hard-eligible **oracle** (per-chunk min over
both arms, hard-ineligible chunks on the baseline) **1.347103**. The
hard-eligible `lc` table is 50k **1.346808**, 60k **1.346619**, 70k
**1.346772**, 80k 1.309657, 90k 1.307475, 100k 1.245350, 110k 1.150806.
The first hard-eligible wall win is `lc=50,208` (1.0034, single-sample
noise); the first consistent win is `lc=75,312` (sustained >1.01), which is
why the 70k default keeps the sub-threshold chunks on the deployed path. No
`lc` threshold reaches 1.5. The record was regenerated metadata-only
(`production=true`, `hard_gate_plan=false`, `dispatch_min_lc=70000`) from
the same chunk JSONLs; timings and run ids are unchanged. Evidence
`runs/c500_smoke/aggregate_r11_dispatch/` (JSONL sha256
`9061cdfd…6ca2f`, plan `28f8b3ef…`, `dispatch_analysis.json` sha256
`ea26eaf2…ac6a`, manifest `9b616eba…b991f`).

### Window aggregate (final code, 7 trials)

Frozen hard-gate plan (13 eligible chunks, 105,968 rows), window
BM=8/BN=256/w4/s1, `KDA_CANDIDATE_MIN_LC=0`, 7 trials/256 stratified.
Aggregate event **0.692260** / wall **0.693067** (PARTIAL, non-deploy C500,
task `9809affc…`, plan `e0c23a97…`). The 13 window chunks run at weighted
wall S **0.6822**; the per-chunk schedule is ~10.3 ms (7.1 ms on the
5,552-row last chunk) because the two per-row sorts scale with rows, and
the kernel is 23,187.7–28,560.1 us (effective 33,476.9–38,914.6 us)
against baselines of 12,094.5–41,544.2 us. The 1,024-row tail's 1.19 does
not extrapolate: the end-to-end window path is a measured rejection, worse
than the identity per-row aggregate 1.2416.

Window traffic (`work_model.window_traffic`): 204,076,194 entries; q
logical **27,778,875,392 B** (one 4 KiB q load per row per 256-block
window, 64 windows/row), q table 434,044,928 B does not fit the 8 MiB L2
and is modeled as per-tile HBM (q HBM model 27,778,875,392 B); k logical
**208,974,022,656 B**, k unique/HBM **138,919,936 B** (sweep of
262,144-byte buckets); permutation 13,889,437,696 B, sorted store
6,944,718,848 B. The BN K tile **32,768 B** and bucket **262,144 B** are
recorded separately. The modeled K HBM term is an optimistic lower bound:
it assumes one shared bucket sweep, while actual traffic is higher when
bucket occupancy does not align. Evidence
`runs/c500_smoke/aggregate_r10_window/` (JSONL sha256
`649098c2…479846`, log `bae527fc…13236d`, plan `e0c23a97…`, manifest
`6c63b5e2…7278f`).

### Baseline medians reproduced (final code, 7 trials)

The non-monotonic baseline medians reproduce: c12 **26,549.6**, c13
**41,625.0**, c14 **34,827.3** us in the 7-trial dispatch aggregate, versus
the round-10 identity aggregate 26,486.8 / 41,586.7 / 34,673.9 (within
0.4%); c15 is 21,269.6 vs 21,238.8. The oracle bound is therefore
record-specific but reproducible, and the dispatch verdict does not depend
on it: the measured dispatch is 1.345747. The five `fallback_dispatch`
chunks (c03–c07) stay within ±0.7% of the deployed baseline, and c09 (a
candidate chunk just above the threshold) is 1.02x, so the threshold
choice is not hiding a regression; the candidate only wins consistently
above `lc ~75,312`.

### Cross-row alignment and K-window size

`bench/candidate_index.window_alignment` on deterministic tables: an aligned
table (all rows identical) gives 64/64 exact windows and Jaccard 1.0; the
adapter-like independent draw (1,024 rows × 2,048 blocks from 16,384)
gives **0/64 exact windows**, mean pairwise **Jaccard 0.5622**, **1.9511
buckets per row-window**, and **5.5625 distinct buckets** in the window
union (64-row table: 0.5452 / 1.9568 / 4.6719). The model and docs now say
“within-row bucket grouping; cross-row sharing only when bucket occupancy
aligns; independent synthetic overlap is partial”, not exact sharing.

The 32 KiB **BN K tile** (`bn*128` bytes = 32 blocks × 8 × 128 at BN=256) is
recorded separately from the 256 KiB **bucket**
(`bucket_blocks*8*128`); `_window_traffic` uses the bucket bytes for the
modeled K HBM sweep and records both `bn_k_bytes` and `bucket_k_bytes`.
The `bucket_shift=None` path now sorts by raw block id with padding last and
has behavioral tests; the public `validate_window_schedule` checks the
`rank_of_col`/`order` bijection inverse.

## Remaining blockers

- **Formal C550 Gate 1**: the C550 deployment container/wheel, physical slot,
  128K trace/counter, operator-category decision, production block tables, and
  the C550 `E_baseline_oracle`/tolerance are missing. The C500 records are
  NON-DEPLOY only.
- **Performance verdict (C500 NON-DEPLOY)**: the round-7 code `251d5745`
  corrected per-row aggregate wall is 1.2458 and the best correct tail is
  1.5680 wall / 1.5695 event, below the 1.5/2.0 targets. The round-10
  final-code rerun measures the per-row tail at 1.5548 wall / 1.5653 event
  and the 16-chunk aggregate in the round-10 section. The round-9 tile-major CSR was implemented and
  measured: it reuses K and makes the q tile fit L2, but every entry still
  issues a 4 KiB q row load (8.0 GiB logical on the tail; 835.9 GB across the
  aggregate), and the tiny `DOT_M=16` MMA shape makes it ~22.7 ms vs the
  per-row 2.5 ms; best tail wall 0.1653 and aggregate wall 0.1483. The
  one-dimensional tile-major design is rejected by measurement; at the 1.5
  target the issued q loads alone need a target-demand estimate of ~3.75 TB/s
  sustained L2 read (not a measured hardware ceiling). A
  two-dimensional q/K tiling with sparse membership or production block
  tables would be a new design, not a tuning change. The Gate 1 A/B speedup
  cannot pass before it.
  This is not a C550 promotion decision; the C550 assets remain blocked.
- Gate 0.5 and Gate 2/3 remain BLOCKED as listed in the gate ledger.
