# Acceptance — qwen3_8b__fused_add_rmsnorm_metax (standalone validation)

## Conditions and provenance

- UTC run stamp: `20261210T152829Z`
- Host / container: `10.201.6.8` / `kezengxiang_sglang`
- Physical GPU: **6** (MetaX C500, PCI `0000:3b:00.0`, UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`); runtime logical `cuda:0`
- Remote staging path: `/tmp/kda-metax/tasks/installed-4d436974cbbe/qwen3_8b__fused_add_rmsnorm_metax` (37 files from `git archive HEAD` of the task subtree; worktree commit `4d43697`, clean)
- Task code hash (`task_code_sha256`, identical for A/A and both A/B runs): `304f9db5015e2a24b72a78de9f2ae774d08ab25d6bb8882b60d994b59435ea81`
- Baseline: binary/API `sgl_kernel.fused_add_rmsnorm` -> flashinfer AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so`
- Candidate: mcTriton in-place fused-add RMSNorm, fp32 accumulation, cached `CompiledKernel.run` dispatch, num_warps rule (2 for 384 <= M < 1024 else 4)
- Packages: torch 2.10.0+metax3.10.1.3; triton 3.6.0+metax3.10.1.3torch2.10; sgl_kernel 0.4.6.post1+maca3.10.1.13.torch2.10.0; flashinfer 0.2.6+metax3.10.1.3torch2.10; mcoplib 0.4.13+g7419a0a.maca3.9.0.31.torch2.10
- Harness: `bench/benchmark.py` 7 trials, 10 warmups, one spawn-isolated worker per workload, common inner-iteration count on both sides, alternating A/B order; Wall = public-call boundary including Python dispatch/launch/sync; Event = same-stream event window

## Runs and run IDs

| Role | Mode | run_id | Outcome |
|---|---|---|---|
| Independent correctness | n/a | n/a | 27/27 rows PASS |
| A/A calibration | AA | `22d08c03a5b24878b1a24be52719bc3c` | 22/22 rows PASS; CALIBRATION |
| A/B repeat 1 | AB | `cb2705b28b2f42cdbc3387a0d5a3fde2` | 22/22 rows PASS |
| A/B repeat 2 | AB | `a165067b5deb463eb46ed88a16a5bfbc` | 22/22 rows PASS |

## Regression floor derived from the A/A samples (before judging A/B)

- Production-row A/A wall speedups: geomean **1.00045**, min **0.99197**, max **1.00538**; event geomean 1.00273.
- Rule (task ledger convention): `floor = trunc2(min_AA_wall_speedup - 0.005)`.
- `min_AA_wall_speedup = 0.991968` -> **floor = 0.98**, frozen before any A/B judgment.
- A/A regimes at that floor: M <= 8 — wall geo 0.9994, event geo 1.0054, calls 6552; M > 8 — wall geo 1.0008, event geo 1.0019, calls 720; no row below floor.
- A/A verdict: CALIBRATION (exit code 2 is the expected calibration outcome, not a failure).

## Formal A/B verdict (two independent full runs)

**VERDICT: PROMOTE** at floor 0.98 — `promote = true`.

| Gate | Result |
|---|---|
| run_complete_and_idle | PASS |
| row_set_complete | PASS |
| no_failed_rows | PASS |
| decode_geomean_above_1 | PASS |
| prefill_geomean_above_1 | PASS |
| no_row_below_floor | PASS |
| independent_retests | PASS |
| comparable_retests | PASS |
| formal_repeat | PASS |

## Regime split (Wall primary, Event secondary)

| Regime | Rows | Calls | AB1 wall geo | AB1 event geo | AB2 wall geo | AB2 event geo | Lower wall geo | Spread |
|---|---|---|---|---|---|---|---|---|
| M <= 8 (decode proxy) | 3 | 6552 | 1.2709 | 1.2779 | 1.2139 | 1.2147 | 1.2139 | 4.691% |
| M > 8 (prefill proxy) | 10 | 720 | 1.6294 | 1.6561 | 1.6008 | 1.6297 | 1.6008 | 1.788% |

- All 13/13 production rows scored in both runs; warmup-only regression rows (9) also PASS in both runs (AB1 wall speedups 1.2293–1.3471; AB2 1.2357–1.3123).
- Candidate route labels: AB1 ['mctriton'], AB2 ['mctriton']; common inner counts on both sides: True.

## Per-row results

### A/B repeat 1 — run `cb2705b28b2f42cdbc3387a0d5a3fde2`

| id | regime | M | prod calls | route | b_wall us | c_wall us | wall sp | event sp | inner |
|---|---|---|---|---|---|---|---|---|---|
| `fused_add_rmsnorm__decode_bs1__0001__1x4096_1x4096_4096` | M<=8 | 1 | 5328 | mctriton | 12.716 | 10.489 | 1.2122 | 1.2147 | 128 |
| `fused_add_rmsnorm__mixed_concurrency8__0002__8x4096_8x4096_4096` | M<=8 | 8 | 1152 | mctriton | 13.271 | 10.046 | 1.3210 | 1.3384 | 128 |
| `fused_add_rmsnorm__mixed_concurrency8__0003__7x4096_7x4096_4096` | M<=8 | 7 | 72 | mctriton | 13.133 | 10.246 | 1.2818 | 1.2837 | 128 |
| `fused_add_rmsnorm__prefill_sweep__0004__1291x4096_1291x4096_4096` | M>8 | 1291 | 72 | mctriton | 67.487 | 37.388 | 1.8050 | 1.8464 | 32 |
| `fused_add_rmsnorm__prefill_sweep__0005__181x4096_181x4096_4096` | M>8 | 181 | 72 | mctriton | 15.740 | 10.908 | 1.4430 | 1.4687 | 128 |
| `fused_add_rmsnorm__prefill_sweep__0006__2251x4096_2251x4096_4096` | M>8 | 2251 | 72 | mctriton | 106.762 | 58.444 | 1.8267 | 1.8587 | 32 |
| `fused_add_rmsnorm__prefill_sweep__0007__4501x4096_4501x4096_4096` | M>8 | 4501 | 72 | mctriton | 200.823 | 110.153 | 1.8231 | 1.8492 | 16 |
| `fused_add_rmsnorm__prefill_sweep__0008__46x4096_46x4096_4096` | M>8 | 46 | 72 | mctriton | 13.863 | 10.010 | 1.3849 | 1.4032 | 128 |
| `fused_add_rmsnorm__prefill_sweep__0009__721x4096_721x4096_4096` | M>8 | 721 | 72 | mctriton | 41.757 | 22.476 | 1.8578 | 1.9016 | 64 |
| `fused_add_rmsnorm__prefill_sweep__0010__809x4096_809x4096_4096` | M>8 | 809 | 72 | mctriton | 43.010 | 24.025 | 1.7902 | 1.8361 | 64 |
| `fused_add_rmsnorm__prefill_sweep__0011__8192x4096_8192x4096_4096` | M>8 | 8192 | 72 | mctriton | 363.819 | 198.085 | 1.8367 | 1.8619 | 8 |
| `fused_add_rmsnorm__decode_bs1__0012__13x4096_13x4096_4096` | M>8 | 13 | 72 | mctriton | 13.323 | 9.928 | 1.3420 | 1.3534 | 128 |
| `fused_add_rmsnorm__prefill_sweep__0013__32x4096_32x4096_4096` | M>8 | 32 | 72 | mctriton | 13.487 | 10.067 | 1.3397 | 1.3491 | 128 |
| `fused_add_rmsnorm__warmup_only__0014__16x4096_16x4096_4096` | M>8 | 16 | 0 | mctriton | 13.525 | 10.227 | 1.3224 | 1.3324 | 128 |
| `fused_add_rmsnorm__warmup_only__0015__20x4096_20x4096_4096` | M>8 | 20 | 0 | mctriton | 13.271 | 10.527 | 1.2608 | 1.2845 | 128 |
| `fused_add_rmsnorm__warmup_only__0016__6x4096_6x4096_4096` | M<=8 | 6 | 0 | mctriton | 13.091 | 10.440 | 1.2540 | 1.2506 | 128 |
| `fused_add_rmsnorm__warmup_only__0017__10x4096_10x4096_4096` | M>8 | 10 | 0 | mctriton | 13.356 | 9.914 | 1.3471 | 1.3595 | 128 |
| `fused_add_rmsnorm__warmup_only__0018__11x4096_11x4096_4096` | M>8 | 11 | 0 | mctriton | 13.167 | 10.277 | 1.2812 | 1.2999 | 128 |
| `fused_add_rmsnorm__warmup_only__0019__27x4096_27x4096_4096` | M>8 | 27 | 0 | mctriton | 13.493 | 10.410 | 1.2961 | 1.2955 | 128 |
| `fused_add_rmsnorm__warmup_only__0020__34x4096_34x4096_4096` | M>8 | 34 | 0 | mctriton | 13.509 | 10.220 | 1.3219 | 1.3313 | 128 |
| `fused_add_rmsnorm__warmup_only__0021__4x4096_4x4096_4096` | M<=8 | 4 | 0 | mctriton | 13.036 | 10.604 | 1.2293 | 1.2326 | 128 |
| `fused_add_rmsnorm__warmup_only__0022__5x4096_5x4096_4096` | M<=8 | 5 | 0 | mctriton | 13.127 | 10.152 | 1.2931 | 1.2955 | 128 |

### A/B repeat 2 — run `a165067b5deb463eb46ed88a16a5bfbc`

| id | regime | M | prod calls | route | b_wall us | c_wall us | wall sp | event sp | inner |
|---|---|---|---|---|---|---|---|---|---|
| `fused_add_rmsnorm__decode_bs1__0001__1x4096_1x4096_4096` | M<=8 | 1 | 5328 | mctriton | 12.882 | 10.871 | 1.1849 | 1.1805 | 128 |
| `fused_add_rmsnorm__mixed_concurrency8__0002__8x4096_8x4096_4096` | M<=8 | 8 | 1152 | mctriton | 13.090 | 10.440 | 1.2538 | 1.2557 | 128 |
| `fused_add_rmsnorm__mixed_concurrency8__0003__7x4096_7x4096_4096` | M<=8 | 7 | 72 | mctriton | 13.249 | 11.004 | 1.2040 | 1.2090 | 128 |
| `fused_add_rmsnorm__prefill_sweep__0004__1291x4096_1291x4096_4096` | M>8 | 1291 | 72 | mctriton | 67.735 | 37.960 | 1.7843 | 1.8383 | 32 |
| `fused_add_rmsnorm__prefill_sweep__0005__181x4096_181x4096_4096` | M>8 | 181 | 72 | mctriton | 15.831 | 10.763 | 1.4708 | 1.4921 | 128 |
| `fused_add_rmsnorm__prefill_sweep__0006__2251x4096_2251x4096_4096` | M>8 | 2251 | 72 | mctriton | 107.096 | 59.015 | 1.8147 | 1.8558 | 32 |
| `fused_add_rmsnorm__prefill_sweep__0007__4501x4096_4501x4096_4096` | M>8 | 4501 | 72 | mctriton | 200.633 | 110.323 | 1.8186 | 1.8527 | 16 |
| `fused_add_rmsnorm__prefill_sweep__0008__46x4096_46x4096_4096` | M>8 | 46 | 72 | mctriton | 13.903 | 10.650 | 1.3054 | 1.3072 | 128 |
| `fused_add_rmsnorm__prefill_sweep__0009__721x4096_721x4096_4096` | M>8 | 721 | 72 | mctriton | 41.718 | 22.567 | 1.8487 | 1.8984 | 64 |
| `fused_add_rmsnorm__prefill_sweep__0010__809x4096_809x4096_4096` | M>8 | 809 | 72 | mctriton | 43.114 | 24.061 | 1.7919 | 1.8394 | 64 |
| `fused_add_rmsnorm__prefill_sweep__0011__8192x4096_8192x4096_4096` | M>8 | 8192 | 72 | mctriton | 364.495 | 197.837 | 1.8424 | 1.8815 | 8 |
| `fused_add_rmsnorm__decode_bs1__0012__13x4096_13x4096_4096` | M>8 | 13 | 72 | mctriton | 13.389 | 10.435 | 1.2831 | 1.2938 | 128 |
| `fused_add_rmsnorm__prefill_sweep__0013__32x4096_32x4096_4096` | M>8 | 32 | 72 | mctriton | 13.605 | 10.900 | 1.2482 | 1.2612 | 128 |
| `fused_add_rmsnorm__warmup_only__0014__16x4096_16x4096_4096` | M>8 | 16 | 0 | mctriton | 13.632 | 10.388 | 1.3123 | 1.3176 | 128 |
| `fused_add_rmsnorm__warmup_only__0015__20x4096_20x4096_4096` | M>8 | 20 | 0 | mctriton | 13.306 | 10.381 | 1.2818 | 1.2975 | 128 |
| `fused_add_rmsnorm__warmup_only__0016__6x4096_6x4096_4096` | M<=8 | 6 | 0 | mctriton | 13.139 | 10.484 | 1.2532 | 1.2546 | 128 |
| `fused_add_rmsnorm__warmup_only__0017__10x4096_10x4096_4096` | M>8 | 10 | 0 | mctriton | 13.271 | 10.740 | 1.2357 | 1.2366 | 128 |
| `fused_add_rmsnorm__warmup_only__0018__11x4096_11x4096_4096` | M>8 | 11 | 0 | mctriton | 13.367 | 10.422 | 1.2826 | 1.2895 | 128 |
| `fused_add_rmsnorm__warmup_only__0019__27x4096_27x4096_4096` | M>8 | 27 | 0 | mctriton | 13.642 | 10.510 | 1.2980 | 1.3080 | 128 |
| `fused_add_rmsnorm__warmup_only__0020__34x4096_34x4096_4096` | M>8 | 34 | 0 | mctriton | 13.676 | 10.512 | 1.3010 | 1.3007 | 128 |
| `fused_add_rmsnorm__warmup_only__0021__4x4096_4x4096_4096` | M<=8 | 4 | 0 | mctriton | 13.217 | 10.433 | 1.2669 | 1.2794 | 128 |
| `fused_add_rmsnorm__warmup_only__0022__5x4096_5x4096_4096` | M<=8 | 5 | 0 | mctriton | 13.057 | 10.483 | 1.2455 | 1.2493 | 128 |

## Independent correctness

- 27/27 rows PASS; tolerance atol=0.07, rtol=0.02 (frozen, never widened).
- Routes: {'mctriton': 26, 'baseline-fallback': 1}; baseline binary `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so`.
- Residual bit-exact (`bf16(x0+r0)`) on 25/25 checked rows for the baseline and 25/25 for the candidate.
- Error envelopes (max_abs): baseline vs fp32 oracle x=0.03125, residual=0.0; candidate vs baseline x=0.03125, residual=0.0; candidate vs oracle x=0.03125, residual=0.0.
- All per-row check sets true: 25/25; both mutated buffers verified; weight unchanged; dtype/device/stride/contiguity/NaN/Inf checks pass; alias probe and strided fallback probe PASS.

## Idle / load conditions (recorded by the harness gates)

- A/A (`22d08c03a5b24878b1a24be52719bc3c`): before — util 0.0%, mem 864.0/65536.0 MiB, foreign compute procs 0, host load1 22.06 on 160 cores, xcore 428 MHz, power Normal; after — util 0.0%, mem 1121.0/65536.0 MiB, foreign compute procs 0, host load1 23.57 on 160 cores, xcore 1125 MHz, power Normal.
- A/B repeat 1 (`cb2705b28b2f42cdbc3387a0d5a3fde2`): before — util 0.0%, mem 864.0/65536.0 MiB, foreign compute procs 0, host load1 21.91 on 160 cores, xcore 428 MHz, power Normal; after — util 0.0%, mem 1121.0/65536.0 MiB, foreign compute procs 0, host load1 22.89 on 160 cores, xcore 1125 MHz, power Normal.
- A/B repeat 2 (`a165067b5deb463eb46ed88a16a5bfbc`): before — util 0.0%, mem 864.0/65536.0 MiB, foreign compute procs 0, host load1 20.36 on 160 cores, xcore 428 MHz, power Normal; after — util 0.0%, mem 1121.0/65536.0 MiB, foreign compute procs 0, host load1 22.3 on 160 cores, xcore 1125 MHz, power Normal.

## Commands

Staging (from the worktree repo root):

```bash
git archive HEAD:llm/qwen3_8b__fused_add_rmsnorm_metax | tar -x -C <stage-dir>
/tmp/kda-metax/scripts/rsync_dir.sh <stage-dir> /tmp/kda-metax/tasks/installed-4d436974cbbe/qwen3_8b__fused_add_rmsnorm_metax
```

Runs inside the container (`PATH=/opt/conda/bin:$PATH CUDA_VISIBLE_DEVICES=6 MACA_VISIBLE_DEVICES=6 REMOTE_GPU_ID=6`):

```bash
/opt/conda/bin/python -u bench/correctness.py --device cuda:0 --json docs/acceptance/correctness_accept_20261210T152829Z.json
KDA_AA=1 /opt/conda/bin/python -u bench/benchmark.py --device cuda:0 --out bench/results_accept_aa_20261210T152829Z.jsonl
/opt/conda/bin/python -u bench/benchmark.py --device cuda:0 --out bench/results_accept_ab1_20261210T152829Z.jsonl
/opt/conda/bin/python -u bench/benchmark.py --device cuda:0 --out bench/results_accept_ab2_20261210T152829Z.jsonl
```

Judging (on the pulled artifacts in this evidence folder):

```bash
python3 bench/summarize_results.py --self-test
python3 bench/summarize_results.py --results docs/acceptance_20261210T152829Z/results_accept_aa_20261210T152829Z.jsonl --floor 0.98 --json docs/acceptance_20261210T152829Z/aa_verdict_20261210T152829Z.json
python3 bench/summarize_results.py --results docs/acceptance_20261210T152829Z/results_accept_ab1_20261210T152829Z.jsonl --also docs/acceptance_20261210T152829Z/results_accept_ab2_20261210T152829Z.jsonl --floor 0.98 --json docs/acceptance_20261210T152829Z/verdict_accept_20261210T152829Z.json
```

## Conclusion

- Standalone task-local acceptance: **PROMOTE**. Both A/B repeats pass every gate at the A/A-derived floor 0.98; lower observed wall geomeans are 1.2139 for M <= 8 and 1.6008 for M > 8 (target 1.2x).
- The decode regime (M <= 8, 6552 of 7272 production calls) is the weaker regime but still clears the target in both runs; prefill (M > 8) clears it with margin.
- Caveats recorded, not hidden: host CPU load was ~22 on 160 cores during all runs (mcTriton dispatch is CPU-sensitive), XCORE clock recorded 1125 MHz under load, power mode Normal (unchanged); GPU 6 was idle at every start/end gate. Wall is the primary metric; Event explains the kernel change.
- No service deployment, no global/container state changes, no framework imports in the measurement process (no-sglang-import gate enforced in every worker). Existing historical results remain untouched; all new artifacts live in this folder.

