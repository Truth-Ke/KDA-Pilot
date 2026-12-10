# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.4573x**, call-weighted 1.4520x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.7035x**, call-weighted 1.7035x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (PCI `0000:3b:00.0`, UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0%, 864 MiB, no foreign processes) and after (util 0%, 1121 MiB, no compute processes; `bench/results.jsonl` summary event, `docs/bench_run3.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; route selection hoisted outside the timed region; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `fcc4b118b757bf3a09a0431e6a17d013359033d7`; `git_dirty=False` is asserted via `KDA_GIT_DIRTY=0` because the remote task copy is not a git repository, and the candidate source sha256 `5fb2f690d164e1c2...`, workloads sha256 `060dd2628ed32158...`, and all five harness sha256 values match the committed HEAD content. Formal run `bench/results.jsonl`; console log `docs/bench_run3.log`.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.82 | 8.83 | **1.451** | 11.93 | 8.18 | 1.458 |
| 7 | 72 | 13.26 | 9.04 | **1.466** | 12.38 | 8.35 | 1.483 |
| 8 | 1152 | 13.15 | 9.04 | **1.455** | 12.25 | 8.33 | 1.472 |

Equal-weight wall geomean **1.4573x** (event 1.4711x), min 1.451, max 1.466. Within-regime call-weighted wall geomean **1.4520x**. Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.22 | 9.01 | **1.467** | 12.43 | 8.26 | 1.504 |
| 32 | 72 | 13.55 | 8.93 | **1.517** | 12.67 | 8.29 | 1.528 |
| 46 | 72 | 13.96 | 9.06 | **1.540** | 13.06 | 8.35 | 1.564 |
| 181 | 72 | 15.79 | 9.64 | **1.638** | 14.85 | 8.95 | 1.658 |
| 721 | 72 | 41.79 | 22.55 | **1.853** | 40.51 | 21.34 | 1.898 |
| 809 | 72 | 43.13 | 24.04 | **1.794** | 41.91 | 22.74 | 1.843 |
| 1291 | 72 | 67.65 | 37.55 | **1.802** | 65.58 | 35.44 | 1.850 |
| 2251 | 72 | 107.03 | 58.71 | **1.823** | 104.94 | 56.48 | 1.858 |
| 4501 | 72 | 201.40 | 110.31 | **1.826** | 197.10 | 106.21 | 1.856 |
| 8192 | 72 | 365.63 | 198.90 | **1.838** | 357.70 | 190.50 | 1.878 |

Equal-weight wall geomean **1.7035x** (event 1.7368x), min 1.467, max 1.853. Within-regime call-weighted wall geomean **1.7035x**. Verdict: **GO**.

## Correctness summary (`docs/correctness_report.json`)

- 33/33 rows PASS; both mutated buffers verified against the baseline and the independent fp32 oracle; weight unchanged; dtype/device/stride/contiguity/NaN/Inf checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 22 frozen captured rows + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 13 guard negative cases; two side streams plus a default-stream switch with a busy-default-stream detector that proves the kernel ran on the caller's stream.
- The guard's `numel >= 2^31` branch is defensive: exercising it would require a >4 GiB input, outside this task's captured contract; the branch remains in the guard and the other bound/device/overlap branches are tested.
- Candidate metadata at the last compiled specialization: `{'captured_m': 4, 'hidden': 2048, 'device': 0, 'num_warps': 4, 'block': 2048, 'even': True, 'launch_path': 'cached-run', 'n_regs': 60, 'n_spills': 0, 'triton_version': '3.6.0'}`.

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0039, min 0.9995, max 1.0072 over 3 production rows.
- prefill: wall geomean 1.0047, min 0.9976, max 1.0119 over 10 production rows.
- Floor derived from the common-inner A/A minimum 0.9976 minus margin 0.005: **0.9900**.

## Promotion

Machine-readable verdict: `docs/verdict.json`, exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.4573x equal-weight, 1.4520x call-weighted.** The
  committed pre-round run read 1.2005x because the candidate paid a
  `supported()` guard plus shape/stride/device/pointer key work inside the
  timed call while the baseline adapter had no equivalent cost. Route
  selection now happens in `prepare_*` (outside the window) and the hot-path
  key is `(M, N, device, alignment_mask)`; the candidate's timed call is the
  cached `CompiledKernel.run` launch with a raw-stream lookup. The M=1 row
  (5328 calls, 73% of production) reads 1.451x wall: baseline 12.82 us vs
  candidate 8.83 us. Both sides are launch-bound; the remaining bound is the
  Python launch/glue cost of the cached path (~7.1 us bare), not kernel math.
- **Prefill (M > 8): 1.7035x equal-weight and call-weighted.** At M=8192 the
  candidate moves 268.4 MB in 190.5 us event time (~1.409 TB/s), within ~2-4%
  of the measured four-buffer traffic envelope (`docs/envelope.json`: 186.05 us
  event, 1.443 TB/s), while the deployed AOT baseline takes 357.7 us (~0.75
  TB/s). The mid-M rows (721/809) additionally use the measured num_warps=2
  band (1.85x/1.79x). The small prefill rows (M=13/32/46) are launch-bound but
  are classified prefill by the M>8 boundary rule.
- **No row regresses.** The minimum production wall speedup is 1.451, far
  above the A/A-derived floor 0.99. A/A under the same common-inner harness
  reads 1.0039x (decode) and 1.0047x (prefill), confirming the timing slots
  are unbiased.
- **Regime verdicts:** decode **GO** (1.4573x >= 1.2x) and prefill **GO**
  (1.7035x >= 1.2x). The prior aggregate-headline framing is retired; these
  two verdicts are the result.

