# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.3986x**, call-weighted 1.3916x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.6757x**, call-weighted 1.6757x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (PCI `0000:3b:00.0`, UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0%, 864 MiB, no foreign processes) and after (util 0%, 1121 MiB, no compute processes; `bench/results.jsonl` summary, `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; route selection hoisted outside the timed region; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `1a2a368f004ace439f77976fa54f3f1ddbb09ec8` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `74fdf2a4fd9cb18d...`, workloads sha256 `060dd2628ed32158...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.91 | 9.30 | **1.387** | 12.01 | 8.59 | 1.398 |
| 7 | 72 | 13.15 | 9.42 | **1.396** | 12.26 | 8.68 | 1.412 |
| 8 | 1152 | 13.30 | 9.42 | **1.413** | 12.27 | 8.42 | 1.458 |

Equal-weight wall geomean **1.3986x** (event 1.4226x), min 1.387, max 1.413. Within-regime call-weighted wall geomean **1.3916x**. Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.22 | 9.42 | **1.404** | 12.38 | 8.69 | 1.425 |
| 32 | 72 | 13.70 | 9.59 | **1.429** | 12.68 | 8.84 | 1.435 |
| 46 | 72 | 13.84 | 9.49 | **1.458** | 12.96 | 8.76 | 1.479 |
| 181 | 72 | 15.68 | 9.59 | **1.636** | 14.77 | 8.92 | 1.656 |
| 721 | 72 | 41.62 | 22.34 | **1.863** | 40.41 | 21.19 | 1.907 |
| 809 | 72 | 42.97 | 24.02 | **1.789** | 41.78 | 22.70 | 1.841 |
| 1291 | 72 | 67.65 | 37.57 | **1.800** | 65.50 | 35.46 | 1.847 |
| 2251 | 72 | 107.21 | 58.66 | **1.828** | 105.06 | 56.40 | 1.863 |
| 4501 | 72 | 201.60 | 110.85 | **1.819** | 196.99 | 106.93 | 1.842 |
| 8192 | 72 | 362.50 | 198.01 | **1.831** | 355.68 | 191.81 | 1.854 |

Equal-weight wall geomean **1.6757x** (event 1.7043x), min 1.404, max 1.863. Within-regime call-weighted wall geomean **1.6757x**. Verdict: **GO**.

## Correctness summary (`docs/correctness_report.json`)

- 40 pass rows and 3 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 22 frozen captured rows + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 13 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, and allocating-new-buffers variant; all three correctly fail the semantic checks.
- Candidate metadata at the last compiled specialization: `{'captured_m': 3, 'hidden': 4096, 'device': 0, 'num_warps': 4, 'block': 4096, 'even': True, 'launch_path': 'kernel-grid', 'n_regs': 79, 'n_spills': 0, 'triton_version': '3.6.0'}`.

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0035, min 1.0010, max 1.0084 over 3 production rows.
- prefill: wall geomean 1.0049, min 0.9989, max 1.0111 over 10 production rows.
- Floor derived from the common-inner A/A minimum 0.9989 minus margin 0.005: **0.9900**.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.99), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.3986x equal-weight, 1.3916x call-weighted.** Supported frozen rows bind the lean mcTriton launch (route/support validation outside the timed window); the public entry provides the guarded baseline fallback. The remaining decode bound is the Python launch/glue cost of the cached path (~7.1 us bare), not kernel math.
- **Prefill (M > 8): 1.6757x equal-weight and call-weighted.** At M=8192 the candidate is within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 185.73 us event, 1.445 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.387, above the A/A-derived floor 0.99. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

