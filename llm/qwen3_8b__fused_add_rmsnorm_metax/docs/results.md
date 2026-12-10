# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Decode (M <= 8): **GO** — equal-weight wall geomean **1.2254x**, call-weighted 1.2125x, 3 production rows / 6552 calls (90.1%). Prefill (M > 8): **GO** — equal-weight wall geomean **1.5956x**, call-weighted 1.5956x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `f71153f91a15610845e3e49639d5b61b02aeda7d` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `85d2c5ac5ce7c2e9...`, workloads sha256 `060dd2628ed32158...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

## Regime boundary and call counts

- **Decode: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Prefill: captured M > 8.** The M=13 row captured under `decode_bs1` is classified prefill by its captured M; 720 of 7272 production calls.

## DECODE regime (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 12.81 | 10.62 | **1.206** | 11.90 | 9.90 | 1.201 |
| 7 | 72 | 13.08 | 10.65 | **1.228** | 12.21 | 9.91 | 1.232 |
| 8 | 1152 | 13.23 | 10.65 | **1.242** | 12.42 | 9.97 | 1.246 |

Equal-weight wall geomean **1.2254x** (event 1.2265x), min 1.206, max 1.242. Within-regime call-weighted wall geomean **1.2125x**. Verdict: **GO**.

## PREFILL regime (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.25 | 10.78 | **1.229** | 12.37 | 10.02 | 1.235 |
| 32 | 72 | 13.61 | 10.68 | **1.275** | 12.73 | 10.03 | 1.269 |
| 46 | 72 | 13.92 | 10.67 | **1.305** | 13.03 | 10.00 | 1.303 |
| 181 | 72 | 15.66 | 10.71 | **1.462** | 14.77 | 10.03 | 1.472 |
| 721 | 72 | 42.17 | 22.64 | **1.863** | 40.58 | 21.39 | 1.897 |
| 809 | 72 | 42.81 | 24.11 | **1.775** | 41.58 | 22.80 | 1.824 |
| 1291 | 72 | 67.59 | 37.79 | **1.789** | 65.62 | 35.53 | 1.847 |
| 2251 | 72 | 106.72 | 58.68 | **1.819** | 104.78 | 56.46 | 1.856 |
| 4501 | 72 | 202.56 | 111.60 | **1.815** | 196.80 | 107.63 | 1.828 |
| 8192 | 72 | 363.10 | 198.11 | **1.833** | 355.84 | 191.49 | 1.858 |

Equal-weight wall geomean **1.5956x** (event 1.6157x), min 1.229, max 1.863. Within-regime call-weighted wall geomean **1.5956x**. Verdict: **GO**.

## Correctness summary (`docs/correctness_report.json`)

- 41 pass rows and 3 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 22 frozen captured rows + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 14 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, and allocating-new-buffers variant; all three correctly fail the semantic checks.
- Candidate metadata at the last compiled specialization: `{'captured_m': 3, 'hidden': 4096, 'device': 0, 'num_warps': 4, 'block': 4096, 'even': True, 'launch_path': 'kernel-grid', 'n_regs': 79, 'n_spills': 0, 'triton_version': '3.6.0'}`.

## A/A check and regression floor (`docs/aa_summary.json`)

- decode: wall geomean 1.0060, min 1.0057, max 1.0065 over 3 production rows.
- prefill: wall geomean 1.0042, min 0.9964, max 1.0107 over 10 production rows.
- Floor derived from the common-inner A/A minimum 0.9964 minus margin 0.005 = 0.9914, then capped at 0.99 by `bench/derive_floor.py`: **0.9900**.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.99), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Decode (M <= 8): 1.2254x equal-weight, 1.2125x call-weighted.** The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining decode bound is Python dispatch/glue, not kernel math.
- **Prefill (M > 8): 1.5956x equal-weight and call-weighted.** At M=8192 the candidate event is 191.49 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 186.11 us event, 1.442 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.206, above the A/A-derived floor 0.99. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** decode **GO** and prefill **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.

