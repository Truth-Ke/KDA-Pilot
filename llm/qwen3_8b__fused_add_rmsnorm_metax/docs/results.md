# Results — qwen3_8b__fused_add_rmsnorm_metax

**Per-regime verdicts (1.2x target per regime, equal-weight within a regime).**
Small M (M <= 8): **GO** — equal-weight wall geomean **1.2151x**, call-weighted 1.2156x, 3 production rows / 6552 calls (90.1%). Large M (M > 8): **GO** — equal-weight wall geomean **1.5976x**, call-weighted 1.5976x, 10 production rows / 720 calls (9.9%). There is no cross-regime headline number.

## Run conditions

- MetaX C500, physical GPU **6** (UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`), idle before (util 0.0%, 864.0 MiB, no foreign processes) and after (see the summary event / `docs/bench_run_clean.log`).
- torch 2.10.0+metax3.10.1.3, mcTriton 3.6.0+metax3.10.1.3torch2.10, MACA 3.10.1.11, sgl_kernel 0.4.6.post1, flashinfer 0.2.6+metax3.10.1.3torch2.10.
- Baseline: deployed `sgl_kernel.fused_add_rmsnorm` -> flashinfer custom op -> AOT `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so` (binary/API baseline, sha256 `5b59e5aff217449c...`).
- Candidate: mcTriton one-program-per-row, fp32 accumulation, cached `CompiledKernel.run` dispatch with raw-stream lookup and a hardened guard; num_warps = 2 for 384 <= M < 1024 else 4.
- Harness: shared template + MetaX gates + common inner-iteration count (both sides max of calibrated counts) + in-place fresh-state prepare hooks; the configured public entry (guarded dispatch included) timed on the candidate side; 7 trials, 10 warmups, isolated spawn worker per workload, A/B order alternated.
- Provenance: git commit `576bd111b233ca4a063d55ee39cf513b572c8045` measured from the clean checkout (dirty=False, status=''); candidate source sha256 `397f20eb66537dde...`, workloads sha256 `29b89d8a70e573eb...`, harness sha256 recorded; formal run `bench/results.jsonl`, log `docs/bench_run_clean.log`.

- First-call cost (trial 0, per worker): candidate median 2.16 s (includes the Triton compile or disk-cache load), baseline median 0.004 s (AOT module load). These are recorded as structured `first_call_us` fields per result row and excluded from the steady-state samples.

## Regime boundary and call counts

- **Small M: captured M <= 8.** Production rows M in {1, 7, 8}; 6552 of 7272 production calls.
- **Large M: captured M > 8.** The M=13 row belongs to this group. Its `decode_bs1` label records the request scenario. This group accounts for 720 of 7272 production calls.

## Small M (M <= 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 1 | 5328 | 13.04 | 10.76 | **1.212** | 12.04 | 9.90 | 1.216 |
| 7 | 72 | 13.30 | 11.08 | **1.200** | 12.40 | 10.30 | 1.203 |
| 8 | 1152 | 13.26 | 10.75 | **1.233** | 12.43 | 10.08 | 1.234 |

Equal-weight wall geomean **1.2151x** (event 1.2175x), min 1.200, max 1.233. Bootstrap 95% CI [1.2056, 1.2260] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.2156x** (bootstrap 95% CI [1.2061, 1.2393]). Verdict: **GO**.

## Large M (M > 8)

| row (M x 4096) | prod calls | b_wall us | c_wall us | wall sp | b_event us | c_event us | event sp |
|---|---|---|---|---|---|---|---|
| 13 | 72 | 13.34 | 10.85 | **1.230** | 12.52 | 10.06 | 1.244 |
| 32 | 72 | 13.63 | 10.56 | **1.291** | 12.75 | 9.85 | 1.295 |
| 46 | 72 | 13.98 | 10.89 | **1.284** | 13.06 | 10.20 | 1.281 |
| 181 | 72 | 15.74 | 10.67 | **1.474** | 14.87 | 10.00 | 1.486 |
| 721 | 72 | 41.67 | 22.54 | **1.848** | 40.43 | 21.32 | 1.896 |
| 809 | 72 | 43.14 | 24.08 | **1.792** | 41.81 | 22.80 | 1.834 |
| 1291 | 72 | 67.91 | 37.64 | **1.804** | 65.58 | 35.54 | 1.845 |
| 2251 | 72 | 107.01 | 58.72 | **1.822** | 105.04 | 56.55 | 1.857 |
| 4501 | 72 | 201.51 | 110.94 | **1.816** | 197.15 | 107.33 | 1.837 |
| 8192 | 72 | 362.58 | 198.92 | **1.823** | 354.91 | 191.87 | 1.850 |

Equal-weight wall geomean **1.5976x** (event 1.6195x), min 1.230, max 1.848. Bootstrap 95% CI [1.5909, 1.6041] over 10000 resamples (low clears the 1.2x target: True). Within-regime call-weighted wall geomean **1.5976x** (bootstrap 95% CI [1.5909, 1.6041]). Verdict: **GO**.

## Fallback bucket (synthetic rows)

The captured production grid is 100% contiguous bf16 and takes the mcTriton bucket. These synthetic rows exercise the configured public entry's **baseline-fallback** route under the same timing harness; a fallback row is parity by design (the candidate is the deployed baseline plus the entry guard).

| row | layout | b_wall us | c_wall us | wall speedup |
|---|---|---|---|---|
| 4x4096_strided_bf16 | bfloat16 stride (8192, 1) | 12.98 | 13.01 | **0.998** |
| 4x4096_fp16 | float16 contiguous | 11.68 | 11.71 | **0.997** |


## Correctness summary (`docs/correctness_report.json`)

- 44 pass rows and 4 expected-fail negative probes; `all_ok=True`. Both mutated buffers are verified against the baseline and the independent fp32 oracle; return values are None; input/weight pointers are stable; weight bytes are unchanged; raw outputs are finite; dtype/device/stride/contiguity checks pass.
- Frozen bf16 tolerance atol=7e-2, rtol=2e-2 (never widened).
- Coverage: 24 frozen workload rows (22 captured + 2 synthetic fallback) + edge rows M in {2,38}, eps=1e-5, masked N=6144 (EVEN=False), power-of-two N=2048; exact aliasing at M=1/4/8192; strided fallback; 14 guard negatives; busy-default-stream side-stream proof; public-entry fallback (strided + fp16); monkey-patch rejection; baseline `.so`/version drift assertions; state-pool identity/capacity/overflow; alignment/version/arity/device/weight dispatch tests.
- Expected-fail probes: no-residual-store kernel, rounded-residual-variance variant, allocating-new-buffers variant, and weight-mutation variant; all fail the semantic checks as required.
- Benchmark dispatch: 22 row(s) with launch_path=`cached-run`.
- Benchmark dispatch: 2 row(s) via `baseline-fallback` (no mcTriton specialization).

## A/A check and regression floor (`docs/aa_summary.json`)

- Small M: wall geomean 1.0056, min 1.0028, max 1.0111 over 3 production rows.
- Large M: wall geomean 1.0071, min 0.9996, max 1.0121 over 10 production rows.
- Each A/A regime carries a bootstrap 95% CI (small M [0.9979, 1.0136], large M [1.0009, 1.0095]).
- Floor derived from the common-inner A/A minimum 0.9996 (bootstrap 95% CI [0.9734, 1.0002]) minus margin 0.005 = 0.9946 (capped at 0.99) by `bench/derive_floor.py`: **0.9900** (same transform over the interval: [0.9684, 0.9900]). The floor policy is the A/A-derived value; the interval shows the A/A trial-noise band.

## Promotion

Machine-readable verdict: `docs/verdict.json` (row set match=True, floor 0.9900), exit code 0. Both regimes must be GO for overall promotion. Production integration is a separate Integration PR (not started).

## Reading the numbers

- **Small M (M <= 8): 1.2151x equal-weight, 1.2156x call-weighted.** The
  dispatch split is measured directly in `docs/arbiter.log`: through Triton's
  normal binder the same kernel reads 0.708x/0.723x of the deployed path at
  M=1/8, while the shipped cached launch reads 1.578x/1.607x (binder-vs-cached
  2.23x/2.22x). At M=8192 both launch paths read ~1.86x, so the M=8192 gain persists across launch paths,
  while the M=1 and M=8 results depend on the dispatch path. The candidate side is the configured public entry, so the measured cost includes its contract-class guard (a cheap key build plus one dispatch-cache lookup on repeat calls) and the cached launch. The remaining small-M bound is Python dispatch/glue, not kernel math.
- **Small-M margin.** The regime geomean's bootstrap 95% CI [1.2056, 1.2260] clears the 1.2x target. The M=1 row (73.3% of production calls, 81.3% of small-M calls; dispatch-bound) has its own 95% CI [1.2029, 1.2400]; its lower bound also clears 1.2x.
- **Large M (M > 8): 1.5976x equal-weight and call-weighted.** At M=8192 the candidate event is 191.87 us, within a few percent of the measured four-buffer traffic envelope (`docs/envelope.json`: 185.89 us event, 1.444 TB/s); the deployed AOT baseline is far below it (~0.75 TB/s).
- **No row regresses.** The minimum production wall speedup is 1.200, above the A/A-derived floor 0.9900. The row-set gate pins the full 13-row/7272-call production set and rejects a pruned run.
- **Regime verdicts:** small M **GO** and large M **GO**. The prior aggregate-headline framing is retired; these two verdicts are the result.


## Replication (acceptance, 2026-12-11, physical GPU 4)

An independent replication on the merged tree: one A/A + one A/B, sequential,
same 24-row workload. Raw samples:
`bench/results_accept_{aa,run1}.jsonl`; verdict: `docs/verdict_accept.json`;
console: `docs/accept_summary.txt`.

| regime | replication | this run's A/A | clean run (commit 576bd11) |
| --- | ---: | ---: | ---: |
| Small M (M <= 8, 3 rows) | **1.2100** (min 1.1935, max 1.2212) | 1.0058 | 1.2151 |
| Large M (M > 8, 10 rows) | **1.5989** (min 1.257, max 1.860) | 1.0061 | 1.5976 |

Both regimes clear the 1.2x target (large-M bootstrap CI [1.5883, 1.6026]);
the task's summarizer exits 0 and **PROMOTE (both regimes GO)**. The
replication agrees with the clean run to **0.4%** for small M and **0.1%** for
large M.

**Provenance caveat, stated rather than hidden:** the remote acceptance bundle
is not a git checkout, so the benchmark's provenance gate was satisfied with
`--allow-unverified-git`. The run records `git_commit = null` and is treated as
a **non-evidence replication**; the clean-checkout run above (commit
`576bd11`, dirty=False) remains the authoritative record. Timing conditions
are otherwise comparable: same container, same workload manifest, idle card
check before/after, host load recorded.
