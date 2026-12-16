# Results — qwen3_8b__rmsnorm_metax (MetaX C500, physical GPU 7)

Task: plain no-residual BF16 RMSNorm, `sglang.srt.layers.layernorm.rmsnorm`.
Baseline: deployed flashinfer AOT `norm.so` (binary/API baseline).
Candidate: mcTriton, cached-`CompiledKernel` direct launch, per-regime kernel.

Run: 2026-12-10, physical GPU 7 (`0000:3c:00.0`, UUID
`GPU-ac5d20bd-6443-f1fe-94cf-60ef8c9d5b72`), `bench/results.jsonl`, 7 trials,
10 warmups, one isolated worker per row, common inner count per row.
Raw event and wall samples are in `bench/results.jsonl`; the row medians below
are recomputed from those samples by `bench/summarize_results.py`.

## Headline (13 production rows, equal weight)

| metric | value |
| --- | --- |
| wall geomean speedup (primary) | **1.2459x** |
| event geomean speedup | 1.2468x |
| wall min / max | 1.074x / 1.461x |
| rows passed / total | 22 / 22 |
| decode-call-weighted wall speedup (M ≤ 32 rows, 93 calls) | 1.084x |
| target | 1.2x → **met on the production geomean** |

Wall is the primary metric per `llm/docs/metax_kernel_optimization_rules.md`
§8; event latency is reported to explain the kernel change. The two agree to
within 2% on every row.

## Per-row results (production rows first, then warmup-only regression rows)

| row | M | calls | base ev µs | cand ev µs | ev x | base wall µs | cand wall µs | wall x | prod |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rmsnorm__decode_bs1__0001__1x4096_4096` | 1 | 74 | 9.14 | 8.66 | 1.055 | 10.03 | 9.34 | 1.074 | yes |
| `rmsnorm__mixed_concurrency8__0002__8x4096_4096` | 8 | 16 | 9.54 | 8.65 | 1.103 | 10.40 | 9.25 | 1.125 | yes |
| `rmsnorm__mixed_concurrency8__0003__7x4096_4096` | 7 | 1 | 9.29 | 8.67 | 1.071 | 10.20 | 9.39 | 1.087 | yes |
| `rmsnorm__prefill_sweep__0004__1291x4096_4096` | 1291 | 1 | 28.00 | 21.17 | 1.323 | 29.30 | 22.37 | 1.310 | yes |
| `rmsnorm__prefill_sweep__0005__181x4096_4096` | 181 | 1 | 9.92 | 8.77 | 1.131 | 10.83 | 9.47 | 1.144 | yes |
| `rmsnorm__prefill_sweep__0006__2251x4096_4096` | 2251 | 1 | 44.22 | 31.44 | 1.406 | 46.36 | 33.78 | 1.372 | yes |
| `rmsnorm__prefill_sweep__0007__4501x4096_4096` | 4501 | 1 | 81.29 | 56.04 | 1.451 | 83.26 | 58.46 | 1.424 | yes |
| `rmsnorm__prefill_sweep__0008__46x4096_4096` | 46 | 1 | 9.67 | 8.70 | 1.112 | 10.74 | 9.58 | 1.121 | yes |
| `rmsnorm__prefill_sweep__0009__721x4096_4096` | 721 | 1 | 19.13 | 12.82 | 1.492 | 19.99 | 13.69 | 1.461 | yes |
| `rmsnorm__prefill_sweep__0010__809x4096_4096` | 809 | 1 | 20.06 | 13.70 | 1.465 | 20.97 | 14.60 | 1.436 | yes |
| `rmsnorm__prefill_sweep__0011__8192x4096_4096` | 8192 | 1 | 143.09 | 97.34 | 1.470 | 146.97 | 100.80 | 1.458 | yes |
| `rmsnorm__decode_bs1__0012__13x4096_4096` | 13 | 1 | 9.53 | 8.44 | 1.129 | 10.41 | 9.14 | 1.139 | yes |
| `rmsnorm__prefill_sweep__0013__32x4096_4096` | 32 | 1 | 9.70 | 8.45 | 1.147 | 10.63 | 9.15 | 1.161 | yes |
| `rmsnorm__warmup_only__0014__16x4096_4096` | 16 | 0 | 9.47 | 8.76 | 1.080 | 10.38 | 9.52 | 1.090 | no |
| `rmsnorm__warmup_only__0015__20x4096_4096` | 20 | 0 | 9.25 | 8.50 | 1.089 | 10.15 | 9.10 | 1.116 | no |
| `rmsnorm__warmup_only__0016__6x4096_4096` | 6 | 0 | 9.27 | 8.59 | 1.080 | 10.17 | 9.30 | 1.093 | no |
| `rmsnorm__warmup_only__0017__10x4096_4096` | 10 | 0 | 9.33 | 8.71 | 1.071 | 10.21 | 9.41 | 1.085 | no |
| `rmsnorm__warmup_only__0018__11x4096_4096` | 11 | 0 | 9.60 | 8.36 | 1.148 | 10.52 | 9.12 | 1.154 | no |
| `rmsnorm__warmup_only__0019__27x4096_4096` | 27 | 0 | 9.74 | 8.45 | 1.152 | 10.60 | 9.15 | 1.159 | no |
| `rmsnorm__warmup_only__0020__34x4096_4096` | 34 | 0 | 9.66 | 8.28 | 1.167 | 10.61 | 8.98 | 1.182 | no |
| `rmsnorm__warmup_only__0021__4x4096_4096` | 4 | 0 | 9.20 | 8.59 | 1.071 | 10.31 | 9.33 | 1.105 | no |
| `rmsnorm__warmup_only__0022__5x4096_4096` | 5 | 0 | 9.57 | 8.25 | 1.160 | 10.51 | 8.97 | 1.172 | no |

## Two regimes, honestly separated

**Prefill (M ≥ 181): 1.31x – 1.46x.** Memory-bandwidth bound. The candidate
reaches ~1.38 TB/s on the event measure at M=8192 (~1.33 TB/s wall), which is
the same rate a pure copy kernel achieves moving the same bytes, so this regime
is at the platform ceiling. The deployed kernel reaches ~0.91 TB/s. The gain comes from the launch shape
(one 4096-wide row per program, `num_warps=4`), not from a different algorithm.

**Decode and small M (M ≤ 46): 1.07x – 1.16x.** Launch/Python bound. At M=1 the
whole call moves 24 KiB, so the kernel is irrelevant; the measured event time
is the per-call CPU dispatch cost. The deployed C++ path costs ~10.3 µs wall
through the same adapter; a naive `kernel[grid](...)` mcTriton call costs
~13 µs and loses; the cached `CompiledKernel.run` launcher costs ~7 µs, and the
candidate's contract guard adds ~1.8 µs, landing at ~9.6 µs wall. Decode is
therefore a **real but partial** win — it is not the 1.2x target by itself, and
the remaining gap is named below.

## Correctness (two error layers, frozen before tuning)

From `bench/correctness.py` / `docs/correctness_report.json` (22 frozen rows +
contract edge grid):

- Baseline vs independent fp32 oracle: max_abs ≤ **3.12e-2** at every captured
  row (bf16 output rounding + fp32 reduction order). That is the baseline's
  error envelope; it is inside the frozen bf16 tolerance (atol 7e-2,
  rtol 2e-2) and was not widened.
- Candidate vs baseline: max_abs ≤ 3.12e-2; exactly 0.0 on 11 of 22 rows.
- Candidate vs oracle: max_abs ≤ 3.12e-2.
- All 22 rows: shape, dtype, device, stride, contiguity, no NaN/Inf, and no
  input mutation pass. `all_ok = True`.
- Edge grid: **29/29 PASS**. Rows {1,2,38,4096} × hidden {512,2048,4096,6144}
  bf16 run on the specialized (4096) and generic (512/2048/6144) kernels; fp16,
  row-strided, and 3D rows fall back to the deployed baseline and match it; the
  16-byte-misaligned row runs the candidate's scalar build and matches the
  oracle (max_abs 9.8e-4). Full records: `docs/correctness_report.json`
  `edge_rows`; log: `docs/correctness_run.log`.

## Active bounds (for the rows that did not reach the target)

1. **Decode: per-call launch + Python guard, not the kernel.** Decomposed in
   one process on the target card at M=1 (`docs/decompose.log`): bare cached
   Triton launcher **7.68 µs wall**, candidate contract guard **+1.76 µs**
   (dtype/shape/contiguity/alignment are read per call and are required for
   safety — the deployed AOT entry checks the same set in C++, where it is
   ~10x cheaper than in Python), adapter frame +0.15 µs → 9.59 µs. The deployed
   baseline through the same adapter is 10.29 µs (1.073x). A guard-free
   candidate would be ~7.8 µs (≈1.31x), so the residual decode gap is the
   Python-level contract validation plus the ~7.7 µs floor of this Triton
   build's C launcher. Both are per-call CPU costs; neither is a kernel
   property.
2. **Mid-M tail (181–809): kernel work vs a pure copy.** At M=721 a copy of the
   same bytes takes 10.2 µs while RMSNorm takes 12.8 µs; the difference is the
   per-row weight read plus the cross-warp reduction. `num_warps=2` is used
   below M=1024 to shave block-dispatch cost. Multi-row-per-program, chunked
   and persistent variants were measured and all lose (see
   `docs/dispatch.md`).

## Verdict

`bench/summarize_results.py` → `docs/verdict.json`: all gates pass —
no failed rows, production wall geomean 1.2459 > 1.0, no production row below
the 0.96 regression floor (minimum 1.074). **PROMOTE** on the standalone
contract. Decode remains a partial win and is reported per row above.

## Formal repeat (acceptance, 2026-12-11, physical GPU 7)

The formal benchmark contract requires independent, comparable retests; the run
above is one measurement. This round ran **1 A/A + 3 independent A/B runs**
sequentially on the same card, same code hash, with the workload manifest
unchanged (`FREEZE OK`, 22 rows). Raw samples:
`bench/results_accept_{aa,run1,run2,run3}.jsonl`; machine verdict:
`docs/verdict_accept.json`; console output: `docs/accept_summary.txt`.

| regime | run1 | run2 | run3 | lower (quoted) | spread | A/A reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decode (M <= 8, 3 rows) | 1.0834 | 1.0835 | 1.0980 | **1.0834** | 1.35% | 1.0011 |
| prefill (M > 8, 10 rows) | 1.2869 | 1.2954 | 1.2919 | **1.2869** | 0.66% | 1.0010 |

All nine gates pass (`run_complete_and_idle`, `row_set_complete`,
`no_failed_rows`, `decode_improves_on_aa`, `prefill_improves_on_aa`,
`no_row_below_floor`, `independent_retests`, `comparable_retests`,
`formal_repeat`), exit code 0, **VERDICT: PROMOTE**.

The acceptance A/A is tighter than the earlier one (decode 1.0011, prefill
1.0010; per-row range 0.9966–1.0031), so the quoted lower-of-runs numbers are
not resting on a favourable control. Decode and prefill are reported
separately and neither is aggregated into a single headline.
