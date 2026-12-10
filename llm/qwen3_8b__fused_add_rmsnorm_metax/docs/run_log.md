# Run log — qwen3_8b__fused_add_rmsnorm_metax

Host `10.201.6.8`, container `kezengxiang_sglang`, shared machine. All runs on
**physical GPU 6 only** (`CUDA_VISIBLE_DEVICES=6 MACA_VISIBLE_DEVICES=6
REMOTE_GPU_ID=6`), MetaX C500, PCI `0000:3b:00.0`,
UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`. `PATH=/opt/conda/bin:$PATH`,
`/opt/conda/bin/python` everywhere. No process was signalled except none —
all runs were foreground/nohup children that exited on their own; the foreign
SGLang server (pid 33248, GPU 2) was never touched.

## Knowledge source

MetaX-KernelWiki commit `738a12684143734c19ebe749b4ee0990f82470ff` (clean
tree). Page consulted: `kernel-rmsnorm` (`wiki/kernels/rmsnorm.md`), contract
`rmsnorm-fused-add` (`--contract mutation=in-place-residual --strict`, exact
match). The wiki contract confirms the semantics
`r = x + residual; y = weight * (r * rsqrt(mean(r^2) + eps)); residual <- r`
and lists `cast_order` as pending — pinned here from the installed
`norm.cuh` source AND on-chip oracle verification (below). Wiki candidate
variants are mcoplib CUDA / TileLang / mcflashinfer; per
`metax_kernel_optimization_rules.md` §3 the Norm category routes to
**mcTriton** (TileLang and hand-written CUDA are forbidden candidate routes),
so no wiki variant was adopted as the candidate. The wiki's C500 plain-RMSNorm
bandwidth datapoint (1341 GB/s, exp-c500-mcoplib-rms-norm) was used only as a
sanity lead for the memory-bound regime.

## Capture and workload freezing

- Records: `/tmp/kda-metax/capture/all-calls.jsonl` (120652 lines), markers
  `/tmp/kda-metax/capture/markers.jsonl` (prefill_sweep, decode_bs1,
  mixed_concurrency8 windows).
- Capture server: pid 33248, cwd `/tmp/kda-metax/capture`,
  `CUDA_VISIBLE_DEVICES=2` (physical GPU 2), **no PYTHONPATH override** — the
  installed site-packages sglang 0.5.19+512ddff883.maca3.10.1.13 produced the
  capture.
- Frozen with the existing `llm/scripts/build_metax_workloads.py` (read-only
  use): **40032 total calls → 22 rows, 13 production (7272 production calls),
  32760 warmup-only calls**. Decode `(1,4096)` = 5328 production calls (73.3%).
  (The task brief cited ~7920 hotspot calls; the marker-separated production
  count from the frozen file is 7272 — the frozen file is the source of truth.)
- Captured argument order: `args[0]=x (M,4096) bf16 contiguous`,
  `args[1]=residual (M,4096) bf16 contiguous`, `args[2]=weight (4096,) bf16`,
  `args[3]=eps=1e-6`; `result=null` (in-place).

## Probe (tests/probe_deployed.py, docs/probe_deployed.log)

- Chain verified: `sgl_kernel.elementwise.fused_add_rmsnorm` (sgl_kernel
  0.4.6.post1) → `flashinfer.norm.fused_add_rmsnorm` (0.2.6+metax3.10.1.3torch2.10,
  custom op mutates_args=("input","residual"), enable_pdl forced False) → AOT
  **`/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so`**
  (read from /proc/self/maps after live calls). mcoplib 0.4.13 .so files are
  loaded by the sgl_kernel import but the bf16 fused-add path executes norm.so.
- Semantics vs fp32 oracle, M ∈ {1,8,181,8192}: residual **bit-exact**
  `bf16(x0+r0)` everywhere; normalized-x max_abs ≤ 1.56e-2; weight unmutated;
  returns None. Cast order: variance over the fp32 sum BEFORE bf16 rounding
  (norm.cuh FusedAddRMSNormKernel lines 373-456 / Optimized 460-518).
- Exact aliasing `x is residual`: deployed result == `norm(2x)*w` (max_abs 0.0).
- Strided rows accepted by the deployed API.
- Importing sgl_kernel loads **no sglang module** (isolation gate passes).
- Dispatch facts re-verified on this container:
  `torch.cuda.current_stream()` **3.958 us**, `_cuda_getCurrentRawStream(0)`
  **0.087 us** (same handle); naive `kernel[grid](...)` **15.498 us**; cached
  `CompiledKernel.run` **7.102 us**; deployed baseline M=1 wall **10.847 us**.
- mcTriton first compile+launch: **2.35 s** (cold-start, excluded from formal
  steady-state numbers). Kernel event time: M=1 7.168 us, M=8 6.865 us
  (dispatch-bound windows), M=8192 **193.869 us** ≈ **1.385 TB/s** effective
  (268.4 MB moved per call: read x + read residual + write residual + write x).

## Correctness (bench/correctness.py, docs/correctness_report.json)

Run 1 (num_warps=8 uniform): **all 27 rows PASS** (22 frozen + 3 edge + 2
probes). Run 2 (after the tuning dispatch rule): see
docs/correctness_run2.log — same grid, all PASS.

- Residual: bit-exact `bf16(x0+r0)` for baseline AND candidate on every row
  (max_abs 0.00e+00 in both error layers).
- Normalized x: baseline-vs-oracle ≤ 3.12e-2; candidate-vs-baseline ≤ 3.12e-2;
  candidate-vs-oracle ≤ 3.12e-2 — all inside the frozen bf16 tolerance
  atol=7e-2, rtol=2e-2 (never widened).
- Aliasing probe: candidate (mctriton route) matches baseline and the
  `norm(2x)*w` oracle. Strided probe: candidate guard falls back to the
  deployed baseline and matches exactly.
- Skip self-test: raw unmutated input state is rejected by the comparator
  (in-place counterpart of NaN poisoning; output buffers are input buffers).
- weight unmutated, dtype/device/stride/contiguity/NaN/Inf checks all pass.

## Tuning (task-local, separate from the formal benchmark)

`tests/tune_warps.py` (docs/tune_warps.log), event us/call, cached launches:

| M | w=2 | w=4 | w=8 | w=16 |
|---|---|---|---|---|
| 1 | 6.597 | 6.536 | 6.577 | 7.942 |
| 8 | 6.675 | 6.583 | 6.323 | 7.740 |
| 46 | 6.436 | 6.338 | 6.468 | 7.545 |
| 181 | 6.723 | 6.508 | 6.645 | 8.612 |
| 721 | 17.971 | 20.864 | 21.227 | 27.473 |
| 1291 | 34.871 | 34.714 | 34.833 | 44.681 |
| 2251 | 55.804 | 55.603 | 56.201 | 72.282 |
| 4501 | 105.651 | 104.973 | 105.178 | 137.011 |
| 8192 | 187.430 | 186.253 | 185.805 | 242.099 |

`tests/tune_midm.py` (docs/tune_midm.log), median of 3 reps:

| M | w=2 | w=4 | w=8 |
|---|---|---|---|
| 181 | 6.950 | 6.858 | 6.797 |
| 256 | 8.660 | 7.969 | 8.543 |
| 384 | 9.505 | 10.012 | 10.954 |
| 512 | 12.413 | 12.477 | 13.450 |
| 721 | 17.725 | 20.357 | 21.123 |
| 809 | 20.073 | 23.165 | 23.380 |
| 1024 | 28.820 | 28.045 | 28.736 |
| 1291 | 34.880 | 34.621 | 34.742 |
| 2251 | 55.953 | 55.697 | 55.996 |
| 8192 | 186.914 | 187.042 | 188.518 |

Conclusion: w=16 clearly worse everywhere; small-M differences are
dispatch-gap noise; a reproducible **~13% w=2 win at M=721/809** (both
sweeps), 5% at 384. Adopted rule in the candidate: `num_warps = 2 if
384 <= M < 1024 else 4`. This differs from the plain-RMSNorm task (w=8) —
the fused-add traffic pattern was measured, not assumed. No persistent
autotune was used (hand sweep, task-local).

## Formal benchmark

(To be filled from bench/results.jsonl after the run.)

## A/A check

(To be filled from bench/results_aa.jsonl.)

## Idle state

mx-smi before probe: GPU 6 util 0%, 864/65536 MiB, no compute processes
(only foreign process: sglang::schedul pid 33248 on GPU 2, 52480 MiB —
untouched). Per-run before/after idle states are recorded in
bench/results.jsonl provenance (metax_gate).
