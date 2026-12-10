# Results — Qwen3-8B dense bf16 linear, MCTlass Base vs deployed ATen

## Verdict: **NO-GO**

The MCTlass Base candidate is numerically correct and **slower than the deployed
baseline on every production shape**. It is not promoted. No tolerance was
widened, no shape was dropped, and no fallback was used to hide a regression:
all 88 rows routed to `mctlass`, all 88 passed correctness, and the wall-geomean
gate fails.

<!-- HEADLINE_TABLE -->

## Correctness outcome

`bench/correctness.json`, 88 rows, `all_ok = true`, zero failed checks.

* **Bitwise licence check: `torch.mm(x, weight.t(), out=o)` == `F.linear(x, weight)`
  on all 88 rows** (`torch.equal`, exact bits). This is what makes the
  destination-passing baseline a faithful stand-in for the deployed call.
* Two error layers, reported separately and never merged:
  baseline-vs-fp32-oracle, candidate-vs-baseline, candidate-vs-oracle.
* All 11 per-row checks pass on every row: shape, dtype, device, stride,
  contiguity, no NaN/Inf, `x` unmutated, `weight` unmutated, both tolerance
  layers, and the bitwise licence check.
* 30 of 88 rows are bitwise identical between candidate and baseline.
* Tolerance `atol=7e-2, rtol=2e-2` — the bf16 contract value, unchanged.

<!-- CORRECTNESS_TABLE -->

## The ACTIVE BOUND, named precisely

**The only instantiated bf16 specialization for this task's layout pair is a
128x128x128 threadblock tile, and the launched grid is
`(ceil(N/128), ceil(M/128), 1)`. At decode shapes the M dimension contributes
exactly one CTA row whose 128-row tile is 1–8 rows useful, and the N dimension
caps the CTA count at `N/128`, which is fewer than one wave on a 104-SM C500.
There is no GEMV / small-M tile in this SDK.**

This is a **kernel-side occupancy-and-tile-granularity bound**, not a host
overhead bound. Three independent source facts and one measurement establish it.

### Fact 1 — exactly one specialization matches, and its tile is hard-coded

Contract layout: `x` is `(M,K)` row-major, `weight` is `(N,K)` row-major which
*is* `(K,N)` column-major. So `LayoutA=RowMajor`, `LayoutB=ColumnMajor`.

`/opt/maca/include/mctlass/gemm/threadblock/maca_group_mma_multistage/` contains
six bf16/fp16 specializations. Their `enable_if` constraints:

| specialization | tile | A layout | B layout | matches us? |
|---|---|---|---|---|
| `..._bf16_and_fp16_tn_128x128x128.h` | 128x128x128 | RowMajor | ColumnMajor | **YES — the only one** |
| `..._bf16_and_fp16_nt_128x128x128.h` | 128x128x128 | ColumnMajor | RowMajor | no |
| `..._bf16_and_fp16_nn_128x128x128.h` | 128x128x128 | ColumnMajor | ColumnMajor | no (`MacaSpecialTag=false`) |
| `..._bf16_and_fp16_tt_128x128x128.h` | 128x128x128 | RowMajor | RowMajor | no (`MacaSpecialTag=false`) |
| `..._bf16_nt_128x256x64.h` | 128x256x64 | ColumnMajor | bf16 | no |
| `..._bf16_tt_256x256x64.h` | 256x256x64 | RowMajor | RowMajor | no |

The matching one hard-codes its tile at line 68:

```cpp
<(BlockShape_::kM == 128 && BlockShape_::kN == 128 && BlockShape_::kK == 128) &&
 ((std::is_same<typename IteratorA_::Layout, layout::RowMajor>::value) &&
  (std::is_same<typename IteratorB_::Layout, layout::ColumnMajor>::value)) && ...
```

The two larger tiles (128x256x64, 256x256x64) are **not** alternatives for this
contract: they require different operand layouts, so selecting them would mean
physically transposing the weight — a full `(N,K)` copy per call, which costs
more than the GEMM it would accelerate. There is **no** small-M / GEMV /
split-K dense bf16 tile anywhere in this directory.

Confirmed from the instantiated type, not from the header alone
(`probe_kernel_info()`): `threadblock_tile=[128,128,128]`,
`warp_tile=[64,64,128]`, `threads_per_block=256`, `maca_special_tag=True`.

### Fact 2 — the grid is tile-quantized in both M and N

`/opt/maca/include/mctlass/gemm/device/maca_gemm_grouped_base.h`:

```
286:  grid_x = (args.host_problem_sizes[0][1] + kTileN - 1) / kTileN;   // ceil(N/128)
287:  grid_y = (args.host_problem_sizes[0][0] + kTileM - 1) / kTileM;   // ceil(M/128)
309:  grid_z = args.problem_count;                                     // 1
335:  dim3 grid(grid_x, grid_y, grid_z);                               // in run()
```

`threadblock_count` in `Arguments` is inert — the kernel never reads it
(`maca_gemm_grouped.h`: it appears only in `Arguments`/`Params`, and
`operator()` maps `bidx`/`bidy` directly to tiles). So the candidate is not
mis-parameterized; this grid is what the SDK does.

Consequences at the decode shapes, which are **13104 of 14544 production calls
(90.1%)**, with `M == 1` alone accounting for **10656 (73.3%)**:

<!-- GRID_TABLE -->

Two separate losses compound:

1. **Row-capacity waste.** `M=1` uses 1 of the tile's 128 rows: **99.22% of the
   tile's row capacity is wasted**. The mainloop still issues the full
   128x128x128 warp-level MMA sequence for every k-step; predication zeroes the
   out-of-range A rows but does not remove the tensor-core work. At `M=8` the
   waste is 93.75%.
2. **Sub-wave occupancy.** With `grid_y == 1`, the CTA count is just `N/128`:
   32 CTAs for `N=4096`, 48 for `N=6144`, 192 for `N=24576`, on a **104-SM**
   part. The `N=4096` and `N=6144` GEMMs — 8 of the 16 rows in the `decode_bs1`
   and `mixed_concurrency8` scenarios — cannot fill even one wave. A GEMV kernel would split K across many more
   CTAs; this tile cannot.

### Fact 2b — measured signature: the candidate's cost is FLAT in M below 128

This is the tile-quantization bound showing up directly in the timing, not
inferred from a header. For a fixed `(N,K)`, every workload with `M <= 128`
lands in the same `grid_y = 1` bucket, so the mainloop performs the identical
full 128-row tile work whether the real M is 1 or 46. The candidate's kernel
time is therefore a **step function of `ceil(M/128)`**, while the baseline
scales with M:

<!-- FLATM_TABLE -->

The candidate's spread across `M in {1,7,8,13,32,46}` is a few percent — noise —
while the baseline's spread over the same range is several-fold. A kernel whose
cost does not depend on the number of rows it is actually computing is, by
definition, paying for rows that do not exist.

### Fact 3 — MCTlassEx offers no way out

`/opt/maca/include/mctlassEx/mctlassEx.h` exposes only `ContiguousGrouped`,
`GroupGemm`, `FuseMoe` and `Scaled` descriptors. There is **no dense bf16 GEMM
API**, so Ex cannot supply a small-M tile for this contract either.

### Fact 3b — the small-M tiles that *do* exist are quantized-only

A fairness sweep of the whole SDK (not just the grouped directory) was done,
because "there is no small-M tile anywhere" would be an over-broad claim:

* `threadblock/maca_mma_multistage/` (the **non-grouped** MACA MMA) does have
  small-M tiles — `i8_tn_16x128x256`, `i8_tn_16x32x256`, `i8_tn_16x64x256`,
  `i8_tn_16x96x256`, `i8_tn_32x*`, `i8_tn_64x*`, `w4a16_tn_16x64x128`,
  `w8a16_tn_16x64x128`. **Every one is int8 or weight-only-quantized; the
  directory contains no bf16/fp16 file at all.**
* A generic **SIMT** GEMV family exists (`device/gemv.h`, `kernel/gemv.h`,
  `kernel/default_gemv.h`, `threadblock/gemv.h`,
  `threadblock/default_gemv_core.h`). `default_gemv_core.h:131` static-asserts
  `Shape::kM == 1`; `kernel/gemv.h:67-71` static-asserts
  `LayoutA == ColumnMajor`; `kThreadCount=32`, `kStages=1`, alignments 1. It is
  a scalar/SIMT core with **no tensor-core MMA and no `maca_*` specialization**.

So the precise statement is: **no bf16 tensor-core small-M/GEMV tile exists in
this SDK, on either the grouped or the non-grouped MACA MMA path.** The generic
SIMT GEMV is a different kernel family, is not MACA-specialized, and is not the
candidate evaluated here. It is the one concrete follow-up worth trying — but
see the roofline measurement below: the deployed baseline is already close to
the achievable HBM bandwidth at decode shapes, which bounds what *any* GEMV
implementation could win.

### Fact 4 — the kernel, not the per-call setup, is where the time goes

<!-- PROBE_SECTION -->

## The gap is not only at decode

Even in the compute-bound prefill regime, where the 128-row tile is fully
occupied and the grid spans many waves, the candidate still loses by ~2.2–2.5x.
Achieved bf16 throughput (2*M*N*K / event time):

<!-- PREFILL_TABLE -->

So the 128x128x128 / 64x64x128 / 2-stage mainloop is also a weaker compute kernel
than ATen's on this part, independent of the tile-quantization problem. Fixing
decode alone would not make this candidate promotable: the production geomean
includes 28 production rows with `M > 128` that all regress.

## Why this is not fixable inside the contract

* A smaller M tile does not exist for `RowMajor A / ColumnMajor B` bf16 in this
  SDK, and the `enable_if` is a compile-time constraint, not a runtime knob.
* Splitting K to raise the CTA count would need a reduction epilogue and a
  workspace; `MacaGemmGroupedBase::get_workspace_size()` returns 0 and
  `precompute()` is a no-op, so this grouped entry point has no split-K path.
* Changing the layout to reach the 128x256x64 or 256x256x64 tile requires a
  physical transpose of the `(N,K)` weight on every call — strictly more memory
  traffic than the GEMM itself at decode shapes.
* Hoisting `initialize()` out of the hot loop is the only host-side lever, and
  the measurement below shows it is worth ~1% of the gap.

The deployed ATen kernel already does the right thing for these shapes. The
correct engineering decision is to **keep `F.linear`** and not route dense
bf16 linear through MCTlass Base on C500.

## Artifacts

| file | contents |
|---|---|
| `bench/correctness.json` | 88 rows, two error layers, ulp diagnostics, 11 checks each |
| `bench/results.jsonl` | main benchmark, provenance + 88 results + summary |
| `bench/results_aa.jsonl` | A/A bias check, baseline in both slots |
| `bench/probe_overhead.json` | initialize-vs-kernel decomposition (also `docs/profile_evidence.json`) |
| `bench/summary.json`, `bench/summary_aa.json` | gate verdicts |
