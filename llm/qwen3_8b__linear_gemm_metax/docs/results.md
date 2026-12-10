# Results — Qwen3-8B dense bf16 linear, MCTlass Base vs deployed ATen

## Verdict: **NO-GO**

The MCTlass Base candidate is numerically correct and **slower than the deployed
baseline on every production shape**. It is not promoted. No tolerance was
widened, no shape was dropped, and no fallback was used to hide a regression:
all 88 rows routed to `mctlass`, all 88 passed correctness, and the wall-geomean
gate fails.

| id | M | N | K | prod | calls | base wall us | cand wall us | wall sp | base ev us | cand ev us | ev sp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `linear__decode_bs1__0001__1x12288_4096x12288` | 1 | 4096 | 12288 | Y | 2664 | 72.08 | 394.91 | **0.183** | 68.43 | 391.20 | 0.175 |
| `linear__decode_bs1__0002__1x4096_24576x4096` | 1 | 24576 | 4096 | Y | 2664 | 135.93 | 356.20 | **0.382** | 129.60 | 348.29 | 0.372 |
| `linear__decode_bs1__0003__1x4096_4096x4096` | 1 | 4096 | 4096 | Y | 2664 | 28.07 | 161.19 | **0.174** | 26.33 | 159.09 | 0.165 |
| `linear__decode_bs1__0004__1x4096_6144x4096` | 1 | 6144 | 4096 | Y | 2664 | 40.02 | 168.93 | **0.237** | 37.44 | 165.91 | 0.226 |
| `linear__mixed_concurrency8__0005__8x12288_4096x12288` | 8 | 4096 | 12288 | Y | 576 | 96.75 | 401.08 | **0.241** | 90.08 | 395.23 | 0.228 |
| `linear__mixed_concurrency8__0006__8x4096_24576x4096` | 8 | 24576 | 4096 | Y | 576 | 173.24 | 354.05 | **0.489** | 166.14 | 346.72 | 0.479 |
| `linear__mixed_concurrency8__0007__8x4096_4096x4096` | 8 | 4096 | 4096 | Y | 576 | 46.86 | 162.94 | **0.288** | 43.90 | 159.94 | 0.274 |
| `linear__mixed_concurrency8__0008__8x4096_6144x4096` | 8 | 6144 | 4096 | Y | 576 | 41.33 | 169.00 | **0.245** | 38.34 | 165.78 | 0.231 |
| `linear__mixed_concurrency8__0009__7x12288_4096x12288` | 7 | 4096 | 12288 | Y | 36 | 90.11 | 397.90 | **0.226** | 85.52 | 392.83 | 0.218 |
| `linear__mixed_concurrency8__0010__7x4096_24576x4096` | 7 | 24576 | 4096 | Y | 36 | 271.51 | 363.79 | **0.746** | 259.58 | 349.70 | 0.742 |
| `linear__mixed_concurrency8__0011__7x4096_4096x4096` | 7 | 4096 | 4096 | Y | 36 | 46.93 | 162.96 | **0.288** | 44.06 | 159.89 | 0.276 |
| `linear__mixed_concurrency8__0012__7x4096_6144x4096` | 7 | 6144 | 4096 | Y | 36 | 41.83 | 169.63 | **0.247** | 39.54 | 166.48 | 0.237 |
| `linear__prefill_sweep__0013__1291x12288_4096x12288` | 1291 | 4096 | 12288 | Y | 36 | 754.01 | 1664.42 | **0.453** | 729.09 | 1641.47 | 0.444 |
| `linear__prefill_sweep__0014__1291x4096_24576x4096` | 1291 | 24576 | 4096 | Y | 36 | 1367.84 | 3470.72 | **0.394** | 1326.34 | 3425.79 | 0.387 |
| `linear__prefill_sweep__0015__1291x4096_4096x4096` | 1291 | 4096 | 4096 | Y | 36 | 267.90 | 659.22 | **0.406** | 255.94 | 647.23 | 0.395 |
| `linear__prefill_sweep__0016__1291x4096_6144x4096` | 1291 | 6144 | 4096 | Y | 36 | 392.15 | 979.46 | **0.400** | 380.10 | 964.48 | 0.394 |
| `linear__prefill_sweep__0017__181x12288_4096x12288` | 181 | 4096 | 12288 | Y | 36 | 167.64 | 410.33 | **0.409** | 159.55 | 401.98 | 0.397 |
| `linear__prefill_sweep__0018__181x4096_24576x4096` | 181 | 24576 | 4096 | Y | 36 | 274.35 | 675.31 | **0.406** | 262.34 | 661.89 | 0.396 |
| `linear__prefill_sweep__0019__181x4096_4096x4096` | 181 | 4096 | 4096 | Y | 36 | 62.84 | 165.83 | **0.379** | 60.57 | 162.94 | 0.372 |
| `linear__prefill_sweep__0020__181x4096_6144x4096` | 181 | 6144 | 4096 | Y | 36 | 82.95 | 174.42 | **0.476** | 79.12 | 169.25 | 0.467 |
| `linear__prefill_sweep__0021__2251x12288_4096x12288` | 2251 | 4096 | 12288 | Y | 36 | 1146.88 | 2532.92 | **0.453** | 1103.87 | 2478.34 | 0.445 |
| `linear__prefill_sweep__0022__2251x4096_24576x4096` | 2251 | 24576 | 4096 | Y | 36 | 2471.43 | 5748.64 | **0.430** | 2395.90 | 5633.02 | 0.425 |
| `linear__prefill_sweep__0023__2251x4096_4096x4096` | 2251 | 4096 | 4096 | Y | 36 | 394.20 | 983.64 | **0.401** | 381.25 | 970.37 | 0.393 |
| `linear__prefill_sweep__0024__2251x4096_6144x4096` | 2251 | 6144 | 4096 | Y | 36 | 602.54 | 1486.19 | **0.405** | 576.00 | 1459.33 | 0.395 |
| `linear__prefill_sweep__0025__4501x12288_4096x12288` | 4501 | 4096 | 12288 | Y | 36 | 2236.47 | 4986.59 | **0.448** | 2177.28 | 4934.40 | 0.441 |
| `linear__prefill_sweep__0026__4501x4096_24576x4096` | 4501 | 24576 | 4096 | Y | 36 | 4362.94 | 10991.32 | **0.397** | 4318.46 | 10935.55 | 0.395 |
| `linear__prefill_sweep__0027__4501x4096_4096x4096` | 4501 | 4096 | 4096 | Y | 36 | 781.76 | 1960.30 | **0.399** | 754.94 | 1935.10 | 0.390 |
| `linear__prefill_sweep__0028__4501x4096_6144x4096` | 4501 | 6144 | 4096 | Y | 36 | 1193.92 | 2807.39 | **0.425** | 1144.32 | 2766.85 | 0.414 |
| `linear__prefill_sweep__0029__46x12288_4096x12288` | 46 | 4096 | 12288 | Y | 36 | 90.31 | 401.31 | **0.225** | 86.34 | 396.50 | 0.218 |
| `linear__prefill_sweep__0030__46x4096_24576x4096` | 46 | 24576 | 4096 | Y | 36 | 201.01 | 351.97 | **0.571** | 193.60 | 344.64 | 0.562 |
| `linear__prefill_sweep__0031__46x4096_4096x4096` | 46 | 4096 | 4096 | Y | 36 | 35.50 | 163.62 | **0.217** | 33.26 | 160.60 | 0.207 |
| `linear__prefill_sweep__0032__46x4096_6144x4096` | 46 | 6144 | 4096 | Y | 36 | 55.58 | 168.57 | **0.330** | 52.74 | 165.35 | 0.319 |
| `linear__prefill_sweep__0033__721x12288_4096x12288` | 721 | 4096 | 12288 | Y | 36 | 391.54 | 834.24 | **0.469** | 378.30 | 819.71 | 0.462 |
| `linear__prefill_sweep__0034__721x4096_24576x4096` | 721 | 24576 | 4096 | Y | 36 | 790.08 | 1979.26 | **0.399** | 764.42 | 1954.43 | 0.391 |
| `linear__prefill_sweep__0035__721x4096_4096x4096` | 721 | 4096 | 4096 | Y | 36 | 144.00 | 334.99 | **0.430** | 136.42 | 327.58 | 0.416 |
| `linear__prefill_sweep__0036__721x4096_6144x4096` | 721 | 6144 | 4096 | Y | 36 | 199.20 | 500.02 | **0.398** | 193.12 | 491.55 | 0.393 |
| `linear__prefill_sweep__0037__809x12288_4096x12288` | 809 | 4096 | 12288 | Y | 36 | 575.23 | 1241.57 | **0.463** | 552.32 | 1215.74 | 0.454 |
| `linear__prefill_sweep__0038__809x4096_24576x4096` | 809 | 24576 | 4096 | Y | 36 | 1064.83 | 2194.65 | **0.485** | 1021.18 | 2152.45 | 0.474 |
| `linear__prefill_sweep__0039__809x4096_4096x4096` | 809 | 4096 | 4096 | Y | 36 | 197.38 | 487.05 | **0.405** | 190.05 | 479.52 | 0.396 |
| `linear__prefill_sweep__0040__809x4096_6144x4096` | 809 | 6144 | 4096 | Y | 36 | 266.69 | 659.14 | **0.405** | 254.40 | 646.98 | 0.393 |
| `linear__prefill_sweep__0041__8192x12288_4096x12288` | 8192 | 4096 | 12288 | Y | 36 | 3737.81 | 8308.04 | **0.450** | 3690.75 | 8255.49 | 0.447 |
| `linear__prefill_sweep__0042__8192x4096_24576x4096` | 8192 | 24576 | 4096 | Y | 36 | 7660.99 | 19461.24 | **0.394** | 7623.68 | 19416.83 | 0.393 |
| `linear__prefill_sweep__0043__8192x4096_4096x4096` | 8192 | 4096 | 4096 | Y | 36 | 1305.92 | 3274.66 | **0.399** | 1264.13 | 3231.23 | 0.391 |
| `linear__prefill_sweep__0044__8192x4096_6144x4096` | 8192 | 6144 | 4096 | Y | 36 | 1936.83 | 4894.11 | **0.396** | 1892.86 | 4841.73 | 0.391 |
| `linear__decode_bs1__0045__13x12288_4096x12288` | 13 | 4096 | 12288 | Y | 36 | 85.47 | 398.17 | **0.215** | 80.59 | 393.02 | 0.205 |
| `linear__decode_bs1__0046__13x4096_24576x4096` | 13 | 24576 | 4096 | Y | 36 | 270.15 | 361.40 | **0.748** | 259.07 | 349.18 | 0.742 |
| `linear__decode_bs1__0047__13x4096_4096x4096` | 13 | 4096 | 4096 | Y | 36 | 31.75 | 161.60 | **0.196** | 29.78 | 158.95 | 0.187 |
| `linear__decode_bs1__0048__13x4096_6144x4096` | 13 | 6144 | 4096 | Y | 36 | 42.63 | 167.25 | **0.255** | 40.46 | 164.08 | 0.247 |
| `linear__prefill_sweep__0049__32x12288_4096x12288` | 32 | 4096 | 12288 | Y | 36 | 87.48 | 400.38 | **0.218** | 82.66 | 395.58 | 0.209 |
| `linear__prefill_sweep__0050__32x4096_24576x4096` | 32 | 24576 | 4096 | Y | 36 | 173.09 | 352.41 | **0.491** | 166.02 | 344.93 | 0.481 |
| `linear__prefill_sweep__0051__32x4096_4096x4096` | 32 | 4096 | 4096 | Y | 36 | 30.29 | 162.11 | **0.187** | 28.81 | 159.80 | 0.180 |
| `linear__prefill_sweep__0052__32x4096_6144x4096` | 32 | 6144 | 4096 | Y | 36 | 45.94 | 166.80 | **0.275** | 43.51 | 163.66 | 0.266 |
| `linear__warmup_only__0053__16x12288_4096x12288` | 16 | 4096 | 12288 | n | 0 | 84.66 | 398.05 | **0.213** | 80.75 | 393.49 | 0.205 |
| `linear__warmup_only__0054__16x4096_24576x4096` | 16 | 24576 | 4096 | n | 0 | 173.13 | 353.64 | **0.490** | 166.88 | 346.05 | 0.482 |
| `linear__warmup_only__0055__16x4096_4096x4096` | 16 | 4096 | 4096 | n | 0 | 31.68 | 161.29 | **0.196** | 30.06 | 159.08 | 0.189 |
| `linear__warmup_only__0056__16x4096_6144x4096` | 16 | 6144 | 4096 | n | 0 | 42.36 | 168.07 | **0.252** | 39.96 | 165.02 | 0.242 |

production rows: 52  wall geomean **0.3533**  event geomean **0.3439**  wall min 0.174  max 0.748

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

Tile read from the instantiated type: 128x128. Grid = (ceil(N/128), ceil(M/128), 1). Host arithmetic, not a device measurement.

| M | N | K | calls | grid (x,y,z) | CTAs | waves on 104 SMs | tile rows used | row capacity wasted |
|---|---|---|---|---|---|---|---|---|
| 1 | 4096 | 4096 | 2664 | (32,1,1) | 32 | 0.31 | 1/128 | 99.22% |
| 1 | 4096 | 12288 | 2664 | (32,1,1) | 32 | 0.31 | 1/128 | 99.22% |
| 1 | 6144 | 4096 | 2664 | (48,1,1) | 48 | 0.46 | 1/128 | 99.22% |
| 1 | 24576 | 4096 | 2664 | (192,1,1) | 192 | 1.85 | 1/128 | 99.22% |
| 7 | 4096 | 4096 | 36 | (32,1,1) | 32 | 0.31 | 7/128 | 94.53% |
| 7 | 4096 | 12288 | 36 | (32,1,1) | 32 | 0.31 | 7/128 | 94.53% |
| 7 | 6144 | 4096 | 36 | (48,1,1) | 48 | 0.46 | 7/128 | 94.53% |
| 7 | 24576 | 4096 | 36 | (192,1,1) | 192 | 1.85 | 7/128 | 94.53% |
| 8 | 4096 | 4096 | 576 | (32,1,1) | 32 | 0.31 | 8/128 | 93.75% |
| 8 | 4096 | 12288 | 576 | (32,1,1) | 32 | 0.31 | 8/128 | 93.75% |
| 8 | 6144 | 4096 | 576 | (48,1,1) | 48 | 0.46 | 8/128 | 93.75% |
| 8 | 24576 | 4096 | 576 | (192,1,1) | 192 | 1.85 | 8/128 | 93.75% |
| 13 | 4096 | 4096 | 36 | (32,1,1) | 32 | 0.31 | 13/128 | 89.84% |
| 13 | 4096 | 12288 | 36 | (32,1,1) | 32 | 0.31 | 13/128 | 89.84% |
| 13 | 6144 | 4096 | 36 | (48,1,1) | 48 | 0.46 | 13/128 | 89.84% |
| 13 | 24576 | 4096 | 36 | (192,1,1) | 192 | 1.85 | 13/128 | 89.84% |
| 32 | 4096 | 4096 | 36 | (32,1,1) | 32 | 0.31 | 32/128 | 75.00% |
| 32 | 4096 | 12288 | 36 | (32,1,1) | 32 | 0.31 | 32/128 | 75.00% |
| 32 | 6144 | 4096 | 36 | (48,1,1) | 48 | 0.46 | 32/128 | 75.00% |
| 32 | 24576 | 4096 | 36 | (192,1,1) | 192 | 1.85 | 32/128 | 75.00% |
| 46 | 4096 | 4096 | 36 | (32,1,1) | 32 | 0.31 | 46/128 | 64.06% |
| 46 | 4096 | 12288 | 36 | (32,1,1) | 32 | 0.31 | 46/128 | 64.06% |
| 46 | 6144 | 4096 | 36 | (48,1,1) | 48 | 0.46 | 46/128 | 64.06% |
| 46 | 24576 | 4096 | 36 | (192,1,1) | 192 | 1.85 | 46/128 | 64.06% |
| 181 | 4096 | 4096 | 36 | (32,2,1) | 64 | 0.62 | 181/256 | 29.30% |
| 181 | 4096 | 12288 | 36 | (32,2,1) | 64 | 0.62 | 181/256 | 29.30% |
| 181 | 6144 | 4096 | 36 | (48,2,1) | 96 | 0.92 | 181/256 | 29.30% |
| 181 | 24576 | 4096 | 36 | (192,2,1) | 384 | 3.69 | 181/256 | 29.30% |
| 721 | 4096 | 4096 | 36 | (32,6,1) | 192 | 1.85 | 721/768 | 6.12% |
| 721 | 4096 | 12288 | 36 | (32,6,1) | 192 | 1.85 | 721/768 | 6.12% |
| 721 | 6144 | 4096 | 36 | (48,6,1) | 288 | 2.77 | 721/768 | 6.12% |
| 721 | 24576 | 4096 | 36 | (192,6,1) | 1152 | 11.08 | 721/768 | 6.12% |
| 809 | 4096 | 4096 | 36 | (32,7,1) | 224 | 2.15 | 809/896 | 9.71% |
| 809 | 4096 | 12288 | 36 | (32,7,1) | 224 | 2.15 | 809/896 | 9.71% |
| 809 | 6144 | 4096 | 36 | (48,7,1) | 336 | 3.23 | 809/896 | 9.71% |
| 809 | 24576 | 4096 | 36 | (192,7,1) | 1344 | 12.92 | 809/896 | 9.71% |
| 1291 | 4096 | 4096 | 36 | (32,11,1) | 352 | 3.38 | 1291/1408 | 8.31% |
| 1291 | 4096 | 12288 | 36 | (32,11,1) | 352 | 3.38 | 1291/1408 | 8.31% |
| 1291 | 6144 | 4096 | 36 | (48,11,1) | 528 | 5.08 | 1291/1408 | 8.31% |
| 1291 | 24576 | 4096 | 36 | (192,11,1) | 2112 | 20.31 | 1291/1408 | 8.31% |
| 2251 | 4096 | 4096 | 36 | (32,18,1) | 576 | 5.54 | 2251/2304 | 2.30% |
| 2251 | 4096 | 12288 | 36 | (32,18,1) | 576 | 5.54 | 2251/2304 | 2.30% |
| 2251 | 6144 | 4096 | 36 | (48,18,1) | 864 | 8.31 | 2251/2304 | 2.30% |
| 2251 | 24576 | 4096 | 36 | (192,18,1) | 3456 | 33.23 | 2251/2304 | 2.30% |
| 4501 | 4096 | 4096 | 36 | (32,36,1) | 1152 | 11.08 | 4501/4608 | 2.32% |
| 4501 | 4096 | 12288 | 36 | (32,36,1) | 1152 | 11.08 | 4501/4608 | 2.32% |
| 4501 | 6144 | 4096 | 36 | (48,36,1) | 1728 | 16.62 | 4501/4608 | 2.32% |
| 4501 | 24576 | 4096 | 36 | (192,36,1) | 6912 | 66.46 | 4501/4608 | 2.32% |
| 8192 | 4096 | 4096 | 36 | (32,64,1) | 2048 | 19.69 | 8192/8192 | 0.00% |
| 8192 | 4096 | 12288 | 36 | (32,64,1) | 2048 | 19.69 | 8192/8192 | 0.00% |
| 8192 | 6144 | 4096 | 36 | (48,64,1) | 3072 | 29.54 | 8192/8192 | 0.00% |
| 8192 | 24576 | 4096 | 36 | (192,64,1) | 12288 | 118.15 | 8192/8192 | 0.00% |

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

| N | K | M | base event us | cand event us | cand/base |
|---|---|---|---|---|---|
| 4096 | 4096 | 1 | 26.33 | 159.09 | 6.04x |
| 4096 | 4096 | 7 | 44.06 | 159.89 | 3.63x |
| 4096 | 4096 | 8 | 43.90 | 159.94 | 3.64x |
| 4096 | 4096 | 13 | 29.78 | 158.95 | 5.34x |
| 4096 | 4096 | 16 | 30.06 | 159.08 | 5.29x |
| 4096 | 4096 | 32 | 28.81 | 159.80 | 5.55x |
| 4096 | 4096 | 46 | 33.26 | 160.60 | 4.83x |
| **4096** | **4096** | **spread over M<=128** | **26.3-44.1 (1.67x)** | **159.0-160.6 (1.010x)** | |
| 4096 | 12288 | 1 | 68.43 | 391.20 | 5.72x |
| 4096 | 12288 | 7 | 85.52 | 392.83 | 4.59x |
| 4096 | 12288 | 8 | 90.08 | 395.23 | 4.39x |
| 4096 | 12288 | 13 | 80.59 | 393.02 | 4.88x |
| 4096 | 12288 | 16 | 80.75 | 393.49 | 4.87x |
| 4096 | 12288 | 32 | 82.66 | 395.58 | 4.79x |
| 4096 | 12288 | 46 | 86.34 | 396.50 | 4.59x |
| **4096** | **12288** | **spread over M<=128** | **68.4-90.1 (1.32x)** | **391.2-396.5 (1.014x)** | |
| 6144 | 4096 | 1 | 37.44 | 165.91 | 4.43x |
| 6144 | 4096 | 7 | 39.54 | 166.48 | 4.21x |
| 6144 | 4096 | 8 | 38.34 | 165.78 | 4.32x |
| 6144 | 4096 | 13 | 40.46 | 164.08 | 4.05x |
| 6144 | 4096 | 16 | 39.96 | 165.02 | 4.13x |
| 6144 | 4096 | 32 | 43.51 | 163.66 | 3.76x |
| 6144 | 4096 | 46 | 52.74 | 165.35 | 3.14x |
| **6144** | **4096** | **spread over M<=128** | **37.4-52.7 (1.41x)** | **163.7-166.5 (1.017x)** | |
| 24576 | 4096 | 1 | 129.60 | 348.29 | 2.69x |
| 24576 | 4096 | 7 | 259.58 | 349.70 | 1.35x |
| 24576 | 4096 | 8 | 166.14 | 346.72 | 2.09x |
| 24576 | 4096 | 13 | 259.07 | 349.18 | 1.35x |
| 24576 | 4096 | 16 | 166.88 | 346.05 | 2.07x |
| 24576 | 4096 | 32 | 166.02 | 344.93 | 2.08x |
| 24576 | 4096 | 46 | 193.60 | 344.64 | 1.78x |
| **24576** | **4096** | **spread over M<=128** | **129.6-259.6 (2.00x)** | **344.6-349.7 (1.015x)** | |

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

| M | N | K | base event us | cand event us | base TFLOP/s | cand TFLOP/s | cand/base | event sp |
|---|---|---|---|---|---|---|---|---|
| 1291 | 4096 | 12288 | 729.09 | 1641.47 | 178.2 | 79.2 | 2.25x | 0.444 |
| 1291 | 24576 | 4096 | 1326.34 | 3425.79 | 196.0 | 75.9 | 2.58x | 0.387 |
| 1291 | 4096 | 4096 | 255.94 | 647.23 | 169.3 | 66.9 | 2.53x | 0.395 |
| 1291 | 6144 | 4096 | 380.10 | 964.48 | 171.0 | 67.4 | 2.54x | 0.394 |
| 181 | 4096 | 12288 | 159.55 | 401.98 | 114.2 | 45.3 | 2.52x | 0.397 |
| 181 | 24576 | 4096 | 262.34 | 661.89 | 138.9 | 55.1 | 2.52x | 0.396 |
| 181 | 4096 | 4096 | 60.57 | 162.94 | 100.3 | 37.3 | 2.69x | 0.372 |
| 181 | 6144 | 4096 | 79.12 | 169.25 | 115.1 | 53.8 | 2.14x | 0.467 |
| 2251 | 4096 | 12288 | 1103.87 | 2478.34 | 205.3 | 91.4 | 2.25x | 0.445 |
| 2251 | 24576 | 4096 | 2395.90 | 5633.02 | 189.2 | 80.5 | 2.35x | 0.425 |
| 2251 | 4096 | 4096 | 381.25 | 970.37 | 198.1 | 77.8 | 2.55x | 0.393 |
| 2251 | 6144 | 4096 | 576.00 | 1459.33 | 196.7 | 77.6 | 2.53x | 0.395 |
| 4501 | 4096 | 12288 | 2177.28 | 4934.40 | 208.1 | 91.8 | 2.27x | 0.441 |
| 4501 | 24576 | 4096 | 4318.46 | 10935.55 | 209.8 | 82.9 | 2.53x | 0.395 |
| 4501 | 4096 | 4096 | 754.94 | 1935.10 | 200.1 | 78.0 | 2.56x | 0.390 |
| 4501 | 6144 | 4096 | 1144.32 | 2766.85 | 198.0 | 81.9 | 2.42x | 0.414 |
| 721 | 4096 | 12288 | 378.30 | 819.71 | 191.9 | 88.5 | 2.17x | 0.462 |
| 721 | 24576 | 4096 | 764.42 | 1954.43 | 189.9 | 74.3 | 2.56x | 0.391 |
| 721 | 4096 | 4096 | 136.42 | 327.58 | 177.3 | 73.9 | 2.40x | 0.416 |
| 721 | 6144 | 4096 | 193.12 | 491.55 | 187.9 | 73.8 | 2.55x | 0.393 |
| 809 | 4096 | 12288 | 552.32 | 1215.74 | 147.4 | 67.0 | 2.20x | 0.454 |
| 809 | 24576 | 4096 | 1021.18 | 2152.45 | 159.5 | 75.7 | 2.11x | 0.474 |
| 809 | 4096 | 4096 | 190.05 | 479.52 | 142.8 | 56.6 | 2.52x | 0.396 |
| 809 | 6144 | 4096 | 254.40 | 646.98 | 160.1 | 62.9 | 2.54x | 0.393 |
| 8192 | 4096 | 12288 | 3690.75 | 8255.49 | 223.4 | 99.9 | 2.24x | 0.447 |
| 8192 | 24576 | 4096 | 7623.68 | 19416.83 | 216.3 | 84.9 | 2.55x | 0.393 |
| 8192 | 4096 | 4096 | 1264.13 | 3231.23 | 217.4 | 85.1 | 2.56x | 0.391 |
| 8192 | 6144 | 4096 | 1892.86 | 4841.73 | 217.8 | 85.2 | 2.56x | 0.391 |
| | | **mean over 28 prefill rows** | | | **179.3** | **73.9** | | |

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
