# C500 hardware facts you need for profiling

Sourced from `external/MetaX-KernelWiki` (`wiki/hardware/c500.md`,
`wiki/hardware/memory-hierarchy.md`) and cross-checked against measurements
taken for this repo.

## Compute

| Property | Value | Note |
| --- | --- | --- |
| AP count (compute units) | **104** | runtime `multi_processor_count` |
| Cluster | 8 DPC x 13–14 AP | |
| Core clock | **1125 MHz** observed | `mx-smi --show-clock` |
| Idle clock | **428 MHz** | measured here; ramp is visible |
| L2 cache | **8 MiB**, 4096 B/cycle, 128 B line, ~200 ns | |
| Compute capability | **8.0** | a MACA compatibility number — **not** NVIDIA SM 8.0 |

## Memory — the numbers a roofline argument rests on

| Quantity | Value | Basis |
| --- | --- | --- |
| HBM capacity | 64 GB per card | |
| HBM theoretical | **1843.2 GB/s** | `2 x 1800 MHz x 4096 bit / 8`, DDR factor 2 assumed |
| HBM **read-only** measured | **1558 GB/s** | gpuBenchmark `global_load_full_block` |
| HBM **copy (read+write)** measured | **1358 GB/s** | gpuBenchmark envelope |
| HBM latency | >400 ns, ~420 cycles | microbenchmark |

## Cross-check against this repo's own measurements

| Measurement | This repo | KernelWiki | Agreement |
| --- | --- | --- | --- |
| copy roofline (256 MiB D2D) | **1300–1333.5 GB/s** (best of 5 trials varies with clock residency; the script prints the clock it measured) | 1358 GB/s | **96–98%** |
| decode GEMM baseline (weight streaming, pure read) | 1267–1586 GB/s | read-only 1558 GB/s | **81–102%** |
| MCTlass candidate | 227–603 GB/s | — | 15–39% of read-only |

These C500 measurements illustrate why streaming reads and copies need different references. A candidate may still improve by moving fewer bytes or reducing launch costs.

## What is not in the wiki and must be measured locally

- Achieved clock during *your* run (ramp timing varies with warmup).
- Power mode (this host reports `Normal`, not `High`).
- Per-card variation: one wiki entry notes a shared host and one run without a
  clock lock, so treat single measurements as provisional and repeat them.
