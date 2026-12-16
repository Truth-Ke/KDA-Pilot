# Dispatch — qwen3_8b__rmsnorm_metax

## Decision table (implemented in `solution/rmsnorm_mctriton.py`)

| Condition (checked per call) | Route | Kernel | num_warps |
| --- | --- | --- | --- |
| bf16; `x` 2D contiguous; `out` same shape, contiguous, bf16; `weight` contiguous bf16 with `numel == N`; `N == 4096` | mcTriton, specialized | `_rmsnorm_4096` (N compile-time, mask-free) | 2 if `M < 1024`, else 4 |
| same contract, any `N != 4096` with `N <= 16384` | mcTriton, generic | `_rmsnorm_generic` (masked unless N is a power of two) | 2 if `M < 1024`, else 4 |
| non-bf16; `x` not 2D; non-contiguous `x`/`out`/`weight`; shape or `weight.numel` mismatch; device mismatch; `N > 16384` | **deployed baseline fallback** | `flashinfer.norm.rmsnorm` (AOT `norm.so`) | — |

The guard mirrors the deployed AOT entry's own C++ validation
(`CHECK_DIM`, `CHECK_EQ` of shapes, `CHECK_LAST_DIM_CONTIGUOUS_INPUT`,
`CHECK_DEVICE`; `flashinfer/data/csrc/norm.cu:23-48`) plus the 16-byte
alignment class, which the deployed kernel assumes but does not check (it hard
faults on misaligned data — see `docs/baseline_source.md`).

Launcher cache key: `(x.shape, x.device, x.data_ptr() & 15, weight.data_ptr() & 15,
out.data_ptr() & 15)` → descriptor `(run, function, packed_metadata, grid,
device_index, specialized, N, block, even)`. The key covers everything Triton
specializes the compiled binary on, and is bounded by the shape set, not by
call count. On the hot path there is no `next_power_of_2`, no dict/constexpr
construction beyond the tuple itself, no `torch.cuda.current_stream()` and no
host synchronization.

## Why this split (measured on physical GPU 7)

Bare-launch event µs per call, one process, 7 trials, medians:

| M | row/program nw=2 | row/program nw=4 | row/program nw=8 | persistent (best nprog) | chunk R=2 | rows2 R=2 | copy (same bytes) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 721 | 13.38 | 13.62 | 16.36 | 24.26 | 14.20 | 14.40 | 10.19 |
| 1291 | 21.83 | 21.35 | 24.38 | 31.86 | 23.22 | 22.60 | 17.83 |
| 4501 | 56.97 | 56.61 | 67.20 | 69.51 | 59.51 | — | 53.48 |
| 8192 | 98.00 | 97.29 | 115.98 | 111.53 | 100.67 | 97.78 | ~97.3 (scaled) |

- `num_warps=4` matches a pure copy of the same bytes at M=8192 (~1.38 TB/s),
  so the large-M kernel is at the platform ceiling. `num_warps=8` (512-thread
  blocks) loses ~16%; `num_warps=16` loses ~2x.
- `num_warps=2` wins below M≈1024 because 128-thread blocks dispatch faster
  (a null kernel over 8192 blocks: 19.8 µs at nw=2 vs 34.6 µs at nw=4).
- Persistent kernels and multi-row/chunked programs are slower at every size:
  they serialize rows behind one reduction and lose memory-level parallelism.
- An **alignment-agnostic** build (compiled for pointer alignment 1) is correct
  but 2x slower at M=8192 (194 vs 97 µs) and 1.75x at M=721, so alignment stays
  in the dispatch key and aligned inputs always get the vectorized build.

## Per-bucket results (final benchmark, wall speedup)

| Bucket | Rows | Wall speedup |
| --- | --- | --- |
| Decode / small: M ∈ {1,4,5,6,7,8,10,11,13,16,20,27,32,34,46} | 7 production (+8 warmup-only regression) | production 1.074 – 1.161; warmup-only 1.085 – 1.182 |
| Mid: M ∈ {181, 721, 809} | 3 production | 1.144, 1.461, 1.436 |
| Large: M ∈ {1291, 2251, 4501, 8192} | 4 production | 1.310, 1.372, 1.424, 1.458 |

Machine-readable per-row numbers: `bench/results.jsonl`; table and analysis:
`docs/results.md`.
