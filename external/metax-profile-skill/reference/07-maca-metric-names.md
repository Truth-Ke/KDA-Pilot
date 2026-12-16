# MACA names you will actually see

## Kernel names

Kernel symbols carry their full C++ name. Patterns observed on this stack:

| Pattern | What it is |
| --- | --- |
| `flashinfer::norm::RMSNormKernelOptimizedDynamic<...>` | deployed flashinfer RMSNorm, AOT `norm.so` |
| `flashinfer::norm::FusedAddRMSNormKernel<...>` | deployed fused add + RMSNorm |
| `_rmsnorm_kernel`, `_rms_kernel` | mcTriton kernels (name = the `@triton.jit` function) |
| `nvjet_sm100_*` | NVIDIA-side cuBLAS kernels — will never appear here |
| `..._mctlass...` / unnamed | MCTlass launches may surface under the group kernel name |

A Triton kernel appears under its Python function name, which makes candidate
verification easy: if you cannot see your function name in the profile, your
kernel did not run.

## `mx-smi` fields

| Field | Meaning |
| --- | --- |
| `GPU#<n>` | physical id used for `CUDA_VISIBLE_DEVICES` |
| `MXC500` | chip model; normalises to `C500` in `platforms/metax.py` |
| `0000:0e:00.0` | PCI bus id — the stable physical identity |
| `UUID: GPU-...` | device UUID |
| `P0` / `P9` | performance state seen in the table; the powered/idle distinction is not the same convention as NVIDIA |
| `<used>/<total> MiB` | memory; **864 MiB is the idle driver baseline on this host** |
| `XCORE / MC / VPUE / VPUD` | clock domains from `--show-clock`; XCORE is the compute clock |

## Clock domains

| Domain | Idle | Loaded |
| --- | --- | --- |
| XCORE | 428 MHz | 1125 MHz |
| MC | 1800 MHz | (measure) |
| VPUE / VPUD | ~535 / ~525 MHz | (measure) |

## Thresholds used by this repo

- Idle gate: utilisation ≤ 5 %, memory ≤ 2048 MiB, no foreign compute process.
- Compare idle and sustained load clocks on the selected card.
- Regression floor: 0.96, derived from a measured A/A (decode 0.9960, prefill 1.0098).
