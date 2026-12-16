# Baseline source — deployed MetaX plain RMSNorm

Baseline kind: **binary / API baseline** (AOT-prebuilt module; the source ships
in the wheel but is not what executes).

Task: `qwen3_8b__rmsnorm_metax`, the plain no-residual no-quant BF16 RMSNorm at
`sglang.srt.layers.layernorm.rmsnorm`. The residual path (`fused_add_rmsnorm`)
and the quantized paths are separate contracts and are not part of this task.

## Environment (probed on the target container, never assumed)

Host `10.201.6.8`, container `kezengxiang_sglang`. Probed 2026-12-10.

| Item | Value | How probed |
| --- | --- | --- |
| MACA SDK | 3.10.1.11 | `mx-smi` header |
| KMD | 2.15.9 | `mx-smi` header |
| BIOS | 1.25.1.0 | `mx-smi` header |
| mx-smi | 3.100.0 | `mx-smi` header |
| PyTorch | 2.10.0+metax3.10.1.3 (`torch.version.cuda` 11.6) | `torch.__version__` |
| mcTriton | 3.6.0+metax3.10.1.3torch2.10, `/opt/conda/lib/python3.12/site-packages/triton/` | `triton.__version__` |
| SGLang | 0.5.19+512ddff883.maca3.10.1.13 | `importlib.metadata.version("sglang")` |
| sgl_kernel | 0.4.6.post1+maca3.10.1.13.torch2.10.0 | dist-info |
| mcoplib | 0.4.13+g7419a0a.maca3.9.0.31.torch2.10 | `importlib.metadata.version("mcoplib")` |
| flashinfer | 0.2.6+metax3.10.1.3torch2.10 | `flashinfer.__version__` |
| Benchmark GPU | physical **7**, MetaX C500, PCI `0000:3c:00.0`, UUID `GPU-ac5d20bd-6443-f1fe-94cf-60ef8c9d5b72` | `mx-smi -L`, `mx-smi` |
| Capture GPU | physical 2, same C500 model (see `docs/captured_kernel_api_shapes.json`) | capture provenance |

The capture that produced `bench/workloads.json` ran the site-packages SGLang
above with no `PYTHONPATH` override, so the captured symbol and the probed
installed source are the same build. Capture used Qwen3-8B BF16, TP=1,
`--disable-cuda-graph` (eager), physical GPU 2, with cache-busting unique prompt
prefixes and labelled windows `prefill_sweep` / `decode_bs1` /
`mixed_concurrency8`. Capture timing is not used as evidence here.

## Deployed call chain (every hop verified in the installed packages)

```text
Qwen3 decoder layer
  -> sglang/srt/layers/layernorm.py::RMSNorm.forward_cuda
     (plain branch, line 848: result = rmsnorm(x, self.weight.data,
                                               self.variance_epsilon))
  -> sglang.srt.layers.layernorm.rmsnorm
     (module-level name rebound at layernorm.py:311 to torch.ops.sglang.rmsnorm,
      registered by direct_register_custom_op(op_name="rmsnorm",
      op_func=rmsnorm, mutates_args=["out"], fake_impl=rmsnorm_fake) at
      layernorm.py:305)
  -> flashinfer/norm.py::rmsnorm                       (line 55; allocates
     out = torch.empty_like(input) when out is None, which is the deployment
     path; then calls the custom op below)
  -> flashinfer/norm.py::_rmsnorm_impl                 (line 96;
     @register_custom_op("flashinfer::rmsnorm", mutates_args=("out",));
     line 103 forces enable_pdl = False on MetaX; lines 104-107 view 3D input
     to 2D; line 108 calls get_module_attr("rmsnorm"))
  -> flashinfer/norm.py::get_module_attr("rmsnorm")    (line 48, @cache;
     gen_norm_module().build_and_load(), i.e. the AOT module)
  -> AOT module: /opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so
     entry flashinfer::rmsnorm (data/csrc/norm.cu:23) -> norm::RMSNorm ->
     RMSNormKernelOptimizedDynamic<..., 8, 256, bf16> for D=4096
```

**Loaded `.so` read from `/proc/self/maps` after live calls**
(`tests/probe_deployed.py`):

- `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so`
  ← the executing kernel. This is the only flashinfer AOT `.so` on the path.

The adapter calls `flashinfer.norm.rmsnorm`, the deployed function object one
hop below SGLang's registered custom op, with the same argument order and the
same preallocated `out` used by the candidate. The torch custom-op dispatcher
and the production `torch.empty_like` output allocation are excluded on **both**
sides, so the measured baseline is a *lower bound* on the deployed call cost:
production additionally pays a dispatcher hop and an allocation. Importing
`flashinfer.norm` loads no `sglang` module (verified in the probe), which keeps
the task-local isolation rule.

## Validation performed by the deployed AOT entry itself

`flashinfer/data/csrc/norm.cu::rmsnorm` (lines 23-48) checks, in C++:
`CHECK_LAST_DIM_CONTIGUOUS_INPUT(input)`, the same for `weight`,
`CHECK_DEVICE(weight, input)`, `CHECK_DIM(2, input)`, `CHECK_DIM(1, weight)`,
`CHECK_EQ(input.size(1), weight.size(0))`, and `CHECK_EQ` of both output
dimensions. The candidate's Python guard mirrors exactly this set, with one
addition noted below.

## Kernel semantics (shipped source, re-verified on chip)

`flashinfer/data/include/flashinfer/norm.cuh`:

- warp size is **64** on MACA (`constexpr uint32_t kWarpSize = 64`).
- `RMSNormOptimized` picks `block_threads = 64` when `d/vec_size <= 512`; for
  D=4096 bf16 (`vec_size = 8`, `vector_count = 512`) the deployed kernel is
  `RMSNormKernelOptimizedDynamic<false, 8, 64, bf16>`: one 64-thread block per
  row, 8 rounds of 8-element vector loads, single-warp shuffle reduction (no
  `__syncthreads`).
- fp32 accumulation of `sum(x^2)`, `rstd = rsqrt(sum/D + eps)`, output
  `bf16(float(x) * rstd * float(w))`.

On-chip verification against an independent fp32 torch oracle
(`tests/probe_deployed.py`, physical GPU 7): baseline max_abs error ≤ 1.56e-2
at M ∈ {46, 181, 1291, 8192} (bf16 output rounding + fp32 reduction order),
exactly 0.0 at M ∈ {1, 7}; `x` and `weight` are never mutated; output is bf16,
contiguous, stride `(4096, 1)`; the returned object is the passed `out`.

**Alignment is a hard precondition.** Running the deployed kernel on a tensor
view offset by one bf16 element (data pointer ≡ 2 mod 16) raised MX
`Memory violation(0x4)` inside `RMSNormKernelOptimizedDynamic` and poisoned the
CUDA context. Its `vec_t<T,8>` load assumes 16-byte alignment. The candidate
therefore treats the pointer alignment class as part of its dispatch key.

## Source vs binary

The wheel ships `data/csrc/norm.cu` and `data/include/flashinfer/norm.cuh`, but
the running module is the prebuilt `norm.so` (AOT). This is a **binary/API
baseline**, not a source baseline. The shipped header is used only to pin the
cast order of the oracle; the oracle itself is independent torch math.

## Knowledge source (MetaX-KernelWiki)

Not consulted for API selection. `metax_kernel_optimization_rules.md` §3 routes
Norm/RMSNorm to mcTriton, and §7 states that non-GEMM operators do not need a
MCTlass API search; none was performed. `KDA_METAX_WIKI_DIR` is unset in this
container and no MetaX-KernelWiki checkout is present, which is recorded here
rather than claimed as a source. All platform facts above were probed directly
on the target container.
