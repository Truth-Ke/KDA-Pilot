# Baseline source — deployed MetaX fused_add_rmsnorm

Baseline kind: **binary / API baseline** (AOT-prebuilt module; source ships in
the wheel but is not what executes).

## Environment (probed on the target container, not assumed)

Host `10.201.6.8`, container `kezengxiang_sglang`. Probed 2026-12-10.

| Item | Value |
| --- | --- |
| MACA SDK | 3.10.1.11 |
| KMD | 2.15.9 |
| BIOS | 1.25.1.0 |
| mx-smi | 3.100.0 |
| PyTorch | 2.10.0+metax3.10.1.3 (`torch.version.cuda` 11.6) |
| mcTriton | triton 3.6.0, `/opt/conda/lib/python3.12/site-packages/triton/` |
| SGLang | 0.5.19+512ddff883.maca3.10.1.13, `/opt/conda/lib/python3.12/site-packages/sglang/` |
| sgl_kernel | 0.4.6.post1, `/opt/conda/lib/python3.12/site-packages/sgl_kernel/` |
| mcoplib | Mcoplib_Version 0.4.13 (build maca 3.9.0.31, GIT_COMMIT 7419a0a, SGlang Op Version 0.5.17) |
| flashinfer | 0.2.6+metax3.10.1.3torch2.10 |
| Benchmark GPU | physical **6**, MetaX C500, PCI `0000:3b:00.0`, UUID `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13` |
| Capture GPU | physical 2 (server pid 33248, `CUDA_VISIBLE_DEVICES=2`), same C500 model |

The capture server (pid 33248, cwd `/tmp/kda-metax/capture`) had **no
PYTHONPATH override** — it ran the site-packages SGLang above, so the captured
symbol and the probed installed source are the same build.

## Deployed call chain (every hop verified in the installed packages)

```text
Qwen3 decoder layer
  -> sglang/srt/layers/layernorm.py::RMSNorm.forward_cuda   (line 675;
     residual path at line ~845: fused_add_rmsnorm(x, residual, self.weight.data,
     self.variance_epsilon); result = x, residual)
  -> sglang.srt.layers.layernorm.fused_add_rmsnorm
     (module-level name bound at layernorm.py:164: from sgl_kernel import fused_add_rmsnorm)
  -> sgl_kernel/elementwise.py::fused_add_rmsnorm            (lines 173-211;
     plain Python wrapper: _has_flashinfer and dtype in {fp16, bf16} and not
     torch.compiler.is_dynamo_compiling() -> flashinfer branch)
  -> flashinfer/norm.py::fused_add_rmsnorm                   (lines 122-156;
     @register_custom_op("flashinfer::fused_add_rmsnorm",
     mutates_args=("input", "residual")); enable_pdl forced False on MetaX)
  -> get_module_attr("fused_add_rmsnorm") -> gen_norm_module().build_and_load()
  -> AOT module: /opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so
```

**Loaded `.so` read from `/proc/self/maps` after live calls**
(`tests/probe_deployed.py`, full log in `docs/probe_deployed.log`):

- `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so`  ← the executing kernel
- `/opt/conda/lib/python3.12/site-packages/mcoplib/_C.abi3.so` (loaded by sgl_kernel import; not on the bf16 fused-add path)
- `/opt/conda/lib/python3.12/site-packages/mcoplib/sgl_kernel.cpython-312-x86_64-linux-gnu.so` (torch ops registration; the bf16 path dispatches to flashinfer, not to `torch.ops.sgl_kernel.fused_add_rmsnorm`)
- `/opt/conda/lib/python3.12/site-packages/mcoplib/sgl_grouped_gemm_cuda.cpython-312-x86_64-linux-gnu.so` (unrelated, loaded by sgl_kernel import)

The adapter calls `sgl_kernel.fused_add_rmsnorm` — the exact function object
the capture hooked. Importing `sgl_kernel` loads **no sglang module** (verified
in the probe), satisfying task-local isolation.

## Kernel semantics (shipped source, re-verified on chip)

`flashinfer/data/include/flashinfer/norm.cuh`:
`FusedAddRMSNormKernel` (lines 373-456) and `FusedAddRMSNormKernelOptimized`
(lines 460-518; D=4096 bf16 satisfies its divisibility static_asserts):

1. `s = float(input) + float(residual)` — fp32 add.
2. `sum_sq += s*s` — variance over the **fp32 sum before bf16 rounding**.
3. `residual <- bf16(s)` — rounded in-place store.
4. `rms_rcp = rsqrt(sum_sq/d + eps)`.
5. `input <- bf16(s * rms_rcp * (weight_bias + float(weight)))`, `weight_bias = 0`
   on the standard RMSNorm path — normalized from the fp32 fused value held in
   registers/smem, not from the rounded residual.

On-chip verification against an fp32 torch oracle (probe, M ∈ {1, 8, 181, 8192}):
residual **bit-exact** to `bf16(x0+r0)` at every shape; normalized-x max_abs
error ≤ 1.56e-2 (bf16 output rounding + fp32 reduction order); weight unmutated;
return value `None`. Exact aliasing `x is residual` yields `norm(2x)*w` in the
shared buffer (max_abs 0.0 vs that oracle). Strided rows are accepted by the
deployed API.

## Source vs binary

The wheel ships `data/csrc/norm.cu` + `data/include/flashinfer/norm.cuh`, but
the running module is the prebuilt `norm.so` (AOT). This is therefore a
**binary/API baseline**, not a source baseline. The shipped header is used
only to pin the cast order of the oracle; the oracle is independent torch math.

## Round-2 verification (2026-12-10)

- Re-probed on the target container through the task-owned remote runner:
  Python 3.12.11; torch 2.10.0+metax3.10.1.3; mcTriton
  3.6.0+metax3.10.1.3torch2.10; MACA 3.10.1.11 (KMD 2.15.9); sgl_kernel
  0.4.6.post1; flashinfer 0.2.6+metax3.10.1.3torch2.10; mcoplib
  0.4.13+g7419a0a.maca3.9.0.31.torch2.10.
- Physical GPU 6, PCI `0000:3b:00.0`, UUID
  `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13`. Under `CUDA_VISIBLE_DEVICES=6`
  the runtime's logical device 0 reports UUID
  `e10795df-ae93-e389-eb71-d7d9026d7d13`; `bench/metax_gate.py` now asserts
  this match on every parent/worker, so a visibility mix-up cannot be
  attributed to physical 6.
- Loaded baseline binary (read from `/proc/self/maps` after live calls):
  `/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so`.
  Its sha256 is recorded per result row in `bench/results.jsonl`
  (`baseline_binary_sha256`); the baseline adapter's symbol is still the exact
  `sgl_kernel.fused_add_rmsnorm` object the capture hooked.
- Importing `sgl_kernel` loads no `sglang` module; the isolation gate now runs
  after the adapter import in every worker so it can detect contamination
  introduced by that import chain.

## Round-1 asserted identity (2026-12-11)

- The adapter now PINS identity instead of only recording it:
  `EXPECTED_BINARY_SUFFIX = "flashinfer/data/aot/norm/norm.so"`,
  `EXPECTED_BINARY_SHA256 = 5b59e5aff217449ce2cf970f5c7ecc23d7fad60ed4c74a41057650ef5f2cc24a`,
  `EXPECTED_VERSIONS = {"sgl_kernel": "0.4.6.post1", "flashinfer":
  "0.2.6+metax3.10.1.3torch2.10"}`.
  `loaded_binary_path()` raises if the pinned module is absent,
  `assert_loaded_binary()` raises on a sha256 mismatch, and
  `assert_versions()` raises on package drift (sgl_kernel falls back to its
  module `__version__` because the wheel ships no importlib metadata).
- `bench/correctness.py` calls `assert_versions()` before the grid and
  `assert_loaded_binary(force=True)` after loading the AOT module; every
  benchmark worker calls both before its timing window. A drift aborts the
  worker instead of being recorded as a result.
- `probe__baseline_identity_assertions` verifies the correct pins pass and
  that wrong sha, wrong suffix and wrong version each raise, and a
  monkey-patch of the bound `sgl_kernel.fused_add_rmsnorm` symbol is rejected
  by `assert_baseline_callable()`. The authoritative run is from the clean
  worktree at commit `576bd11` (`/tmp/kda-ev10/llm/qwen3_8b__fused_add_rmsnorm_metax`);
  provenance records the measured commit and the scoped clean state.
