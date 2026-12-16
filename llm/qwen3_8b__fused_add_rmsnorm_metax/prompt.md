# KDA Prompt: qwen3_8b__fused_add_rmsnorm_metax

Target GPU: **MetaX C500** (MACA). Optimize the SGLang kernel path behind:

- `sglang.srt.layers.layernorm.fused_add_rmsnorm`

This is the **in-place Add-RMSNorm** call: the residual in-place update is part
of the task contract, not an optional extra. The plain no-residual RMSNorm
(`qwen3_8b__rmsnorm_metax`) and the quantized paths are separate contracts and
are **not** this task.

## Why this task

Captured from a real MetaX deployment, not from an NVIDIA profile. Qwen3-8B
BF16, TP=1, eager, one C500. `fused_add_rmsnorm` is the HOTTEST norm op in the
capture: 40032 total calls, **7272 production calls inside the marker windows**
(vs 110 production calls for plain `rmsnorm`); 5328 of the 7272 are the decode
row `(1, 4096)`. Decode dominates call count, prefill dominates bytes moved.
Both regimes are in the frozen workload and both must be reported.

## Deployment call chain (verified in the installed packages)

```text
Qwen3 decoder layer
  -> sglang.srt.layers.layernorm.RMSNorm.forward_cuda   (residual is not None)
  -> sglang.srt.layers.layernorm.fused_add_rmsnorm
     (= the module-level name imported from sgl_kernel at layernorm.py:164)
  -> sgl_kernel.elementwise.fused_add_rmsnorm(input, residual, weight, eps)
  -> flashinfer.norm.fused_add_rmsnorm   (custom op "flashinfer::fused_add_rmsnorm",
     mutates_args=("input", "residual"); enable_pdl forced False on MetaX)
  -> AOT module  flashinfer/data/aot/norm/norm.so
```

The deployed kernel is an **AOT-prebuilt** module, not a JIT build:
`/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so`.
Its source ships alongside (`data/csrc/norm.cu`,
`data/include/flashinfer/norm.cuh`) but the running binary is the prebuilt one.
This task therefore uses a **binary/API baseline** and says so; do not claim a
source baseline while calling the prebuilt module.

## Contract (verified against the installed source AND a torch oracle)

- Inputs: `x` BF16 `(M, 4096)` contiguous, `residual` BF16 `(M, 4096)`
  contiguous, `weight` BF16 `(4096,)` contiguous, `eps = 1e-6`.
- Argument order exactly as captured: `(x, residual, weight, eps)`.
- **IN-PLACE on BOTH buffers**, return value `None`:
  - `residual_new = bf16(float(x) + float(residual))` — single fp32 add +
    round; the deployed residual is bit-exact to this.
  - `x_new = bf16(s * rsqrt(mean(s^2) + eps) * weight)` where `s` is the
    **fp32 sum before rounding** (cast order pinned from norm.cuh
    `FusedAddRMSNormKernel*` and re-verified on chip).
- `weight` is never mutated. No output allocation: the outputs ARE the two
  input buffers.
- Exact aliasing `x is residual` is accepted by the deployed kernel and yields
  `norm(2x)*w` in the shared buffer; the candidate must agree (verified in
  `bench/correctness.py`). Partial overlap is a race in both implementations
  and never occurs in the captured deployment.

## Correctness requirements (llm_correctness_contract.md, Norm category)

- Verify **both** mutated buffers: the updated residual AND the normalized
  output, each against the fp32 oracle and against the baseline.
- Two error layers: baseline-vs-fp32-oracle first (establish the envelope),
  then candidate-vs-baseline and candidate-vs-oracle. bf16 tolerance
  **atol=7e-2, rtol=2e-2**, frozen before tuning.
- Each timed call needs its **own fresh initial state**, prepared OUTSIDE the
  timed region on BOTH sides (rules §8). Never accumulate repeatedly into one
  residual buffer and call it the same workload. The adapter implements
  per-side state pools; `bench/benchmark.py` carries the minimal documented
  prepare-hook delta (see `docs/benchmark_method.md`).
- Check aliasing, dtype, stride, device, NaN/Inf, and that weight is unchanged.
- Edge rows beyond the captured grid: rows {2, 38} at hidden 4096, an
  alternate eps, plus aliasing and strided probes.

## Candidate route

The recorded experiment used mcTriton. For new work, check MCTlass first
and assess the current dataflow under the MetaX rules §3.

Measured dispatch facts on this container (re-verified by
`tests/probe_deployed.py`, see `docs/run_log.md`):

- `torch.cuda.current_stream()` costs ~4.0 us; use
  `torch._C._cuda_getCurrentRawStream(device_index)` (~0.09 us, same value).
- `kernel[grid](...)` Python dispatch costs ~15.5 us/call; caching the
  CompiledKernel and calling `kernel.run(gridX, gridY, gridZ, stream, function,
  packed_metadata, None, None, None, *bound_args)` costs ~7.1 us.
  **bound_args INCLUDES the constexpr arguments**, in signature order.
  `kernel[grid](...)` RETURNS the CompiledKernel, so capture it on the first
  (compiling) call, under `with torch.cuda.device(idx)`.
- The deployed baseline costs ~10.8 us wall at M=1, so a naive mcTriton
  dispatch LOSES on decode no matter how good the kernel is. The cached-run
  path is the central lever: decode is 73% of production calls.
- The cache key MUST include the device index and everything Triton
  specializes on (shapes, strides, int-arg divisibility, pointer 16-byte
  alignment).

This is a 3-tensor-traffic kernel (read x, read residual, write residual,
write x = ~2x the bytes of plain RMSNorm). At M=8192 the probe measured
193.9 us event time ≈ 1.39 TB/s effective — memory-bound. **Measure, do not
assume the plain-RMSNorm tuning wins**: sweep num_warps for the fused-add
traffic pattern (`tests/tune_warps.py`) and record the sweep.

## Baseline

Call the deployed symbol `sgl_kernel.fused_add_rmsnorm` (the exact function
object the capture hooked) through a task-local adapter with the same
signature, argument order, stream behaviour and in-place policy as the
candidate. Never import sglang in the measurement process. Record package
versions and the loaded `.so` path in `docs/baseline_source.md`.

## Acceptance

Correctness first, then benchmark. Report **event and wall** latency per row;
wall latency is the primary metric for standalone call cost. `1.2x` is the
target; parity or regression is NO-GO with a named active bound; a missing
executable route is BLOCKED with the missing item named. A candidate that only
wins on prefill is a partial result and must be reported per-row.

Follow `llm/docs/metax_kernel_optimization_rules.md` (MCTlass / mcTriton only)
+ `llm/docs/llm_correctness_contract.md`.
