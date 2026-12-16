# KDA Prompt: qwen3_8b__rmsnorm_metax

Target GPU: **MetaX C500** (MACA). Optimize the SGLang kernel path behind:

- `sglang.srt.layers.layernorm.rmsnorm`

This is the **plain, no-residual, no-quant BF16 RMSNorm** call. The residual path
(`fused_add_rmsnorm`) and the quantized paths are separate contracts and are
**not** this task.

## Why this task

Captured from a real MetaX deployment, not from an NVIDIA profile. Qwen3-8B BF16,
TP=1, eager, one C500. In the captured window the plain RMSNorm call fired 101
times inside labelled production windows, across 13 distinct production shapes
(22 frozen rows total, including 9 warmup-only regression rows); **74 of those calls were the decode row
`(1, 4096)`**. Decode dominates call count, prefill dominates bytes moved. Both
regimes are in the frozen workload and both must be reported.

## Deployment call chain (verified in the installed packages)

```text
Qwen3 decoder layer
  -> sglang.srt.layers.layernorm.RMSNorm.forward_cuda      (no residual, no quant)
  -> sglang.srt.layers.layernorm.rmsnorm                    (= torch.ops.sglang.rmsnorm)
  -> flashinfer.norm.rmsnorm
  -> flashinfer.norm._rmsnorm_impl                          (torch custom op)
  -> AOT module  flashinfer/data/aot/norm/norm.so
```

The deployed kernel is an **AOT-prebuilt** module, not a JIT build:
`/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so`.
Its source ships alongside (`data/csrc/norm.cu`, `data/include/flashinfer/norm.cuh`)
but the running binary is the prebuilt one. This task therefore uses a
**binary/API baseline** and says so; do not claim a source baseline while
calling the prebuilt module.

`enable_pdl` is accepted by the API and forced to `False` on MetaX.

## Contract

- Inputs: `x` BF16 `(M, 4096)` contiguous, `weight` BF16 `(4096,)` contiguous,
  `eps = 1e-6`.
- Output: BF16 `(M, 4096)`, contiguous. The deployed API accepts an `out=`
  tensor; both sides use preallocated destination-passing outputs.
- No input is mutated. No residual.
- Semantics: `out = x * rsqrt(mean(x^2) + eps) * weight`, accumulated in FP32.

## Candidate route

The recorded experiment used mcTriton. For new work, check MCTlass first
and assess the current dataflow under the MetaX rules §3.

Known starting evidence from the platform probe: a naive one-program-per-row
mcTriton kernel beats the deployed baseline on large prefill rows
(~1.23–1.28x at M >= 1024) but **loses on decode** (~0.6x at M=1) because
mcTriton's Python dispatch overhead (~15 us) exceeds the deployed C++ path
(~9 us). Treat that as the central problem of this task, not as a measurement
artifact. A candidate that only wins on prefill is a partial result and must be
reported per-row.

Directions worth trying, in rough order of expected value:

1. Reduce per-call Python/launch overhead on the decode path (cached grid and
   kernel handle, precomputed constexpr, avoiding per-call `next_power_of_2`
   and dict construction).
2. Tune `BLOCK` / `num_warps` / `num_stages` per hidden size; 4096 elements is
   one row and the reduction shape matters.
3. Multiple rows per program for mid-size M; vectorized loads.
4. Shape-specialized dispatch with **baseline fallback** for every uncovered
   shape, recorded in `docs/dispatch.md`.

## Baseline

Call the deployed API through a task-local adapter with the same signature,
argument order, stream behaviour and output-allocation policy as the candidate.
Record package versions and the loaded `.so` path in `docs/baseline_source.md`.

## Acceptance

Correctness first, then benchmark. Two error layers (baseline-vs-oracle,
candidate-vs-baseline), tolerances frozen before tuning. Report **event and
wall** latency per row; wall latency is the primary metric for standalone call
cost. `1.2x` is the target; parity or regression is NO-GO; a missing executable
route is BLOCKED with the missing item named.

Follow `llm/docs/metax_kernel_optimization_rules.md` (MCTlass / mcTriton only)
+ `llm/docs/llm_correctness_contract.md`.