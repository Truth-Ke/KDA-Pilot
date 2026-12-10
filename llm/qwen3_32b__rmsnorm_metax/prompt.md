# KDA Prompt: qwen3_32b__rmsnorm_metax

Target GPU: **MetaX C500** (MACA). Optimize the SGLang kernel path behind
`sglang.srt.layers.layernorm.rmsnorm` — the **plain, no-residual, no-quant BF16
RMSNorm**, hidden size **5120**, eps 1e-6.

Model: Qwen3-32B BF16 dense, TP=2, served on C500. Weights verified intact
(17/17 safetensors shards open cleanly).

## Why this task is not a copy of the 8B one

`llm/qwen3_8b__rmsnorm_metax` is the verified reference for hidden **4096**. This
task is hidden **5120**, which is **not a power of two**. The reference kernel's
`EVEN` fast path (block == N, mask elided) therefore does **not** apply here:
`next_power_of_2(5120) = 8192`, so 37.5% of the block is masked-off lanes.

That changes the optimization problem. Directions worth measuring:

1. Split the row across programs (e.g. 5120 = 4096 + 1024, or 5 x 1024) so no
   lane is wasted, with a two-pass or split-reduction for the sum of squares.
2. Tune `BLOCK` / `num_warps` for the masked path specifically.
3. Multiple rows per program at mid M.

Do **not** assume the 4096 tuning transfers. Re-measure.

## Known platform facts (re-verify, do not assume)

- Deployed chain: `RMSNorm.forward_cuda` -> `torch.ops.sglang.rmsnorm` ->
  `flashinfer.norm.rmsnorm` -> AOT `flashinfer/data/aot/norm/norm.so`.
  This is a **binary/API baseline**, not a source baseline.
- `torch.cuda.current_stream()` costs **~4.2 us** on this MACA build. Use
  `torch._C._cuda_getCurrentRawStream(dev)` (~0.1 us, same value).
- Caching the CompiledKernel and calling `kernel.run(...)` directly costs
  ~6.4 us vs ~14 us for the normal Triton dispatch path. `bound_args` INCLUDES
  the constexpr args. `kernel[grid](...)` returns the CompiledKernel.
- Cache key must include the device index; first compile under
  `with torch.cuda.device(idx)`.
- On hidden 4096 the reference achieved wall geomean ~1.13 (prefill 1.2-1.35x,
  decode parity). Treat that as a starting hypothesis, not a target for 5120.

## Acceptance

Correctness first (two error layers, bf16 atol 7e-2 / rtol 2e-2, frozen before
tuning). Report **event and wall** per row; wall is primary. Regression floor
**0.96**, derived from this chip's measured A/A spread — not B200's 0.97.
`1.2x` is the aspiration; parity/regression is NO-GO with a named bound.

Follow `llm/docs/metax_kernel_optimization_rules.md` + `llm/docs/llm_correctness_contract.md`.
