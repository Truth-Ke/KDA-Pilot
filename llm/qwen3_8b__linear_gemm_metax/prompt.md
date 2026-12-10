# KDA Prompt: qwen3_8b__linear_gemm_metax

Target GPU: **MetaX C500** (MACA). Optimize the SGLang kernel path behind:

- `torch.nn.functional.linear`

Unquantized **BF16 dense Linear, bias = None**, as actually called by Qwen3-8B
on MetaX. Grouped / MoE / quantized GEMM are different contracts and are not
this task.

## Why this task

Captured from a real MetaX deployment: Qwen3-8B BF16, TP=1, eager, one C500.
14544 production calls across 52 distinct production shapes in the captured window. The four weight
shapes are the model's real projections:

| Projection | weight `(N, K)` | calls per M |
| --- | --- | --- |
| `qkv_proj` | `(6144, 4096)` | 2664 at M=1 |
| `o_proj` | `(4096, 4096)` | 2664 at M=1 |
| `gate_up_proj` | `(24576, 4096)` | 2664 at M=1 |
| `down_proj` | `(4096, 12288)` | 2664 at M=1 |

M values observed: 1, 5, 6, 7, 8, 20, 46, 181, 721, 809, 1291, 2251, 4501, 8192.
M=1 (decode) accounts for 10656 of 14544 production calls. **Decode is a GEMV regime, not a
GEMM regime** — do not assume a tile tuned for large M helps the dominant row.

## Deployment call chain (verified in the installed packages)

```text
Qwen3 decoder layer
  -> sglang.srt.layers.linear.{QKVParallel,RowParallel,MergedColumnParallel}Linear
  -> UnquantizedLinearMethod.apply               (sglang/srt/layers/quantization/unquant.py)
  -> torch.nn.functional.linear                  (ATen)
```

`UnquantizedLinearMethod.apply` has an optimized branch guarded by
`get_bf16_gemm_backend().is_optimized()`, which routes to
`_bf16_gemm_dispatch_impl` (flashinfer split-K / Hopper GEMV / CuteDSL).
**That branch was never taken in this deployment**: a capture targeting
`_bf16_gemm_dispatch_impl`, `bf16_gemm_dispatch`, `_flashinfer_pr4266_bf16_gemm`,
`_hopper_bf16_gemv` and `_cutedsl_bf16_gemm` recorded **zero** calls, while
`F.linear` recorded 80064 (14544 inside labelled production windows). The backend is `AUTO` / not optimized on this build.

So the real baseline is the **ATen `F.linear` path**, and the interesting
question is whether an explicit MCTlass GEMM beats whatever ATen dispatches to
on MACA. Establish what ATen actually launches before claiming a win.

## Contract

- `x` BF16 `(M, K)` contiguous, `weight` BF16 `(N, K)` contiguous
  (row-major, i.e. `weight` is stored transposed relative to the math),
  `bias = None`.
- Output BF16 `(M, N)` contiguous.
- Math: `out = x @ weight.T`, FP32 accumulation.
- No input is mutated.

## Candidate route

**MCTlass** (GEMM category). Check **MCTlassEx first**, but only adopt it on an
exact match of dtype, layout, stride, alignment and confirmed binary
instantiation. If Ex has no match, use **MCTlass Base**.

Platform probe evidence for this container: `/opt/maca/include/mctlass` and
`/opt/maca/include/mctlassEx` exist, `/opt/maca/lib/libmctlassEx.so` exists,
`mxcc` is at `/opt/maca/mxgpu_llvm/bin/mxcc`. `cmake` is **not** installed, so a
CMake-driven mcoplib rebuild is not available here; compile with `mxcc`
directly. `cmake_maca` exists at `/opt/maca/tools/cu-bridge/tools/cmake_maca`.

A wiki snapshot records that on some SDKs `mctlass::gemm::device::Gemm` compiles
but selects an empty primary specialization, and that a verified C500 FP16/BF16
dense path used `MacaGemmGrouped` with `problem_count=1`. That is a **lead for
this SDK, not a rule** — verify against the installed headers and, above all,
against real output. `can_implement()` and `Status::kSuccess` are not output
checks.

## Baseline

Call the deployed `F.linear` through a task-local adapter with matching
signature, argument order, stream behaviour and output-allocation policy. If
the deployed interface can only return a freshly allocated output, use
allocation-return on **both** sides and report the operator call cost
separately. Record the ATen kernel actually launched.

## Acceptance

Correctness first, then benchmark. Freeze the FP32-accumulation oracle and the
baseline error envelope before tuning. Report **event and wall** latency per
row; wall is primary for standalone call cost. Record the build target, compile
command, and the **actual loaded `.so` path** — a stale `.so` silently measures
the baseline. `1.2x` target; parity/regression NO-GO; no executable API route
BLOCKED with the missing item named.

Follow `llm/docs/metax_kernel_optimization_rules.md` (MCTlass / mcTriton only)
+ `llm/docs/llm_correctness_contract.md`.