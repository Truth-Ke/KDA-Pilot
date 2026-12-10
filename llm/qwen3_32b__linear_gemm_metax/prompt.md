# KDA Prompt: qwen3_32b__linear_gemm_metax

Target GPU: **MetaX C500** (MACA). Optimize `torch.nn.functional.linear` —
unquantized **BF16 dense Linear, bias=None** — as called by Qwen3-32B BF16 at
**TP=2** on C500. Weights verified intact (17/17 shards).

## Shapes

Full-model projections: hidden 5120, intermediate 25600, 64 heads / 8 KV heads,
head_dim 128. At TP=2 the **per-rank** shapes are what the capture records:

| Projection | full (N, K) | TP=2 per-rank (N, K) |
| --- | --- | --- |
| `qkv_proj` | (10240, 5120) | (5120, 5120) |
| `o_proj` | (8192, 8192) | (4096, 8192) |
| `gate_up_proj` | (51200, 5120) | (25600, 5120) |
| `down_proj` | (5120, 25600) | (5120, 12800) |

Use the **captured** shapes, not this table — it is orientation only.

## Baseline

Deployed path is ATen `F.linear`. On the sibling 8B task the optimized
`bf16_gemm_dispatch` branch was **never taken** (0 captured calls). Verify
whether that holds here too rather than assuming.

**`torch.mm(x, weight.t(), out=o)` was measured bitwise-identical to
`F.linear(x, weight)`** on the 8B task, so destination-passing is available on
both sides without degrading to allocation-return. Re-verify here.

## Candidate route and the known blocker

MCTlassEx first: `/opt/maca/include/mctlassEx/mctlassEx.h` exposes only
ContiguousGrouped / GroupGemm / FuseMoe / Scaled descriptors — **no plain BF16
dense API**. So Ex does not match and MCTlass Base is the route.

**Known result from the sibling 8B task: MCTlass Base is 2-6x SLOWER than ATen on
every production shape.** The named bound: the SDK's only bf16 dense
specializations are tile 128x128x128 (nn/nt/tn/tt) plus `bf16_nt_128x256x64` and
`bf16_tt_256x256x64` — **no small-M / GEMV tile**, while decode (M=1..8) dominates
call count.

Your job is to test whether the **two non-128x128x128 tiles** change that
conclusion for these larger N/K shapes, and to separate wrapper cost
(`initialize()` + metadata H2D) from kernel cost. If they do not win, report
NO-GO with the same named bound and the measured evidence. Do not fabricate a win.

`static_assert(Gemm::GemmKernel::Mma::MacaSpecialTag)` must pass — it catches the
empty primary template. `can_implement()` always returns success; guard shapes
yourself.

## Acceptance

Correctness first, two error layers, bf16 atol 7e-2 / rtol 2e-2 frozen before
tuning. Event and wall reported separately; wall primary. Floor **0.96** from
this chip's A/A spread. Record build target, compile command and the **actual
loaded .so path**.

Follow `llm/docs/metax_kernel_optimization_rules.md` + `llm/docs/llm_correctness_contract.md`.
