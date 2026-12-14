# Vendor / mcoplib integration request — weighted top-k sum in the W4A8 down-GEMM epilogue

Request ID: `GAP-MOE-01` / `mctlassEx-combine`
Date: 2026-12-14
Owner: `dsv41_flash__moe_down_gemm_epilogue_metax` (KDA-Pilot)
Status: **re-opened by the deployment surface; request for scoping.** The
deployment is `ssh -p 49477 root@10.140.158.130` (host
`kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0`): SGLang 0.5.22,
sgl_kernel 0.4.9, MACA 3.10.0.10.dsv41, mcoplib 0.4.15. No code was changed;
this is the deliverable that replaces an in-tree KDA candidate until a
deployable combine instantiation exists. The earlier 10.201.6.8 (0.5.19 /
MACA 3.10.1.11) probe is **non-deployment** and is used only as a contrast.

## 1. One-page summary

The deployed C550 W4A8 MoE writes every expert's down-GEMM output to
`intermediate_cache3` and then launches a separate AOT `moe_sum_reduce` to
form `out[t] = scale * sum_k w[t,k] * down_out[t,k]`. The reduce runs at
101 % of the copy roofline (1,372 GB/s) and costs **5,042.9 µs/step =
1.17 %** of the 432.1 ms production EXTEND step at M = 2,539 (38 calls ×
132.7 µs). The only way to remove it is to stop materializing the per-expert
tensor.

The deployment's MACA 3.10.0.10 ships a **new combine surface** that the
non-deployment 3.10.1.11 did not have:
`MaskedGroupedGEMMCombine` /
`mctlassExMaskedGroupGemmCombine`, which fuses a masked grouped GEMM with a
top-k weighted combine through symmetric buffers. It is the right concept,
but it does **not** match the deployed target today:

- only `GemmMaskedGroupedCombine<mctlassExArch3>` is instantiated; the kernel
  names are `c600u_...` FP4/FP8-blockwise; the C500/C550
  `mctlassEx_xcore1000.mcfb` has no `*_combine_*` kernel;
- the Python wrapper is gated on `is_blockwise=True`; the deployed model is
  **per-channel** int4/int8 (`group_size=null`);
- it consumes EP-style `packed_recv_src_info` / `packed_recv_layout_range` and
  symmetric signals, not the deployed `moe_align_block_size` /
  `sorted_token_ids` path;
- the deployed SGLang 0.5.22 does not import or call it.

**Ask:** provide a **C500/C550 (xcore1000) per-channel int8×int4 combine**
instantiation, preferably as an extension of the existing
`mctlassExMaskedGroupGemmCombine` with a routing contract compatible with the
deployed `FusedMoeGEMM` (`token_ids`/`expert_ids` + token-major output), or
equivalently as a per-channel combine output mode on `FusedMoeGEMM`. If the
C600U combine kernel can be retargeted to C550, say so and provide a repro.

## 2. Deployment reference path (0.5.22, 49477)

| hop | path:line |
|---|---|
| model MoE dispatch | `srt/models/deepseek_v2.py:1064` → `forward_normal` (`:1263`) |
| runner passes `routed_scaling_factor` | `srt/layers/moe/moe_runner/triton.py:170` |
| fusion flag (default `False`, not on the launch command) | `srt/arg_groups/fields/exec_.py:774-777`; `srt/layers/moe/moe_runner/triton_utils/fused_moe.py:697-706` |
| output buffer `(M, topk, hidden)` | `.../fused_moe.py:1097` |
| down pass `mul_routed_weight` | `.../fused_moe.py:1154` |
| W4A8 branch calls `FusedMoeGEMM` with `C` | `kernels/ops/moe/fused_moe_triton_kernels.py:1022-1044` |
| Python wrapper (deployment 3.10.0.10) | `/opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py:93-98,135-143` |
| AOT reduce call | `.../fused_moe.py:1217` |
| reduce source | `mcoplib op/sglang/csrc/moe/moe_sum_reduce.cu:72-129` |
| new combine surface (deployment) | `mctlassEx/MaskedGroupedGEMMCombine.py:114-153`; `mctlassEx.h:444-469` |

Model: `/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel/config.json`
(sha256 `0c8fb673...`), `hidden=5120`, `moe_intermediate_size=2304`,
`n_routed_experts=384`, `topk=6`, `routed_scaling_factor=1.5`, per-channel
4-bit weights / 8-bit token activations. TP8/EP1; down `N=5120`, `K=288`.
The down GEMM is called with `mul_routed_weight=True`, so `C` already contains
`w[t,k]`.

## 3. What exists and what is missing

### 3.1 Exists

- `FusedMoeGEMM` W4A8 per-channel GEMM: C `(batch_size*topk, N)` bf16,
  `mul_routed_weight` scales the per-expert store.
- `MaskedGroupedGEMMCombine` (3.10.0.10 only): masked grouped GEMM + top-k
  combine, EP symmetric-buffer layout, `topk_weights`, `mask`,
  `packed_recv_src_info`, `packed_recv_layout_range`.
- `mctlassExMaskedGroupGemmCombine` C API (`mctlassEx.h:444-469`).

### 3.2 Missing for this deployment

- **C500/C550 (xcore1000) combine kernel**: only `arch3`/`c600u` FP4/FP8
  blockwise instantiations were found; the xcore1000 fatbin has only
  `int8_masked_group_gemm`.
- **Per-channel int8×int4 combine**: the Python wrapper is blockwise-only;
  the deployed model is per-channel.
- **Standard-routing contract**: the deployed path uses
  `sorted_token_ids`/`expert_ids`/`moe_align_block_size`, not EP
  `packed_recv_*`; a combine variant that accepts the deployed routing (as
  `FusedMoeGEMM` does) avoids a dispatcher rewrite.
- **SGLang wiring**: zero references to `MaskedGroupedGEMMCombine` in the
  deployed 0.5.22 tree.
- **`FusedMoeGEMM` output mode**: still absent (no `out`/combine/sum arg).

## 4. Requested API (either option; names negotiable)

### 4.1 Option 1 — extend the combine API (preferred)

Expose a C500/C550 per-channel variant with a `FusedMoeGEMM`-compatible
routing contract, e.g.:

```python
MaskedGroupedGEMMCombine(...).__call__(
    gemm_shapes=[M, N, K],
    A, B, C, mask,
    token_ids, expert_ids, num_tokens_post_padded,   # standard routing
    topk_weights,
    scales..., combine_scale=1.5, combine_mode="exact",
    out=out_hidden_states,                            # token-major (M, N) bf16
)
```

Required semantics:

- per-channel int8 A × int4 B (deployed W4A8), C bf16;
- output token-major `(M, N)` bf16; `out[t,n]` accumulates the top-k
  contributions; `t = token_ids[i] // topk`, `w = topk_weights[token_ids[i]]`;
- `combine_scale` applied after the k-sum, before the single bf16 cast;
- `-1`/filtered experts contribute nothing; `out` zero-init contract stated;
- default off / current `C` behavior unchanged.

### 4.2 Option 2 — `FusedMoeGEMM` combine output mode

Add a descriptor attribute (proposed
`MCTLASS_EX_FUSE_MOE_DESC_OUTPUT_MODE = 8`) and Python kwargs
(`combine_output`, `out`, `combine_scale`, `combine_mode`) to the per-channel
W4A8 `FusedMoeGEMM`; in `COMBINE` mode `C` is replaced by the token-major
`out`. This is the same arithmetic as Option 1 with the existing
`token_ids`/`expert_ids` routing.

## 5. Numerics

### 5.1 Deployed reference oracle

```text
C[t*topk+k, n] = bf16_rn( acc_fp32(t,k,n) * a_scale[t] * b_scale[e,n] * w[t,k] )
out[t,n]       = bf16_rn( ( sum_{k=0}^{5} float(C[t*topk+k, n]) ) * 1.5 )
```

`moe_sum_reduce.cu` confirms: fp32 accumulators, k ascending 0..5, scale after
the sum, one RNE cast (`:99-129`). Measured symbol
`moe_sum_reduce_kernel<1,6>`.

### 5.2 Modes

| mode | requirement | expected parity |
|---|---|---|
| `exact` | keep the per-expert arithmetic, round each contribution to bf16 RNE, accumulate in fp32 in k order, apply 1.5, cast once | `max_abs_diff == 0` target |
| `fast` | fp32 atomic/staging, order not fixed, scale at the final cast | ≤1 bf16 ULP + model QA; graph-replay stability |

bf16 atomics are not acceptable as the default (rounding at every add).
Prefer fp32 staging + final cast or a deterministic counter-based reduction.

### 5.3 Acceptance

1. Standalone A/B vs deployed `FusedMoeGEMM + moe_sum_reduce` on the same
   inputs: `max_abs_diff`, ULP histogram, mismatch count; prefer 0, else
   ≤1 ULP.
2. Graph capture + 10 replays: bitwise stable (or reject for graph capture).
3. `-1`/filtered experts no-op; per-channel scales; `combine_scale` exactly
   once; shared add / no-combine / LoRA untouched.
4. Model QA if not bitwise: ≥100 prompts byte compare, GSM8K noise band,
   logprob drift (report §11.4).

## 6. Shape grid

| M (tokens) | C rows (`M*6`) | reduce traffic |
|---:|---:|---:|
| 176 | 1,056 | 12.6 MB |
| 2,539 | 15,234 | 182.0 MB (measured 1.17 %) |
| 8,368 | 50,208 | 599.8 MB |
| 16,384 | 98,304 | 1,174.4 MB |

Plus the 35-shape mHC/MoE grid and report §11.4 serving shapes. Fixed:
`N=5120`, `K=288` (TP8), `topk=6`, `E=384` local, bf16 C, int8 A per-token,
int4 B per-channel.

## 7. Performance target

- `moe_sum_reduce_kernel<1,6>` 38 calls/step / 5,042.9 µs at M=2,539 → 0 in
  the candidate arm.
- Net prefill improvement ≥0.9 % at M=2,539; no grid shape regresses >1 %.
- Report kernel and full-path times, per shape, same stream/allocation policy.

## 8. Host integration (our side, after a C550/per-channel surface lands)

1. One env/flag, default **OFF**; keep `--enable-fused-moe-sum-all-reduce`
   untouched.
2. In the `use_int4_w4a8` branch, pass the combine API/out buffer and the same
   scalar the reducer receives; skip `moe_sum_reduce` for that arm.
3. Guard outside the verified shape set; fall back to the deployed path.
4. Do not bundle the TP all-reduce (comm C7).

## 9. Deliverables requested from the vendor

1. Confirmation of whether a C500/C550 (xcore1000) **per-channel int8×int4**
   combine instantiation exists or can be built; if yes, a wheel/SDK build,
   version, and `libmctlassEx.so` sha256.
2. A standalone repro at M = 176/2,539/8,368/16,384, topk=6, N=5120, K=288,
   including `-1` experts and graph replay.
3. An API note: preserved C arithmetic, accumulation order/rounding,
   determinism, and whether the standard `token_ids`/`expert_ids` routing is
   accepted.
4. If the C600U combine kernel can be retargeted to C550, the exact command
   and constraints.

## 10. Coordination and boundary

- Output-side, additive to `kda-tasks/moe-gemm-c550` Option B (input-side
  silu+quant) and Option D (W4A8 grouped GEMM). File in one vendor thread.
- The fused TP all-reduce part of NV's `FUSE_SUM_ALL_REDUCE` is **comm C7**,
  separate; not bundled.
- Not mhc_pre F; not rmsnorm_quant/MoE quant.
- No vendor-binary patching, no hand-written CUDA.

## 11. Appendix — checked surfaces

| surface | deployment status |
|---|---|
| `mctlassEx.FusedMoeGEMM` (3.10.0.10) | 175 lines, 30-arg pybind, adds `scale_t`/`use_hier_scale`; **no combine/output mode** |
| `mctlassExEpilogueType` | 21 values, scale/bias/AZP/pergroup + blockwise; no sum/combine |
| `mctlassExFuseMoeDescAttributes_t` | 8 routing attrs; no output mode |
| `MaskedGroupedGEMMCombine` (3.10.0.10) | new; blockwise-gated; EP-style `packed_recv_*`; not imported by SGLang |
| `mctlassExMaskedGroupGemmCombine` | C API exists (`mctlassEx.h:444`); only `GemmMaskedGroupedCombine<arch3>` (c600u FP4/FP8 blockwise) instantiated |
| public `mctlass_moe_gemm.h` | identical hash to non-deployment; W4A16 only; no reduction |
| `mctlass_mega_masked_group_gemm` | int8×int8; per-topk `(n_group,m,hidden)`; not a summed W4A8 hook |
| enabling `--enable-fused-moe-sum-all-reduce` | takes the mctlass W4A8 branch, which ignores the flag; correctness hazard |

The per-surface hash comparison against the non-deployment container is in
`docs/gap0.md` §1.2. The non-deployment evidence is contrast only and is not
used for the go/no-go.
