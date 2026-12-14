# Vendor / mcoplib integration request — weighted top-k sum in the W4A8 down-GEMM epilogue

Request ID: `GAP-MOE-01` / `mctlassEx-combine`
Date: 2026-12-14
Owner: `dsv41_flash__moe_down_gemm_epilogue_metax` (KDA-Pilot)
Status: **BLOCKED-VENDOR.** Gate 1A is complete as a CPU-only package; **no
usable C500/C550 (`xcore1000`) per-channel int8xint4 combine surface is
currently available.** The request below remains the narrow scoping ask. The
deployment is `ssh -p 49477 root@10.140.158.130` (host
`kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0`): SGLang 0.5.22,
sgl_kernel 0.4.9, MACA 3.10.0.10.dsv41, mcoplib 0.4.15. No code was changed;
this is the deliverable that replaces an in-tree KDA candidate until a
deployable combine instantiation exists. The earlier 10.201.6.8 (0.5.19 /
MACA 3.10.1.11) probe is **non-deployment** and is used only as a contrast.

## 1. One-page summary

The deployed C550 W4A8 MoE writes every expert's down-GEMM output to
`intermediate_cache3` and then launches a separate AOT `moe_sum_reduce` to
form `out[t] = scale * sum_k w[t,k] * down_out[t,k]`. In reported external
provenance (kda-router2 Gate 0; not re-measured or re-verified in Gate 1A,
and no raw trace is packaged here), the reduce runs at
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

- `FusedMoeGEMM` W4A8 per-channel GEMM: C `(batch_size*topk, N)` bf16 (the
  deployed W4A8 branch passes a 3-D `(M, topk, N)` view; the wrapper's
  accepted rank is unverified and must be declared), and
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
    topk_weights,            # contract A: unit/absent (weight already in C);
                             # contract B: applies weights, fast mode only
    weight_contract="A",     # A: mul_routed_weight=True; B: mul_routed_weight=False
    scales..., combine_scale=1.5, combine_mode="exact",
    out=out_hidden_states,                            # token-major (M, N) bf16
)
```

Required semantics:

- per-channel int8 A × int4 B (deployed W4A8), C bf16;
- output token-major `(M, N)` bf16; `t = token_ids[i] // topk`. For contract
  A, `out[t,n]` sums the contributions and the routed weight is already inside
  `C`; for contract B, the combine applies `w =
  topk_weights.view(-1)[token_ids[i]]` exactly once (flattened `(M*topk,)`
  layout, fast mode only);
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
the sum, one RNE cast per output element (`:117-118` scale, `:123-130` cast).
Measured symbol `moe_sum_reduce_kernel<1,6>`.

### 5.2 Modes

| mode | requirement | expected parity |
|---|---|---|
| `exact` | keep the per-expert arithmetic, round each contribution to bf16 RNE, accumulate in fp32 in k order, apply 1.5, cast once | `max_abs_diff == 0` target |
| `fast-staged` | deterministic fp32 k-ascending staged accumulation, scale at the final cast | same-bf16-`C` case: 0 ULP (the skipped cast is a no-op); fp32-`C` case: a declared measured band + model QA; graph-replay stability |
| `fast-atomic` | fp32 atomic accumulation, order not fixed, scale at the final cast | measured ULP distribution + model QA; no one-ULP guarantee; a measured replay bound; never bitwise |

bf16 atomics are not acceptable as the default (rounding at every add).
Prefer a per-token serialized fp32 accumulator or a deterministic
counter-based reduction. If the design stages every route in fp32, the full
cost is `M*topk*N*4` bytes (312.0 MB at M = 2,539), not `M*N*4`; that is
unlikely to win and must be accounted for in the vendor's repro.

**Deterministic fast-staged versus order-nondeterministic atomic.** The
`fast-staged` row above covers a deterministic fp32 k-ascending staged
combine. An atomic combine whose order varies between runs is a separate
`fast-atomic` design: it can only be accepted under a measured replay ULP
distribution and the model-QA gate, never under a bitwise-exact claim, a
graph-replay bitwise claim, or a one-ULP guarantee. The vendor must say which
design the API implements.

A one-ULP bound is only meaningful when the fast candidate consumes the same
bf16 `C` values as the exact path; then the skipped per-contribution cast is a
no-op and the difference is 0 ULP. If the candidate keeps an fp32 `C` or
applies the routed weight before the sum (contract B), cancellation can make
the difference orders of magnitude larger than one ULP; such a design needs a
declared measured band and the model-QA gate, not a one-ULP pass criterion.

**Deployed reducer versus candidate combine.** The deployed
`moe_sum_reduce` reads a contiguous `(M, topk, N)` buffer, sums all `topk`
slots in ascending `k`, and overwrites `out`; it has no sentinel skip. A
filtered `-1` slot must already be zero in `C`. A candidate that accumulates
must zero its output explicitly. Padded or topk-major strides are a
candidate-API contract, not deployed reducer behavior. `topk_weights` is the
flattened `(M*topk,)` tensor used by the Triton kernel
(`w = topk_weights.view(-1)[token_ids[i]]`), not a 2-D index.

### 5.3 Acceptance

Acceptance is mode-specific; a single blanket ULP rule is not acceptable.

- **Exact contract A:** `max_abs_diff == 0` and mismatch count 0 on every
  production row; no ULP tolerance. This is the only bitwise target.
- **Fast-staged:** 0 bf16 ULP when it consumes the same bf16 `C` as Arm A
  (the skipped cast is a no-op); deterministic k-ascending fp32 accumulation;
  graph capture + 10 replays bitwise identical. If the candidate keeps an
  fp32 `C`, no one-ULP bound applies: a declared measured band plus the
  model-QA gate is required instead.
- **Fast-atomic:** a measured replay ULP distribution plus model QA; never a
  one-ULP guarantee, a bitwise claim, or a graph-replay bitwise claim.
- **Shared acceptance:** `-1`/filtered experts no-op; per-channel scales;
  `combine_scale` exactly once; shared add / no-combine / LoRA untouched.
- **Model QA if not bitwise:** ≥100 prompts byte compare, GSM8K noise band,
  logprob drift (report §11.4).

## 6. Shape grid

| M (tokens) | C rows (`M*6`) | reduce traffic |
|---:|---:|---:|
| 176 | 1,056 | 12.6 MB |
| 2,539 | 15,234 | 182.0 MB (reported external 1.17 %, unverified) |
| 8,368 | 50,208 | 599.8 MB |
| 16,384 | 98,304 | 1,174.4 MB |

Plus the 35-shape mHC/MoE grid frozen in `bench/workloads.json` (the report
§11.4 policy is not a serving-shape list). Fixed:
`N=5120`, `K=288` (TP8), `topk=6`, `E=384` local, bf16 C, int8 A per-token,
int4 B per-channel.

Full fp32 top-k staging, if the design writes every route, is `M*topk*N*4`:
21.6 MB at M=176, 312.0 MB at M=2,539, 1,028.3 MB at M=8,368, and 2,013.3 MB
at M=16,384. The request expects the vendor repro to account for this traffic
and to prefer a per-token serialized accumulator or deterministic finalize
over a full top-k staging buffer.

## 7. Performance target

- `moe_sum_reduce_kernel<1,6>` 38 calls/step / 5,042.9 µs at M=2,539 (reported
  external) → 0 in the candidate arm.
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
| enabling `--enable-fused-moe-sum-all-reduce` | takes the mctlass W4A8 branch, which ignores the flag; the branch then passes a 3-D `C` (`out_slice`) instead of the per-expert `intermediate_cache3`, does not consult `mctlass_output_supported`, and does not flatten `C` like the FP8 branch; correctness hazard |

The per-surface hash comparison against the non-deployment container is in
`docs/gap0.md` §1.2. The non-deployment evidence is contrast only and is not
used for the go/no-go.

## 12. Gate 1A contract package (2026-12-14)

This section is the acceptance package for a future wheel. It is CPU-only and
does not assert that a vendor implementation exists.

### 12.1 Numerical oracle

The reference contract, stated per weight contract:

```text
Contract A (deployed form; the routed weight is inside C):
C_A[t*topk + k, n] = bf16_rne( acc_fp32(t,k,n) * a_scale[t] * b_scale[e,n] * w[t,k] )
out[t, n]          = bf16_rne( ( sum_{k=0..5} float(C_A[t*topk + k, n]) ) * 1.5 )

Contract B (candidate GEMM with mul_routed_weight=False; fast mode only):
C_B[t*topk + k, n] = bf16_rne( acc_fp32(t,k,n) * a_scale[t] * b_scale[e,n] )   # no w
out[t, n]          = bf16_rne( ( sum_{k=0..5} float(C_B[t*topk + k, n]) * w[t,k] ) * 1.5 )
```

- `exact` mode: each per-expert contribution is rounded to bf16 RNE before the
  fp32 k-ascending accumulation; the scale is applied after the sum; one final
  bf16 RNE cast. This is the only mode that can be bitwise identical to the
  deployed reducer, and it applies to contract A only.
- `fast-staged` mode: fp32 staged accumulation without the
  per-contribution bf16 rounding, scale after the sum, one cast; 0 ULP when
  it consumes the same bf16 `C` as exact, otherwise a declared measured band,
  plus the model-QA gate.
- `fast-atomic` mode: fp32 atomic accumulation, order not fixed; accepted only
  under a measured replay ULP distribution and model QA, never a one-ULP
  guarantee or a bitwise claim.
- Contract A (preferred for exactness): the deployed GEMM keeps
  `mul_routed_weight=True`, so the weight is already inside `C`; the combine
  must not multiply by `topk_weights` again.
- Contract B (fast only): the candidate GEMM uses `mul_routed_weight=False`;
  the combine applies `topk_weights` before the sum. This cannot be bitwise
  exact against the deployed path.
- The output is zero-initialized before the combine; sentinel rows
  (`token_id == -1` or padded) contribute nothing; the scale and weight are
  applied exactly once; route order is ascending `k`.

Reference implementation and frozen vectors:
`tools/golden_oracle.py`, `tools/golden_vectors.json`, tested by
`tools/test_golden_oracle.py` (SHA-256 values are in
`docs/evidence/artifact_manifest_20261214.json`). The oracle is a contract
reference, not a validation of the deployed binary or the vendor kernel.

### 12.2 ABI and dataflow requested

The vendor response must specify:

- the exact function or output-mode signature, descriptor/enum layout, and
  default-off selection;
- input and output dtypes and layouts (int8 A per-token, int4 B per-channel,
  bf16 C, bf16 token-major output), including the accepted `C` rank/shape
  (2-D `(M*topk, N)` or 3-D `(M, topk, N)`) and the flattening rule;
- the per-channel scale tensor shape/layout and where the scale is applied;
- the `topk_weights` shape and application point (contract A or B);
- the `token_ids`/`sorted_token_ids`/`expert_ids`/`num_tokens_post_padded`
  mapping, or the explicit adapter for EP `packed_recv_*`;
- `-1`/filtered-expert semantics, routed-scaling placement, workspace, stream,
  symmetric-memory requirements, graph-capture rules, and deterministic-order
  guarantees;
- a standalone repro at M = 176 / 2,539 / 8,368 / 16,384 with sentinel rows and
  graph replay, using the `bench/workloads.json` grid.

### 12.3 Wheel re-check list

Before accepting a wheel: record the wheel version, `libmctlassEx.so` SHA-256,
header SHA-256, and wrapper SHA-256; run
`tools/classify_vendor_surface.py` on the six-axis record; re-run
`tools/verify_gate0_evidence.py` with the new hashes; and do not trust a
vendor summary or a symbol string. The re-entry commands are in
`docs/reentry_checklist.md`.

### 12.4 Rejection rule

A launch-fused reduce that still writes and reads `C` does not remove the
materialization and must be rejected. The request is for an output-combine
path, not a reducer launch fusion.

### 12.5 Boundary

This request is additive to `kda-tasks/moe-gemm-c550` (input-side silu+quant
and the vendor W4A8 grouped GEMM surface). The fused TP all-reduce remains
comm_overlap C7 and is not part of this request. No hand-written CUDA/mcTriton
candidate is proposed; no vendor binary is patched.
