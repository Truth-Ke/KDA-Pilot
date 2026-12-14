# GAP-MOE-01 Gate 0 — W4A8 down-GEMM weighted-sum epilogue (deployment 49477)

Date: 2026-12-14. Mode: `cpu_only_source_api_audit`. **No GPU command, no
service start/stop/signal, no docker exec into other containers, no code
integration, no vendor-binary modification.** The deployment container was
inspected read-only over SSH while it was serving a Gate 3 window.

## 0. Provenance correction and verdict

**The deployment is `ssh -p 49477 root@10.140.158.130`** (host
`kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0`), not the previously
probed `10.201.6.8` container. The 10.201.6.8 probe (SGLang 0.5.19, MACA
3.10.1.11) is **non-deployment evidence**: it is kept only as a surface
contrast and is **not used for the go/no-go**. All deployment facts below are
from 49477 paths and hashes.

| question | corrected answer |
|---|---|
| Is there a hook on the deployment? | **Yes — the in-tree route is RE-OPENED.** The deployment's MACA 3.10.0.10 adds `MaskedGroupedGEMMCombine` / `mctlassExMaskedGroupGemmCombine`, a masked-grouped-GEMM plus top-k combine API that does not exist in the 3.10.1.11 surface. |
| Can it be deployed for GAP-MOE-01 today? | **No — conditional NO-GO for immediate deployment.** The only instantiated combine template is `GemmMaskedGroupedCombine<mctlassExArch3>` with `c600u` FP4/FP8-blockwise kernels; there is no xcore1000/C550 combine kernel and no per-channel int8×int4 combine path. The Python wrapper is gated on `is_blockwise=True`, while the deployed model is per-channel. The deployed SGLang 0.5.22 does not import or call the module. |
| Task verdict | **BLOCKED-VENDOR** (Gate 1A); the Gate 0 route is re-opened as a vendor-extension feasibility, with a narrowed request: extend the existing combine kernel family to C500/C550 + per-channel int8×int4 (or add a per-channel combine output mode to `FusedMoeGEMM`). No in-tree candidate is deployable until that lands. |
| GPU slot needed now? | **No.** Gate 1A is a CPU/API confirmation with the vendor. No representative Triton W4A8 upper bound exists (the Triton kernel has no int8×int4-W4A8 B path; the W4A8 branch is mctlassEx-only). |
| Boundary | Not mhc_pre F, not rmsnorm_quant/MoE quant, not comm C7. The fused TP all-reduce part of NV's `FUSE_SUM_ALL_REDUCE` stays **comm C7, separate**. |

### 0.1 Gate 1A status (2026-12-14): BLOCKED-VENDOR

No usable C500/C550 (`xcore1000`) per-channel int8xint4 combine surface is
currently available. The narrow statement is deliberate: a **C600U/blockwise**
combine **API** exists, but the deployable per-channel surface for this target
does not.

| axis | result | evidence |
|---|---|---|
| API/header presence | PASS (the API exists) | `docs/evidence/verify_gate0_local_20261214.json`; recorded `mctlassEx.h` and wrapper hashes |
| arch instantiation | FAIL — only `GemmMaskedGroupedCombine<mctlassExArch3>` / c600u | recorded `libmctlassEx.so` `35bb2c97...`; c600u combine kernel names |
| xcore1000 combine kernel | FAIL — the fatbin has only `Mck_int8_masked_group_gemm_*` | recorded `mctlassEx_xcore1000.mcfb` inventory |
| per-channel scale | FAIL — the wrapper is `is_blockwise=True`; the model is per-channel | recorded `MaskedGroupedGEMMCombine.py` `772bb7e5...` |
| routing contract | FAIL — EP `packed_recv_*` only; the deployment uses `token_ids`/`expert_ids` | recorded wrapper and `mctlassEx.h` signatures |
| Python reachability | FAIL — zero deployed SGLang references | Gate 0 grep; `docs/evidence/probe_summary_49477_20261214.md` |

Coordinator action: forward
`docs/vendor_request_moe_down_gemm_epilogue.md` to the mctlassEx owner and copy
the `moe-gemm-c550` escalation owner. No GPU slot is requested; no GPU
benchmark, service action, or vendor-contact claim was made. The re-entry
procedure is `docs/reentry_checklist.md`; the Gate 2 protocol is
`docs/gate2_harness_spec.md`. The measured prize below is unchanged and is
provenance, not a Gate 1A measurement.

The measured prize is unchanged and is **reported external provenance
(kda-router2 Gate 0), not re-measured or re-verified in Gate 1A**; no raw
trace or NCU artifact is packaged here: `moe_sum_reduce_kernel<1,6>` consumes
**5,042.9 µs/step = 1.17 %** of the 432.1 ms production EXTEND step at
M = 2,539 (38 calls × 132.7 µs), and the kernel runs at **1,372 GB/s = 101 %**
of the conservative copy roofline. Only removing the materialization — a
GEMM-epilogue/combine change — can remove that cost
(`AUDIT: docs/dossier_moe_down_gemm_sum_epilogue.md:14-29,111-126`;
`kda-router2/docs/gate0.md:42,67-93`).

---

## 1. Deployment provenance and per-surface hash comparison

### 1.1 Deployment identity (49477)

| item | probed value / path |
|---|---|
| Host / container | `10.140.158.130:49477`, hostname `kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0` |
| MACA SDK | `3.10.0.10.dsv41` (`/opt/maca` → `/opt/maca-3.10.0`; `/opt/maca/Version.txt`) |
| SGLang source | `/root/metax_sglang/python`, `BASE_VERSION = "0.5.22"` (`sglang/_build_version.py:7`); installed dist-info is stale `0.5.21+detached...` |
| Deployed MoE files | hash-identical to the pinned `a5817cbe` snapshot (the kernel file is the pinned blob plus the recorded two-line patch); the current shared checkout has moved — see §1.3's provenance correction |
| sgl_kernel | `0.4.9+maca0.0.0.0.torch2.10.0` |
| mcoplib | `0.4.15+g28d5782.maca3.9.0.31.torch2.10` |
| torch / triton | `2.10.0+metax3.10.0.4.dsv41` / `3.6.0+metax3.10.0.4.dsv41torch2.10`; `torch/version.py:6` reports `cuda = '11.6'` |
| flashinfer | `0.2.6+metax3.10.0.4.dsv41torch2.10` |
| Model | `/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel/config.json`, sha256 `0c8fb6739599b7f6dbb26216502a56e27f0c3fb54a41e20e30cf3d52fc5782d6`; `hidden=5120`, `moe_intermediate_size=2304`, `n_routed_experts=384`, `n_shared_experts=1`, `topk=6`, `routed_scaling_factor=1.5`, `norm_topk_prob=true`; **per-channel W4A8** (`compression_config`: FusedMoE weights 4-bit `strategy=channel`, `group_size=null`; activations 8-bit `strategy=token`) |
| Launch (read-only `ps`) | `/opt/conda/bin/python -m sglang.launch_server --model-path /mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel --tp-size 8 --pp-size 1 --dp-size 1 --ep-size 1 ... --moe-runner-backend auto --quantization compressed-tensors ...`; **no `--enable-fused-moe-sum-all-reduce`** → default `False` |
| Baseline kind | **binary/API baseline** for mctlassEx (closed wheel + published header); **source baseline** for the reducer (`MCOPLIB` 0.4.15) |

### 1.2 Per-surface hash comparison

`NON-DEPLOY` = the earlier `10.201.6.8` container (0.5.19 / MACA 3.10.1.11),
kept **only as contrast**. `DEPLOY` = 49477.

| surface | `NON-DEPLOY` 10.201.6.8 | `DEPLOY` 49477 | delta |
|---|---|---|---|
| `libmctlassEx.so` | `82dbecd1...` · 358,625,080 B · 2026-11-06 12:43 | `35bb2c9725...` · 554,477,760 B · 2026-11-07 17:17 | **different** (+195.9 MB) |
| `mctlassEx.h` | `ad51cba1...` · 445 lines | `6809b894...` · 473 lines | **different**; new combine API + T-scale attrs |
| `mctlass_moe_gemm.h` | `df5bceab...` | `df5bceab...` | **identical** |
| `maca_linear_combination_moe.h` | `101595f6...` | `101595f6...` | **identical** |
| `mctlassEx/FusedMoeGEMM.py` | `901ec2d7...` · 8,132 B · 168 lines | `55043afb...` · 8,652 B · 175 lines | **different**; adds `scale_t`/`use_hier_scale`, no combine |
| `mctlassEx/MaskedGroupedGEMMCombine.py` | **absent** | `772bb7e5...` · 8,847 B · 199 lines | **new surface** |
| `mctlassEx/__init__.py` | no combine import | `2ec08dbc...`; imports `MaskedGroupedGEMMCombine` | **different** |
| `mctlassExIn.cpython-*.so` | not compared | `4bf1f302...` · 777,400 B | deployment pybind |
| `__mctlassExIn__.cpython-*.so` | not compared | `1f945755...` · 577,536 B | deployment pybind |
| `MegaMaskedGroupedGEMM.py` | 8,166 B | `6e80809d...` · 8,166 B | same size; not a combine hook |
| `sglang` source | 0.5.19 wheel (non-deployment) | 0.5.22 tree; hashes = pinned `a5817cbe` snapshot (kernel file = pinned blob + recorded patch) | deployment source |

### 1.3 Deployed SGLang source identity

The following 49477 files hash-identically to the pinned `a5817cbe` snapshot
(and, for `fused_moe_triton_kernels.py`, to the pinned blob plus the recorded
two-line patch), so the `MX:` line numbers below **are** the deployment line
numbers. The current shared checkout has moved; see the provenance correction
below.

| file | sha256 (both trees) |
|---|---|
| `srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | `09cbd6660a68472cdcd084a0c976f8bb6d4a91a5f21819139fdaa9a7e1d68375` |
| `kernels/ops/moe/fused_moe_triton_kernels.py` | `528dd238763a71d2205792f18a63ceb671c5e3e167b64d30796d15cd90c944cf` |
| `srt/arg_groups/fields/exec_.py` | `85bb41566ee52e6432aa43c8a9c14dd1c1c541de6da3f496eb68db1dbe02f9fa` |
| `srt/models/deepseek_v2.py` | `8d8cac255d8fbf9433a4f5d276c81f11f561dfe85c8b7bc7630d20e97fc0aaee` |
| `srt/layers/moe/moe_runner/base.py` | `200a97cb92dff7853dd4befb954e57fdde0c78313892a6473cccb420b366d3b7` |
| `srt/layers/moe/fused_moe_triton/layer.py` | `bd993c4f9c6c808cbfaa4f49aac8c5c6e82bae441d09ffa58f9347f287d2e54b` |
| `srt/server_args.py` | `96a1a494f05da505cf0109c32c0f03dddd43f350e1e034e6741751d3a5a97ce8` |
| `srt/configs/deepseek_v4.py` | `d512c0f2499c082db5466b7ac47786d74213303871824b32e06e52599a0859d1` |

**Provenance correction (2026-12-14, Gate 1A).** The deployment source is
reproduced from the pinned commit `a5817cbe`, not from the current shared
worktree. At `a5817cbe`, the seven non-kernel files hash to the recorded
deployment values; `fused_moe_triton_kernels.py` hashes `e10aa7a4...`, and
applying the recorded two-line `kernel_key` patch yields the recorded
deployment hash `528dd238...`. The shared `/home/tk/work_new/metax_sglang`
checkout has since moved to `15ec9fce` (clean) and is **not** the deployment
snapshot; its current files must not be used for Gate 2. The local mcoplib
source is `e83f730`; the deployment is `0.4.15+g28d5782`. The machine-checkable
form of this correction is in
`docs/evidence/verify_gate0_local_20261214.json` (pinned blob, reconstructed
hash, current-worktree drift).

**Citation macros.**

- `DEPLOY` = 49477, `/root/metax_sglang/python` and `/opt/maca-3.10.0`.
- `MX` = local `/home/tk/work_new/metax_sglang` at the pinned `a5817cbe`
  snapshot; hash-identical to `DEPLOY` for the files in §1.3 (the kernel file
  is the pinned blob plus the recorded two-line patch). The current shared
  checkout has moved; see the provenance correction in §1.3.
- `SDK` = `/opt/maca-3.10.0` on 49477.
- `WHEEL` = `/opt/conda/lib/python3.10/site-packages/mctlassEx` on 49477.
- `MCOPLIB` = `/home/tk/work_new/mcoplib-0.4.15` @`e83f730`; deployment
  dist-info is `0.4.15+g28d5782`.
- `NON-DEPLOY` = 10.201.6.8, contrast only.
- `NV` = `/home/tk/work_new/data/nv_sglang` @`03f956ea` (reference only).
- `AUDIT` = the gap-audit dossier; `WIKI` = MetaX-KernelWiki
  @`738a1268...`; `RULES` = `llm/docs/metax_kernel_optimization_rules.md`.

---

## 2. Deployed call chain (SGLang 0.5.22, 49477)

```
DeepseekV2MoE.forward                       DEPLOY: srt/models/deepseek_v2.py:1064 -> forward_normal (:1263)
  -> runner scale arg                       DEPLOY: srt/layers/moe/moe_runner/triton.py:170
  -> _fused_moe_kernel_sequence             DEPLOY: srt/layers/moe/moe_runner/triton_utils/fused_moe.py:736
       fusion flag                          DEPLOY: .../fused_moe.py:697-706
       intermediate_cache3 alloc            DEPLOY: .../fused_moe.py:1097
       zero out_slice (only if fused)       DEPLOY: .../fused_moe.py:1112-1113
       down pass mul_routed_weight          DEPLOY: .../fused_moe.py:1154
  -> invoke_fused_moe_kernel                DEPLOY: kernels/ops/moe/fused_moe_triton_kernels.py:796
       elif use_int4_w4a8: gemm(C)          DEPLOY: .../fused_moe_triton_kernels.py:1022-1044
       (C = intermediate_cache3, token-major (M, topk, N), bf16; dead predicate at :857-866)
  -> FusedMoeGEMM.__call__                  WHEEL: FusedMoeGEMM.py:93-98 (signature), :135-143 (pybind)
  -> moe_sum_reduce(x, out, scale)          DEPLOY: .../fused_moe.py:1217
       AOT sgl_kernel.moe_sum_reduce        DEPLOY: .../fused_moe.py:65,89,91
  -> mcoplib moe_sum_reduce_kernel<1,6>     MCOPLIB: op/sglang/csrc/moe/moe_sum_reduce.cu:72-129
  -> finalize: maybe_fuse_routed_scale_and_shared_add
                                            DEPLOY: srt/models/deepseek_v2.py:1417-1422
```

The deployment's W4A8 branch still passes `C` directly to the closed
`FusedMoeGEMM` (`.../fused_moe_triton_kernels.py:1022-1044`) with no combine
argument. `mctlass_output_supported` is computed at `:857-866` but never
consumed (grep finds only the definition), so the guard is dead in the
deployment as well.

The 10.201.6.8 0.5.19 chain is **not** the deployment; it is not used for the
verdict. It differed only in line numbers and in lacking the new combine
surface (§3.8).

---

## 3. Surface audit (deployment MACA 3.10.0.10)

### 3.1 Python `mctlassEx.FusedMoeGEMM` (deployment)

`WHEEL: FusedMoeGEMM.py` is 175 lines, sha256 `55043afb...`. Signature at
`:93-98` is the same 17 positional arguments (`A,B,C,scale_a,scale_b,bias,
topk_weights,token_ids,expert_ids,num_tokens_post_padded,mul_routed_weight`),
and the pybind call at `:135-143` has **30 positional arguments**: it adds
`scale_t` and `use_hier_scale` before `kernel_key`. New defaults:
`is_scale_a_1d=True`, `scale_t=None`, `use_hier_scale=False`
(`:12-39`). **There is still no `out`, `output_mode`, `combine`, `sum`,
`reduce`, `atomic`, or `token_major` argument.** `C` remains
`(batch_size*topk, N)` bf16 and `mul_routed_weight` only scales the
per-expert store.

### 3.2 C API `mctlassEx.h` (deployment)

`SDK: include/mctlassEx/mctlassEx.h` is 473 lines, sha256 `6809b894...`.

- `enum mctlassExEpilogueType` (`:106-129`) is **unchanged**: 21 values
  (19 scale/bias/AZP/pergroup + 2 blockwise). No sum/reduce/combine/atomic/
  token-major output.
- `enum mctlassExFuseMoeDescAttributes_t` (`:175-184`) is **unchanged**:
  8 routing attributes. No output mode.
- The generic descriptor gains T-scale attributes
  (`MCTLASS_EX_DESC_T_SCALE_POINTER = 25`, `..._T_SCALE_ORDER = 26`,
  `:170-172`), which are FP4 hierarchical-scale plumbing, not a combine.
- **New:** `mctlassExMaskedGroupGemmCombine` (`:444-469`) takes
  `a, b, l2_res, c, a_scales, b_scales, topk_weights, mask,
  packed_recv_src_info, packed_recv_layout_range, local_signal, nvl_signal,
  remote_buffer_offsets_ptr, num_ranks, rank_idx, num_tokens, num_blocks,
  num_topk, m, n, k, num_experts_per_rank, use_e2m1fp4x2, stream`.

### 3.3 New Python `MaskedGroupedGEMMCombine` (deployment only)

`WHEEL: MaskedGroupedGEMMCombine.py` is 199 lines, sha256 `772bb7e5...`;
`__init__.py` imports it (`:9`). The class (`:11`) allocates a symmetric
buffer and signals; `__call__` (`:114`) is **gated on
`if self.config["is_blockwise"]:` (`:145`)** and only then calls
`mctlass_blockwise_masked_group_combine_gemm` (`:153`) with
`A, B, self.l2_res, C, scale_a, scale_b, topk_weights, mask,
packed_recv_src_info, packed_recv_layout_range, local_signal, nvl_signal,
remote_buffer_offsets_gpu, num_ranks, rank_idx, num_tokens, num_blocks,
num_topk, M, N, K, n_group, is_b_e2m1fp4x2`.

Contract implications:

- it is a **blockwise** API (`is_blockwise=True`, default `group_size=128`);
  the deployed model is **per-channel** (`group_size=null`);
- it requires an **EP/DeepEP layout** (`mask`, `packed_recv_src_info`,
  `packed_recv_layout_range`, symmetric buffers, `nvl_signal`), not the
  deployed standard `moe_align_block_size`/`sorted_token_ids` layout;
- the deployed SGLang 0.5.22 tree has **zero** references to
  `MaskedGroupedGEMMCombine` or `masked_group_combine` (grep over
  `/root/metax_sglang/python/sglang` and the installed site-packages);
  it is not wired into the serving path.

### 3.4 Closed binary `libmctlassEx.so` (deployment)

`SDK: lib/libmctlassEx.so` is 554,477,760 B, sha256 `35bb2c97...`.

- The only combine template instantiation is
  `GemmMaskedGroupedCombine<13mctlassExArch3>` (`nm -D`), and the combine
  kernel names are:
  `Mck_mctlass_c600u_fp4bf16_blockwise_masked_group_gemm_combine_tn_bsall_wave2_256t_topk`
  and
  `Mck_mctlass_c600u_fp8_blockwise_1d2d_masked_group_gemm_combine_tn_bsall_wave2_n256_256t_topk`.
- The C500/C550 fatbin `mctlassEx_xcore1000.mcfb` contains only
  `Mck_int8_masked_group_gemm_*` kernels — **no `*_combine_*` kernel**. The
  `mctlassEx_xcore1500/1600` fatbins contain `Mck_c600_*_masked_group_gemm`
  kernels, also no combine names. The combine path is therefore **C600U
  (arch 3), FP4/FP8 blockwise**, not C550.
- The FuseMoe kernel-key table remains scale/bias only; no
  `Sum/Reduce/Combine/Atomic/TokenMajor/OutMode` epilogue variant exists for
  `FusedMoeGEMM`.
- Pybind exports add `mctlass_blockwise_masked_group_combine_gemm`; there is
  no per-channel combine entry point.

### 3.5 Public headers and Mega

- `SDK: include/mctlass/frontend_op/mctlass_moe_gemm.h` is byte-identical to
  the non-deployment copy (`df5bcea...`): `epilogueParams` is only
  scale/weight; public headers expose no W4A8; `MacaLinearCombinationMoe`
  has no reduction.
- `SDK: include/mctlass/epilogue/thread/maca_linear_combination_moe.h` is
  byte-identical (`101595f...`), a pointer holder with no `operator()`.
- `MegaMaskedGroupedGEMM.py` is unchanged in size (8,166 B); its
  `mctlass_mega_masked_group_gemm` remains int8×int8 and writes a per-topk
  `(n_group, m, hidden)` buffer, not a summed output. It is not a hook.

### 3.6 Hook-check result matrix (deployment)

| axis required for an in-tree MCTlassEx match | result |
|---|---|
| dtype (int8 A × int4 B × bf16 C, per-channel) | closed wheel has the per-channel FuseMoe GEMM; the new combine API does **not** expose per-channel int4 |
| output layout | `FusedMoeGEMM` still writes `C` `(batch_size*topk, N)`; no token-major combine output |
| scale layout | deployed per-channel; combine API is `is_blockwise=True` / blockwise FP4-FP8 |
| grouping / routing | combine API needs EP-style `packed_recv_*` + mask; deployed uses `moe_align_block_size` |
| arch / binary instantiation | only `GemmMaskedGroupedCombine<arch3>` (C600U); no xcore1000/C550 combine kernel |
| reachability | the module is not imported by the deployed SGLang |
| **combine hook** | **exists, but fails the C550/per-channel/routing axes** |

### 3.7 Non-deployment contrast (10.201.6.8)

The 10.201.6.8 surface had **no** `MaskedGroupedGEMMCombine.py`, no
`mctlassExMaskedGroupGemmCombine`, a 358 MB `libmctlassEx.so` and a 445-line
`mctlassEx.h`. It therefore **understated** the vendor surface. Its evidence
is retained only in §1.2 and the evidence appendix and is not used for the
go/no-go.

---

## 4. Golden formula and numerical contract

### 4.1 Deployed observable semantics (0.5.22)

Let `t` be the token, `k ∈ [0,6)` the routing slot, `e` the expert,
`i` the sorted row with `token_ids[i] = t*topk + k`:

```text
C[t*topk + k, n] = bf16_rn( acc_fp32(i, n) * a_scale[t] * b_scale[e, n] * w[t, k] )   (1)
out[t, n]        = bf16_rn( ( sum_{k=0}^{5} float( C[t*topk + k, n] ) ) * scale )      (2)
```

- The down GEMM is called with
  `mul_routed_weight = (not apply_router_weight_on_input) and (not no_combine)`
  (`DEPLOY: .../fused_moe.py:1154`; defaults `False`/`False` → `True`), and
  the mctlassEx docstring says `mul_routed_weight` scales the GEMM output by
  the routing weight. The weight is **inside `C`**.
- The reducer signature has no weight tensor — only `x`, `out`, `scale` —
  confirming the weight is already in `x`.

### 4.2 Exact reduce order and scale point (deployment)

`MCOPLIB: op/sglang/csrc/moe/moe_sum_reduce.cu`:

- one warp per token; each lane owns 8 contiguous bf16 values (`BF16Vec8` at
  `:55-67`; the measured static kernel is `:70-134`);
- k ascending `0..TOPK-1`, 8 fp32 accumulators, `#pragma unroll 8`
  (`:100-114`);
- `a0 *= scale; ... a7 *= scale` **after** the sum (`:117-118`);
- one bf16 RNE cast **per output element** (`__float2bfloat16_rn`, `:123-130`),
  then a 16-byte store;
- TOPK=6 selected by `case 6: LAUNCH_KERNEL(6)` (`:644`); measured symbol
  `moe_sum_reduce_kernel<1,6>` (`kda-router2/docs/gate0.md:42,73-78`).
- The `num_tokens <= 32` `torch.compile` reduction path and the
  `topk == 2 && routed_scaling_factor == 1.0` `torch.add` path are separate
  and outside the oracle's measured contract.

**Local source identity (audit, not deployment binary):** the local
`mcoplib-0.4.15` checkout is release `mcoplib_0.4.15` at commit `e83f730`;
`op/sglang/csrc/moe/moe_sum_reduce.cu` has sha256
`7abcb8092924e90735dd9743ca279f95baa26506cc72baedd402c93b3b58ce8f`.
The deployment dist-info is `0.4.15+g28d5782`, and commit `28d5782` is absent
from the local repository, so this source is **source-consistent but
binary-unverified** until Gate 2 compares against the deployed reducer.

**Scale point:** after the k-sum, before the single cast. **Scale value:**
`routed_scaling_factor = 1.5` on the deployment path. The runner passes
`self.config.routed_scaling_factor` (`DEPLOY: .../triton.py:170`); the DSV4
config default is 1.5 (`DEPLOY: srt/configs/deepseek_v4.py:89`; model
`text_config` also 1.5). The `if not _is_cuda ...` multiply at
`deepseek_v2.py:1386-1394` is skipped because `_is_cuda` is true on this
deployment (`torch/version.py:6` reports `cuda = '11.6'`; the service is
running on 8 GPUs). The finalize helper's non-fused branch (the deployed
W4A8 quant method is not one of the MXFP4/ExpertPack classes) only does
`routed += shared` (`DEPLOY: srt/layers/quantization/
mxfp4_flashinfer_trtllm_moe.py:518-520`), with no second scale. Therefore
`moe_sum_reduce` receives **1.5** and is the only scale point. Gate 2 should
still instrument the scalar once.

### 4.3 What the combine output must reproduce

Because `C` is bf16, the deployed sum adds **bf16-rounded** contributions.

| mode | arithmetic | parity |
|---|---|---|
| **EXACT** | keep the existing per-expert scale/weight math, round each contribution to bf16 RNE, accumulate in fp32 in ascending k order, multiply by `scale`, cast once | `max_abs_diff == 0` target |
| **FAST-STAGED** | deterministic fp32 k-ascending staged accumulation, scale at the final cast | same-bf16-`C` case: 0 ULP (the skipped cast is a no-op); fp32-`C` case: a declared measured band + model QA, not a one-ULP claim; graph-replay stability required |
| **FAST-ATOMIC** | order-nondeterministic fp32 accumulation, scale at the final cast | measured ULP distribution + model QA; no one-ULP guarantee; only if a replay bound is demonstrated; never bitwise |

The vendor must not change the `a_scale * b_scale * w` arithmetic that
produces the deployed `C`; the safest contract is "keep the per-expert value
and only change where it is stored/accumulated." Output row =
`token_ids[i] // topk`; weight = `topk_weights[token_ids[i]]` (the SGLang
Triton convention: `MX: .../fused_moe_triton_kernels.py:495,329-331`).

### 4.4 Edge conditions

- `expert_id == -1` / non-local: no contribution.
- The deployed reducer overwrites `out`; `intermediate_cache3` is
  `torch.empty` (`DEPLOY: .../fused_moe.py:1097`), so filtered `-1` `C` slots
  must be zeroed by the GEMM/caller. The `out_slice.zero_()` at `:1112-1113`
  is inside the disabled `use_fused_moe_sum_all_reduce` arm; a candidate that
  accumulates must zero its output explicitly.
- The reducer host requires contiguous `(M, topk, N)` input and output; padded
  or topk-major strides are a candidate-API model, not deployed reducer
  behavior. The 16-byte vector loads assume an aligned base.
- `inplace=True` may alias `out` with `hidden_states`; the down GEMM reads
  `intermediate_cache2`, so zero/accumulate after the up GEMM is safe.
- `no_combine`, LoRA `hooks.after_down`, `fuse_add_to_output`, `mask_output`,
  `c_sorted` paths must not select the new mode.
- Shared-expert add and TP all-reduce stay outside; the AR part is comm C7.

---

## 5. Workload and M grid (deployment)

Fixed shape from the deployment model config: `hidden=5120`,
`moe_intermediate_size=2304`, `E=384` local experts (EP1), `topk=6`,
down `N=5120`, `K=2304/8=288` at TP8, bf16 C, int8 A per-token, int4 B
per-channel, `routed_scaling_factor=1.5`, no fused-sum flag on the launch
command.

Down-GEMM C rows = `M*6`; reducer traffic = `M*7*hidden*2` (read topk + write
one). Times at 1,372 GB/s are roofline extrapolations; only M=2,539 is a
measured production share.

| M | C rows (`M*6`) | reduce traffic | reduce time @1,372 GB/s | C write | bf16 out | fp32 top-k staging (`M*topk*N*4`) |
|---:|---:|---:|---:|---:|---:|---:|
| 176 | 1,056 | 12.6 MB | 9.2 µs | 10.8 MB | 1.8 MB | 21.6 MB |
| 2,539 | 15,234 | 182.0 MB | 132.6 µs (measured 132.7) | 156.0 MB | 26.0 MB | 312.0 MB |
| 8,368 | 50,208 | 599.8 MB | 437.2 µs | 514.1 MB | 85.7 MB | 1,028.3 MB |
| 16,384 | 98,304 | 1,174.4 MB | 856.0 µs | 1,006.6 MB | 167.8 MB | 2,013.3 MB |

The top-k staging column is the full fp32 cost if a design stages every route
(`M*topk*N*4`). An earlier version of this table used `M*N*4` and understated
it by a factor of six; do not quote that as the full fusion cost. A design
that writes the full top-k fp32 buffer is unlikely to win; a per-token
serialized accumulator or a deterministic finalize that avoids this buffer is
preferred (`docs/gate2_harness_spec.md` §5).

Reported external production evidence (kda-router2 audit T4, `bs=14
toks=2539`, 432.1 ms GPU-busy/step; **not re-measured in Gate 1A, no raw
trace packaged here**): `moe_sum_reduce_kernel<1,6>` 5,042.9 µs/step,
**1.17 %**, 38 calls/step, 132.7 µs/call, 1,372 GB/s
(`kda-router2/docs/gate0.md:42`). Decode control: 0.84 % of overlapped VERIFY
busy at bs=15; not claimable without a step-segmented trace.

Acceptance grid: the four M values above plus the 35-shape mHC/MoE grid. The
35 values are enumerated in the mHC/MoE source
`dsv41_flash__mhc_pre_metax/scripts/official_api_compare.py` (default
`--shapes`, lines 72-75; sha256
`0f97225b847ea00cbecd83eb748e1523cf9942d50ee9b64378c5c2f59bd76ac8`) and are
frozen in `bench/workloads.json`. The audit dossier mentions the grid only in
prose and does not enumerate it; the report §11.4 policy is not a serving-shape
list. **Correction (2026-12-14):** an earlier version of this document cited
the dossier line range as the grid source; that citation was wrong and is
replaced by the mhc_pre source above.

---

## 6. Go / no-go

**In-tree route: RE-OPENED.** The deployment's MACA 3.10.0.10 adds the
`MaskedGroupedGEMMCombine` / `mctlassExMaskedGroupGemmCombine` surface that
the non-deployment 3.10.1.11 lacked. This is a real combine hook, and it
changes the vendor ask from "invent an epilogue" to "extend an existing
combine kernel family."

**Immediate deployment: NO-GO.** The new surface does not match the deployed
target:

1. **Arch:** only `GemmMaskedGroupedCombine<mctlassExArch3>` is instantiated;
   the kernel names are `c600u_...` FP4/FP8-blockwise; the C500/C550
   `mctlassEx_xcore1000.mcfb` has no `*_combine_*` kernel.
2. **Scale layout:** the Python wrapper is gated on `is_blockwise=True`; the
   deployed model is per-channel int4/int8 (`group_size=null`).
3. **Routing/layout:** it needs EP-style `packed_recv_src_info`/
   `packed_recv_layout_range` + symmetric signals; the deployment uses the
   standard `moe_align_block_size`/`sorted_token_ids` path.
4. **Reachability:** the deployed SGLang 0.5.22 has zero references to the
   module; it is not wired.

All of the above is against the deployment artifacts:
`/opt/maca-3.10.0/lib/libmctlassEx.so` sha256 `35bb2c9725...`
(554,477,760 B), `/opt/maca-3.10.0/include/mctlassEx/mctlassEx.h`
`6809b894...` (473 lines), `.../mctlassEx/FusedMoeGEMM.py` `55043afb...`
(175 lines), `.../mctlassEx/MaskedGroupedGEMMCombine.py` `772bb7e5...`
(199 lines). The deployed SGLang source hashes are in §1.3. The 10.201.6.8
evidence is **not** used for this verdict.

**Narrowed vendor ask (Gate 1A).** Ask the mctlassEx owner which of these is
available or buildable:

- **Option 1 (preferred):** instantiate `mctlassExMaskedGroupGemmCombine`
  for C500/C550 (`xcore1000`) with **per-channel int8×int4** and a routing
  contract that accepts the deployed `token_ids`/`expert_ids` (or a
  `FusedMoeGEMM`-compatible token-major combine), *or*
- **Option 2:** add a per-channel combine output mode to `FusedMoeGEMM`
  (the original ask), reusing the same combine concept.

The full API/numerics/acceptance request is in
`docs/vendor_request_moe_down_gemm_epilogue.md`.

**Do not** enable `--enable-fused-moe-sum-all-reduce` on C550 as a
workaround. The flag does not exclude `use_int4_w4a8`; when enabled, the W4A8
branch passes a 3-D `C` (`out_slice`, `(M, N)`) to `FusedMoeGEMM` instead of
the per-expert `intermediate_cache3` `(M, topk, N)`, does not consult the
unconsumed `mctlass_output_supported` guard, and does not flatten `C` the way
the FP8 branch does. That is a correctness hazard, not a missing optimization.
The FusedMoeGEMM wrapper's accepted `C` rank/shape is unverified; Gate 2 must
assert it.

**Re-open-to-Gate-2 condition:** the vendor confirms an xcore1000/C550
per-channel combine instantiation and supplies a standalone repro at the four
M values. Then Gate 2 runs the A/B against the deployed
`FusedMoeGEMM + moe_sum_reduce`.

---

## 7. Risks and open questions

1. **Arch gap.** The combine kernels are C600U-only in this wheel; a C550
   instantiation is the central unknown. Do not assume the C600U kernel can
   be recompiled for C550 without vendor support.
2. **Per-channel vs blockwise.** The wrapper's `is_blockwise` gate and the
   FP4/FP8 kernel names are blockwise; the deployed model is per-channel
   int4. The vendor must confirm the per-channel int8×int4 combine path
   exists or is planned.
3. **Routing contract.** The combine API consumes EP-style `packed_recv_*` and
   symmetric signals; the deployed EP1/TP8 standard dispatcher does not
   produce them. A `FusedMoeGEMM`-style `token_ids`/`expert_ids` variant
   avoids a dispatcher rewrite and is preferred.
4. **Numerics/determinism.** Atomic order is not guaranteed; the EXACT mode
   must preserve k order; a deterministic fast-staged mode must pass graph
   replay bitwise, while a fast-atomic mode can only be accepted under a
   measured replay ULP distribution (never a bitwise claim) plus model QA.
5. **Contention.** topk=6 into a 5,120-wide output; benchmark, do not assume.
6. **Output aliasing / inplace.** `out` may alias `hidden_states`; state the
   zero-init contract.
7. **Closed-wheel drift.** Pin the deployment `libmctlassEx.so` sha256
   `35bb2c97...`; a new wheel invalidates this surface.
8. **Vendor timeline.** Keep the deployed path and the flag OFF meanwhile.
9. **All-reduce.** Comm C7, separate; do not bundle.

---

## 8. Evidence appendix

### 8.1 Deployment probe commands (read-only, 49477)

```bash
ssh -p 49477 -i ~/.ssh/id_rsa_metax root@10.140.158.130
cat /opt/maca/Version.txt
sha256sum /opt/maca-3.10.0/lib/libmctlassEx.so \
  /opt/maca-3.10.0/include/mctlassEx/mctlassEx.h \
  /opt/maca-3.10.0/include/mctlass/frontend_op/mctlass_moe_gemm.h \
  /opt/maca-3.10.0/include/mctlass/epilogue/thread/maca_linear_combination_moe.h \
  /opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py \
  /opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py
cat /opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py
cat /opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py
grep -n "MaskedGroupGemmCombine\|combine\|OUTPUT\|SUM" /opt/maca-3.10.0/include/mctlassEx/mctlassEx.h
nm -D --defined-only /opt/maca-3.10.0/lib/libmctlassEx.so | grep -i Combine
strings -a /opt/maca-3.10.0/lib/libmctlassEx.so | grep -iE "masked_group_gemm_combine|GemmMaskedGroupedCombine"
strings -a /opt/maca-3.10.0/lib/mctlassEx_xcore1000.mcfb | grep -i combine
sha256sum /root/metax_sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py \
  /root/metax_sglang/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py \
  /root/metax_sglang/python/sglang/srt/models/deepseek_v2.py ...
grep -rn "MaskedGroupedGEMMCombine\|masked_group_combine" /root/metax_sglang/python/sglang
ps -ef | grep sglang   # read-only flag check; no signal sent
```

Raw trimmed outputs are in `docs/evidence/probe_summary_49477_20261214.md`.

### 8.2 Key citations

- Deployment source: `DEPLOY: srt/models/deepseek_v2.py:1064,1263,1386-1394,1417-1422`;
  `.../triton.py:170`; `.../fused_moe.py:697-706,1097,1112-1113,1154,1217`;
  `.../fused_moe_triton_kernels.py:857-866,1022-1044,1279`;
  `.../exec_.py:774-777`.
- Deployment mctlassEx: `WHEEL: FusedMoeGEMM.py:93-98,135-143`;
  `WHEEL: MaskedGroupedGEMMCombine.py:114-153`;
  `SDK: include/mctlassEx/mctlassEx.h:106-129,175-184,444-469`;
  `SDK: lib/libmctlassEx.so` combine symbols/kernels.
- Reducer: `MCOPLIB: op/sglang/csrc/moe/moe_sum_reduce.cu:72-129,644`.
- Audit / router2 / escalation:
  `AUDIT: docs/dossier_moe_down_gemm_sum_epilogue.md:14-29,111-126,165-176`;
  `kda-router2/docs/gate0.md:42,67-93`;
  `kda-tasks/moe-gemm-c550/docs/escalation_proposal.md:60-63,84-101`.
- Rules: `RULES: llm/docs/metax_kernel_optimization_rules.md` §2-§8.
- Wiki: `WIKI: wiki/api/mctlass-ex-fused-moe.md`, `wiki/api/mctlass-epilogue.md`,
  `wiki/kernels/moe.md`, `wiki/patterns/atomic-contention.md`.

### 8.3 What was deliberately not done

- No GPU command (`mx-smi`, torch/CUDA, profiling) during the Gate 3 window.
- No service start/stop/signal, no docker exec into other containers.
- No code changes, no mcoplib rebuild, no vendor-binary modification, no
  hand-written CUDA.
- No use of the 10.201.6.8 evidence for the go/no-go; it is contrast only.
