# Non-deployment probe summary — mctlassEx surface on 10.201.6.8 (read-only)

> **NON-DEPLOYMENT EVIDENCE.** The deployment is `ssh -p 49477 root@10.140.158.130`
> (SGLang 0.5.22, MACA 3.10.0.10.dsv41, mcoplib 0.4.15);
> see `docs/evidence/probe_summary_49477_20261214.md` and `docs/gap0.md`.
> This file is the earlier `10.201.6.8` container (SGLang 0.5.19, MACA
> 3.10.1.11). It is kept **only as a surface contrast** and is **not used for
> the go/no-go**.

Date: 2026-12-13. Host: `10.201.6.8`, container `kezengxiang_sglang`
(existing; no service was running). Every command below is read-only
(`cat`, `grep`, `sed`, `stat`, `sha256sum`, `nm`, `strings`, `ps`). No GPU
workload, no service action, no file changes inside the container.

## 1. Versions and hashes

```text
/opt/maca/Version.txt
Version:3.10.1.11

sha256:
82dbecd1f3de324aa5b877c11bb43061cd1477546a004ea3fe33444d04716ce6  /opt/maca/lib/libmctlassEx.so
ad51cba1c1a48289169635e1eb32f41cc138a0dc1260e24256d9445de1f187ce  /opt/maca/include/mctlassEx/mctlassEx.h
df5bceab274c941ca45b3939ba02dd61e384195ff816452d12212d3f45a2cde1  /opt/maca/include/mctlass/frontend_op/mctlass_moe_gemm.h
101595f63dc084a186a674a11951fdd3d00ae17541b32b08a8d6c91c78a657ab  /opt/maca/include/mctlass/epilogue/thread/maca_linear_combination_moe.h
901ec2d77a0929a41c4c8abc8948b409e3cc2f2f72dc6e349390e45f3b1ae0ba  /opt/conda/lib/python3.12/site-packages/mctlassEx/FusedMoeGEMM.py
```

```text
/opt/maca/lib/libmctlassEx.so            358625080  2026-11-06 12:43:52 +0800
/opt/maca/lib/mctlassEx_xcore1000.mcfb      339980  2026-11-06 16:12:41 +0800
.../site-packages/mctlassEx/FusedMoeGEMM.py    8132  2026-11-17 19:48:41 +0800
```

Active stack (env snapshot §4, re-checked paths): sglang
`0.5.19+512ddff883.maca3.10.1.13`, torch `2.10.0+metax3.10.1.3`, triton
`3.6.0+metax3.10.1.3torch2.10`, mcoplib `0.4.13+g7419a0a...`.

## 2. Python surface — `FusedMoeGEMM.py`

```text
12:    def _update_config(self, **kwargs):
37:    def check_shape(self, A, B, scale_a, scale_b, group_size):
76:    def get_kernel_m(self, A, B, C, num_experts, batch_size, N, K, topk, **kwargs):
89:    def __call__(self, batch_size: int, N: int, K: int, num_experts: int,
...
131:            self._mctlass_op.mctlass_fuse_moe_gemm_basic(A, B, C, scale_a, scale_b, bias,
132:                                                  topk_weights, token_ids, expert_ids, num_tokens_post_padded,
133:                                                  num_experts, batch_size, N, K, num_valid_tokens,
134:                                                  EM, topk, mul_routed_weight, group_size, filter_expert,
135:                                                  self.config["zp_b"], self.config["is_scale_a_1d"],
136:                                                  self.config["is_scale_b_1d"], is_scale_a_k_major,
137:                                                  is_scale_b_k_major, self.config["is_scale_ue8m0"], self.config["is_b_e2m1fp4x2"],self.kernel_key)
```

No `out` / `output_mode` / `combine` / `sum` / `reduce` / `atomic` /
`token_major` argument exists.

Pybind docstring (`mctlassExIn...so`, `strings`):

```text
mctlass_fuse_moe_gemm_basic
    Perform a fuse moe GEMM with int8 input, int8 weight and bf16 output.
    a: 1.tensor((batch_size, K), int8, device)
    b: 1.tensor((num_experts, N, K), int8, device)
       2.tensor((num_experts, N, K), quint4x2, device)
    c: 1.tensor((batch_size*topk, N), bfloat16, device)
    ...
    mul_routed_weight:
        1.If true, the output of GEMM will be scaled by the corresponding routing weight from topk_weights.
        2.If false, no scaling is applied.
```

## 3. C API — `mctlassEx.h`

```text
106:enum mctlassExEpilogueType {
107:    MCTLASS_EX_EPILOGUE_TYPE_DEFAULT                 = 0,
...
125:    MCTLASS_EX_EPILOGUE_TYPE_BIAS_PERGROUP           = 18,
127:    MCTLASS_EX_EPILOGUE_TYPE_BLOCKWISE1D1D = 100,
128:    MCTLASS_EX_EPILOGUE_TYPE_BLOCKWISE1D2D = 101,
129:    MCTLASS_EX_EPILOGUE_TYPE_END
130:};

144:enum mctlassExDescAttributes_t {
145:    MCTLASS_EX_DESC_COMPUTE_TYPE         = 0,
...
153:    MCTLASS_EX_DESC_EPILOGUE_TYPE        = 8,
...
158:    MCTLASS_EX_DESC_MUL_WEIGHT           = 13,
...
169:    MCTLASS_EX_DESC_END
170:};

172:enum mctlassExFuseMoeDescAttributes_t {
173:    MCTLASS_EX_FUSE_MOE_DESC_MOE_WEIGHTS_POINTER            = 0,
174:    MCTLASS_EX_FUSE_MOE_DESC_TOKEN_IDS_POINTER              = 1,
175:    MCTLASS_EX_FUSE_MOE_DESC_EXPERT_IDS_POINTER             = 2,
176:    MCTLASS_EX_FUSE_MOE_DESC_NUM_TOKENS_POST_PADDED_POINTER = 3,
177:    MCTLASS_EX_FUSE_MOE_DESC_EM                             = 4,
178:    MCTLASS_EX_FUSE_MOE_DESC_TOPK                           = 5,
179:    MCTLASS_EX_FUSE_MOE_DESC_MUL_WEIGHT                     = 6,
180:    MCTLASS_EX_FUSE_MOE_DESC_FILTER_EXPERT                  = 7,
181:    MCTLASS_EX_FUSE_MOE_DESC_END
182:};

346:mctlassExStatus mctlassExFuseMoeGemmBasic(mctlassExHandle_t handle,
...        ptr_C, layout_C, fuse_moe_desc, algo, workspace, stream);  // no combine arg
```

No sum/reduce/combine/atomic/token-major epilogue or output attribute.

## 4. Public header — `mctlass_moe_gemm.h`

```text
 98:    struct epilogueParams { scale_a; scale_b; moe_weights; }
114:    struct moeParams { token_ids; expert_ids; num_tokens_post_padded_ptr;
                       EM; topk; mul_weight; pack_factor; group_size;
                       scale_b_quant; zp_b; }
178:    struct Arguments { mode; problem_size; epilogue_params; ptr_A; ptr_B; ptr_C; moe_params; }
349:    gemmKernel gemm_w4a16_tnt_kernel_selector(...)
403:    gemmKernel gemm_kernel_selector(...)          // TNT only for I8/W4A16/BF16
545:    Status gemm_kernel_mnk(...)
2404:    Status run_w4a16(...)  // MacaLinearCombinationMoe<float,2,ElementCompute,ElementOutput[,true]>
2830:    Status operator()(Arguments const &args, void *workspace = nullptr, mcStream_t stream = nullptr)
```

`maca_linear_combination_moe.h:35-120`: class `MacaLinearCombinationMoe`
stores `scale_a_/scale_b_/moe_weights_`; **no `operator()`**, no reduction.
Read-only `grep -r W4A8 /opt/maca/include/mctlass/` → no hits (public headers
are W4A16 only).

## 5. Closed binary — `libmctlassEx.so`

Unique `_ep_*` variant tokens (trimmed to the base list; arch/filter suffixes
removed):

```text
_ep_ScaleAvBv
_ep_ScaleAsBv
_ep_ScaleAsBs
_ep_ScaleAvBs
_ep_ScaleAvBvBias
_ep_ScaleAsBvBias
_ep_ScaleAsBsBias
_ep_ScaleAvBsBias
_ep_ScaleAvBvBiasAzp
_ep_ScaleAvBvBiasAzpPerTorken
_ep_ScaleBlockwise1D1D
_ep_ScaleBlockwise1D2D
_ep_ScaleOnlyBias
_ep_NoScaleAsBs
```

No `Sum` / `Reduce` / `Combine` / `Atomic` / `TokenMajor` / `OutMode` token.
Deployed W4A8 per-channel family example:

```text
enum_GEMM_W4A8_TN_128x128x128_PER_CHANNEL_ep_ScaleAvBvBias_arch_c500_int8xint4xbf16x_tnt_filter_on
```

Pybind exports:

```text
mctlass_fuse_moe_gemm
mctlass_fuse_moe_gemm_basic
mctlass_fuse_moe_get_kernel_m
mctlass_fuse_moe_get_kernel_m_basic
mctlass_mega_masked_group_gemm
mctlass_masked_group_gemm
mctlass_contiguous_group_gemm
mctlass_w4a16_scaled_mm / w8a16 / w8a8_scaled_mm_azp
mctlass_hc_prenorm_gemm
```

Mega docstring (`strings`):

```text
mctlass_mega_masked_group_gemm
    Fuse dispatch, gemm1, swiglu, gemm2, combine with int8 input, int8 weight and bf16 output.
    c: size=n_group*m*hidden, n-major
    b1: size=n_group*intermediate_hidden*2*hidden, k-major
    b2: size=n_group*hidden*intermediate_hidden, k-major
    scale_b1: 1D--shape(n_group, intermediate_hidden*2, 1)
    scale_b2: 1D--shape(n_group, hidden, 1)
```

Per-topk `c`, int8×int8, symmetric-buffer EP topology; not a W4A8 summed
output.

## 6. Non-deployment call chain greps (container 0.5.19)

```text
srt/layers/moe/moe_runner/triton_utils/fused_moe.py
  869:    use_fused_moe_sum_all_reduce = (
  870:        get_exec().moe.enable_fused_moe_sum_all_reduce
  ...
 1339:    intermediate_cache3 = torch.empty(
 1350:    if use_fused_moe_sum_all_reduce:
 1352:        out_slice.zero_()
 1375:        not apply_router_weight_on_input and not no_combine,
 1389:        fuse_sum_all_reduce=use_fused_moe_sum_all_reduce,
 1405:        routed_scaling_factor = 1.0
 1409:    elif use_shared_add_reduce:
 1445:                moe_sum_reduce(

kernels/ops/moe/fused_moe_triton_kernels.py
 1066:    elif use_int4_w4a8:
 1067:        assert enable_mctlass_fused_moe_python_api, (
 1068:            "int4_w4a8 only support enable_mctlass_fused_moe_python_api now"
 1069:        )
 1070:        EM = sorted_token_ids.shape[0]
 1071:        B = B.view(dtype=torch.quint4x2)
 1072:        gemm( ... C ... )   # C = intermediate_cache3, no epilogue flag
```

`grep -n mctlass_output_supported` in the container file → **absent**. In the
local 0.5.22 tree it exists at `:857-866` but is never consumed.

`srt/models/deepseek_v2.py:1308-1331` (EP1 `forward_normal` finalize:
`maybe_fuse_routed_scale_and_shared_add`) and
`srt/layers/moe/moe_runner/triton.py:172` (passes
`self.config.routed_scaling_factor`) were read for the scale placement. The
non-fused W4A8 branch of the helper only does `routed += shared`
(`srt/layers/quantization/mxfp4_flashinfer_trtllm_moe.py:418-420`), so the
reducer's `scale` is the only scale point in the deployed path.

## 7. mcoplib reduce excerpt

`mcoplib op/sglang/csrc/moe/moe_sum_reduce.cu` (0.4.15 source; deployed
0.4.13 trace identity verified in router2 gate0):

```text
 72: __global__ void moe_sum_reduce_kernel(... const float scale)
 97:     float a0 = 0.0f, ... a7 = 0.0f;
 99:     #pragma unroll 8
100:     for (int k = 0; k < TOPK; ++k) {
...
117:     a0 *= scale; ... a7 *= scale;
123:     out0.nv_bf16[0] = __float2bfloat16_rn(a0);
...
644:         case 6:  LAUNCH_KERNEL(6);  break;
```

Order: fp32 accumulators, k ascending, scale after sum, one RNE cast.

## 8. Model shape probe

```text
/mnt2/models/tuner-dsv41/dsv41-w4a8-l20/config.json (text_config):
  hidden_size=5120, moe_intermediate_size=2304, n_routed_experts=384,
  n_shared_experts=1, num_experts_per_tok=6, routed_scaling_factor=1.5,
  scoring_func=sqrtsoftplus, norm_topk_prob=true, model_type=deepseek_v41
```

The deployed model path in `task.yaml` was not present at probe time; the
service was not running. Shape provenance is cross-checked against this W4A8
checkpoint, the audit dossier, and the `moe-gemm-c550` escalation
(`K=288` at TP8).

## 9. Process probe

```text
ps -ef | grep -i "sglang\|launch_server" | grep -v grep
(no output — no serving process was running during Gate 0)
```

Consequence: the runtime value of `enable_fused_moe_sum_all_reduce` and the
actual `moe_sum_reduce` `scale` argument could not be read from `/proc` or a
live trace in this session; the defaults and code path are cited in
`docs/gap0.md` §4. Gate 2/3 must capture the live values.
