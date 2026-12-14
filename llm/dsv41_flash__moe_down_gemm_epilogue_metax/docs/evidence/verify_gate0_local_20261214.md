# Gate 0 local evidence verification

- Generated: 2026-12-14T07:58:25.434608+00:00
- Spec: `tools/gate0_citations.json`
- Overall: **PASS** (exit 0)

This check is CPU-only. It reproduces the Gate 0 hashes and citations from
the local source trees and the recorded deployment evidence. It does not
prove that the deployment binary contains a callable kernel, and it does
not use a GPU or a service.

## Source entries

| id | status | worktree sha256 | expected | head skew | anchors |
|---|---|---|---|---|---|
| mx_fused_moe_py | match | `09cbd6660a68472cdcd084a0c976f8bb6d4a91a5f21819139fdaa9a7e1d68375` | `09cbd6660a68472cdcd084a0c976f8bb6d4a91a5f21819139fdaa9a7e1d68375` | False | fusion_flag@697, flag_gate@698, mul_routed_weight@1154, reduce_call@1217 |
| mx_fused_moe_triton_kernels_py | match | `528dd238763a71d2205792f18a63ceb671c5e3e167b64d30796d15cd90c944cf` | `528dd238763a71d2205792f18a63ceb671c5e3e167b64d30796d15cd90c944cf` | True | dead_guard@857, w4a8_branch@1022, kernel_key_param@853, kernel_key_pass@1044 |
| mx_exec_fields_py | match | `85bb41566ee52e6432aa43c8a9c14dd1c1c541de6da3f496eb68db1dbe02f9fa` | `85bb41566ee52e6432aa43c8a9c14dd1c1c541de6da3f496eb68db1dbe02f9fa` | False | flag_field@774, flag_default@777 |
| mx_deepseek_v2_py | match | `8d8cac255d8fbf9433a4f5d276c81f11f561dfe85c8b7bc7630d20e97fc0aaee` | `8d8cac255d8fbf9433a4f5d276c81f11f561dfe85c8b7bc7630d20e97fc0aaee` | False | finalize_helper@146, scaling_factor@756 |
| mx_moe_runner_base_py | match | `200a97cb92dff7853dd4befb954e57fdde0c78313892a6473cccb420b366d3b7` | `200a97cb92dff7853dd4befb954e57fdde0c78313892a6473cccb420b366d3b7` | False | runner_config@38 |
| mx_fused_moe_layer_py | match | `bd993c4f9c6c808cbfaa4f49aac8c5c6e82bae441d09ffa58f9347f287d2e54b` | `bd993c4f9c6c808cbfaa4f49aac8c5c6e82bae441d09ffa58f9347f287d2e54b` | False | fused_moe_class@294, runner_config@164 |
| mx_server_args_py | match | `96a1a494f05da505cf0109c32c0f03dddd43f350e1e034e6741751d3a5a97ce8` | `96a1a494f05da505cf0109c32c0f03dddd43f350e1e034e6741751d3a5a97ce8` | False | moe_backend_choices@131 |
| mx_deepseek_v4_config_py | match | `d512c0f2499c082db5466b7ac47786d74213303871824b32e06e52599a0859d1` | `d512c0f2499c082db5466b7ac47786d74213303871824b32e06e52599a0859d1` | False | scaling_factor_default@89 |
| mcoplib_moe_sum_reduce_cu | match | `7abcb8092924e90735dd9743ca279f95baa26506cc72baedd402c93b3b58ce8f` | `7abcb8092924e90735dd9743ca279f95baa26506cc72baedd402c93b3b58ce8f` | False | kernel_symbol@72, scale_after_sum@117, single_cast@123 |

## Recorded deployment evidence

| id | status | sha256 | missing items |
|---|---|---|---|
| deploy_probe_49477 | recorded_match | `8c4c3e67429912efdc1e4ad3c8da9831163176ad246f1bcc0c1210817ea6945e` | [] |
| gap0_deployment_claims | recorded_match | `37cc21c3df55bf6215071ec7f98e15f509a24952b6489f6804a6335c74bf8ae6` | [] |
| handoff_status | recorded_match | `b2dded5efdd57cdb34cd19b8f992d1f1f4d6a3b4a44684933923dbcb4536accc` | [] |

## Provenance facts

| id | status | details |
|---|---|---|
| mx_head | match | `{"actual_head": "a5817cbea75f11e59446c912f2d70145ad81a9af", "expected_head": "a5817cbea75f11e59446c912f2d70145ad81a9af"}` |
| mcoplib_head | match | `{"absent_commit": "28d5782", "absent_commit_present": false, "actual_head": "e83f730a158a5432000488d19d77b23d22df6803", "expected_head": "e83f730a158a5432000488d19d77b23d22df6803"}` |
| task_branch | match | `{"actual_base_commit": "57cf4dfd5294401ac8207bf5c86e857f031a24ff", "actual_branch": "kda/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677", "expected_base_commit": "57cf4dfd5294401ac8207bf5c86e857f031a24ff", "expected_branch": "kda/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677"}` |
