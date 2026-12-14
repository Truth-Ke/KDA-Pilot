# Gate 0 local evidence verification

- Generated: 2026-12-14T10:36:39.526171+00:00
- Run command: `tools/verify_gate0_evidence.py --task-root . --spec tools/gate0_citations.json --json-out docs/evidence/verify_gate0_local_20261214.json --md-out docs/evidence/verify_gate0_local_20261214.md`
- Spec: `tools/gate0_citations.json`
- Overall: **PASS** (exit 0)
- Content SHA-256 (excluding `generated_at`): `1877907cb59965c2137064ab2fbf07c082c1a4814a898c8f63d1c6525adc055c`

This check is CPU-only. It reproduces the Gate 0 hashes and citations from
the local source trees and the recorded deployment evidence. It does not
prove that the deployment binary contains a callable kernel, and it does
not use a GPU or a service.

## Source entries

The deployment source is reproduced from the pinned commit plus the recorded staged diff. The shared metax_sglang checkout is not task-owned and may drift; the current-worktree column records that drift separately from the deployment reproduction.

| id | status | expected worktree | expected pinned | actual pinned | reconstructed | actual worktree | reproduced | drift |
|---|---|---|---|---|---|---|---|---|
| mx_fused_moe_py | match | `09cbd6660a68472cdcd084a0c976f8bb6d4a91a5f21819139fdaa9a7e1d68375` | `09cbd6660a68472cdcd084a0c976f8bb6d4a91a5f21819139fdaa9a7e1d68375` | `09cbd6660a68472cdcd084a0c976f8bb6d4a91a5f21819139fdaa9a7e1d68375` | `09cbd6660a68472cdcd084a0c976f8bb6d4a91a5f21819139fdaa9a7e1d68375` | `c4e35b54645c6a2b2c5fb00810a05243108267eb9c5d7136cd1737371eb674d7` | True | True |
| mx_fused_moe_triton_kernels_py | match | `528dd238763a71d2205792f18a63ceb671c5e3e167b64d30796d15cd90c944cf` | `e10aa7a44b6e9e561dfd8d023826e2d901cb98dbc47c0ca7cb0e103b6b0c5e65` | `e10aa7a44b6e9e561dfd8d023826e2d901cb98dbc47c0ca7cb0e103b6b0c5e65` | `528dd238763a71d2205792f18a63ceb671c5e3e167b64d30796d15cd90c944cf` | `238590aed604487380e795231a564424142637f012019afd427f75e8f7ac5b56` | True | True |
| mx_exec_fields_py | match | `85bb41566ee52e6432aa43c8a9c14dd1c1c541de6da3f496eb68db1dbe02f9fa` | `85bb41566ee52e6432aa43c8a9c14dd1c1c541de6da3f496eb68db1dbe02f9fa` | `85bb41566ee52e6432aa43c8a9c14dd1c1c541de6da3f496eb68db1dbe02f9fa` | `85bb41566ee52e6432aa43c8a9c14dd1c1c541de6da3f496eb68db1dbe02f9fa` | `b930e6c69ab2554aadf65c56ace2ae547ed6c1ecf19697f222f3bb1ef35bfad4` | True | True |
| mx_deepseek_v2_py | match | `8d8cac255d8fbf9433a4f5d276c81f11f561dfe85c8b7bc7630d20e97fc0aaee` | `8d8cac255d8fbf9433a4f5d276c81f11f561dfe85c8b7bc7630d20e97fc0aaee` | `8d8cac255d8fbf9433a4f5d276c81f11f561dfe85c8b7bc7630d20e97fc0aaee` | `8d8cac255d8fbf9433a4f5d276c81f11f561dfe85c8b7bc7630d20e97fc0aaee` | `4f54e61b91b8d40b4198919344bbb63da442b49b4fd6004acf58062ea9633b97` | True | True |
| mx_moe_runner_base_py | match | `200a97cb92dff7853dd4befb954e57fdde0c78313892a6473cccb420b366d3b7` | `200a97cb92dff7853dd4befb954e57fdde0c78313892a6473cccb420b366d3b7` | `200a97cb92dff7853dd4befb954e57fdde0c78313892a6473cccb420b366d3b7` | `200a97cb92dff7853dd4befb954e57fdde0c78313892a6473cccb420b366d3b7` | `8a187df3cc2d27e9e87852c5b1ba1c13e72e78127c29692dc80d05e248fd3011` | True | True |
| mx_fused_moe_layer_py | match | `bd993c4f9c6c808cbfaa4f49aac8c5c6e82bae441d09ffa58f9347f287d2e54b` | `bd993c4f9c6c808cbfaa4f49aac8c5c6e82bae441d09ffa58f9347f287d2e54b` | `bd993c4f9c6c808cbfaa4f49aac8c5c6e82bae441d09ffa58f9347f287d2e54b` | `bd993c4f9c6c808cbfaa4f49aac8c5c6e82bae441d09ffa58f9347f287d2e54b` | `2c7b3933cf1387c9309e50fd12f4d0ed4525b1fbe36e72a684f6c507e7f38cf7` | True | True |
| mx_server_args_py | match | `96a1a494f05da505cf0109c32c0f03dddd43f350e1e034e6741751d3a5a97ce8` | `96a1a494f05da505cf0109c32c0f03dddd43f350e1e034e6741751d3a5a97ce8` | `96a1a494f05da505cf0109c32c0f03dddd43f350e1e034e6741751d3a5a97ce8` | `96a1a494f05da505cf0109c32c0f03dddd43f350e1e034e6741751d3a5a97ce8` | `c5203f2918ffc07554bf8f22f483e23f8bc788458fe2498f1d9d89738cca7619` | True | True |
| mx_deepseek_v4_config_py | match | `d512c0f2499c082db5466b7ac47786d74213303871824b32e06e52599a0859d1` | `d512c0f2499c082db5466b7ac47786d74213303871824b32e06e52599a0859d1` | `d512c0f2499c082db5466b7ac47786d74213303871824b32e06e52599a0859d1` | `d512c0f2499c082db5466b7ac47786d74213303871824b32e06e52599a0859d1` | `e8b312da743f2ab0d81ce9f02a2e2c609d32bcfd98d67ef6b995116f4cfb37ab` | True | True |
| mcoplib_moe_sum_reduce_cu | match | `7abcb8092924e90735dd9743ca279f95baa26506cc72baedd402c93b3b58ce8f` | `7abcb8092924e90735dd9743ca279f95baa26506cc72baedd402c93b3b58ce8f` | `7abcb8092924e90735dd9743ca279f95baa26506cc72baedd402c93b3b58ce8f` | `7abcb8092924e90735dd9743ca279f95baa26506cc72baedd402c93b3b58ce8f` | `7abcb8092924e90735dd9743ca279f95baa26506cc72baedd402c93b3b58ce8f` | True | False |

## Anchors

| entry | anchor | status | expected line | found line | snippet sha256 |
|---|---|---|---|---|---|
| mx_fused_moe_py | fusion_flag | match | 697 | 697 | `c9b63863012cebadfaadaf11baff0250a077b67a46d5e7910142640db9fcab80` |
| mx_fused_moe_py | flag_gate | match | 698 | 698 | `453d9fe7f8c14f0c08bb784f9f39320d015d58f9cdbdb0f3b5045e8ec2dd1baa` |
| mx_fused_moe_py | mul_routed_weight | match | 1154 | 1154 | `3bdddcee686240a674e4933b8e3073b1536e8d01bec9e1a3da27ae1a3e02416c` |
| mx_fused_moe_py | reduce_call | match | 1217 | 1217 | `a24d34adcbfb8e18ca4a1b9b01ae160518546b8d8b08f20ea000ec75cb52b2da` |
| mx_fused_moe_triton_kernels_py | kernel_key_param | match | 853 | 853 | `f8fb3b674ddde08a4a9c08fe480b2850cbbaa19fb3b9372c36d8f027f2fbe21b` |
| mx_fused_moe_triton_kernels_py | dead_guard | match | 857 | 857 | `4d22c5032178c9440fd32b35278aa7dd9e39ea53d0a177c0f70f981a17379f53` |
| mx_fused_moe_triton_kernels_py | w4a8_branch | match | 1022 | 1022 | `d8ea726fe0d2e4305859f228eeae7468c582c57fdfe14e240c15da1ea24d8a83` |
| mx_fused_moe_triton_kernels_py | kernel_key_pass | match | 1044 | 1044 | `1268af53160e14a499c9d7c7091f4edbde9c35062520b09c11ee8306735adc68` |
| mx_exec_fields_py | flag_field | match | 774 | 774 | `dcc23810cff68804dd4f429cc3fb78d204ab26719e173bd0648d45019e660833` |
| mx_exec_fields_py | flag_default | match | 777 | 777 | `b9a51a4d2dcacb35ed6237e284edfb74bcb6fadda429b82570e908bdefb8e4f7` |
| mx_deepseek_v2_py | finalize_helper | match | 637 | 637 | `fb2ef99a3ed013294edd76f137c44d7a2df5b83544e4076e6910f67eabcfe6fa` |
| mx_deepseek_v2_py | scaling_factor | match | 756 | 756 | `7f9e35f8c20175a3b82b396f69ff30eba512357e9899303419ebb7f1679988ab` |
| mx_moe_runner_base_py | runner_config | match | 38 | 38 | `1638d8204fbbe9de06fc0f153723e9a07df95ee32817e527542b9b9828cfc214` |
| mx_fused_moe_layer_py | runner_config | match | 164 | 164 | `2c41befbaad4349f3e9f60fe9f077e97d7a1f9dbf3d873da0e368958734f8bd2` |
| mx_fused_moe_layer_py | fused_moe_class | match | 294 | 294 | `fa1500b0ae4c872b1a2c5a10fd0763c916f2d2cf7ff019e1f95b704974709f46` |
| mx_server_args_py | moe_backend_choices | match | 131 | 131 | `6cd9fd406bddbbd822c9340f5252ac65b62ef80c8a3785b478595ecf3431fb84` |
| mx_deepseek_v4_config_py | scaling_factor_default | match | 89 | 89 | `d70bb50b2eb65dd10ebc5b0b04a02e9b62d1756ecb61e3cc26e0c85cb5ac29c5` |
| mcoplib_moe_sum_reduce_cu | kernel_symbol | match | 72 | 72 | `61e5a5fc99df26ce77e4081fa8c88ea4540c41de54d292e3288484d0b5fd415b` |
| mcoplib_moe_sum_reduce_cu | scale_after_sum | match | 117 | 117 | `b992f43f482c833a895df873bd16699bb5add834094b37a04a756a22c2512a44` |
| mcoplib_moe_sum_reduce_cu | single_cast | match | 123 | 123 | `e571e12d78a214ec029b4ac754cd5022dc8c5d41ea46c33b75f2805a2590310a` |

## Commands

- `mx_fused_moe_py`: `sha256sum /home/tk/work_new/metax_sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py; git -C /home/tk/work_new/metax_sglang show HEAD:python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py | sha256sum; git -C /home/tk/work_new/metax_sglang status --short -- python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py; git -C /home/tk/work_new/metax_sglang rev-parse HEAD`
- `mx_fused_moe_triton_kernels_py`: `sha256sum /home/tk/work_new/metax_sglang/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py; git -C /home/tk/work_new/metax_sglang show HEAD:python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py | sha256sum; git -C /home/tk/work_new/metax_sglang status --short -- python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py; git -C /home/tk/work_new/metax_sglang rev-parse HEAD`
- `mx_exec_fields_py`: `sha256sum /home/tk/work_new/metax_sglang/python/sglang/srt/arg_groups/fields/exec_.py; git -C /home/tk/work_new/metax_sglang show HEAD:python/sglang/srt/arg_groups/fields/exec_.py | sha256sum; git -C /home/tk/work_new/metax_sglang status --short -- python/sglang/srt/arg_groups/fields/exec_.py; git -C /home/tk/work_new/metax_sglang rev-parse HEAD`
- `mx_deepseek_v2_py`: `sha256sum /home/tk/work_new/metax_sglang/python/sglang/srt/models/deepseek_v2.py; git -C /home/tk/work_new/metax_sglang show HEAD:python/sglang/srt/models/deepseek_v2.py | sha256sum; git -C /home/tk/work_new/metax_sglang status --short -- python/sglang/srt/models/deepseek_v2.py; git -C /home/tk/work_new/metax_sglang rev-parse HEAD`
- `mx_moe_runner_base_py`: `sha256sum /home/tk/work_new/metax_sglang/python/sglang/srt/layers/moe/moe_runner/base.py; git -C /home/tk/work_new/metax_sglang show HEAD:python/sglang/srt/layers/moe/moe_runner/base.py | sha256sum; git -C /home/tk/work_new/metax_sglang status --short -- python/sglang/srt/layers/moe/moe_runner/base.py; git -C /home/tk/work_new/metax_sglang rev-parse HEAD`
- `mx_fused_moe_layer_py`: `sha256sum /home/tk/work_new/metax_sglang/python/sglang/srt/layers/moe/fused_moe_triton/layer.py; git -C /home/tk/work_new/metax_sglang show HEAD:python/sglang/srt/layers/moe/fused_moe_triton/layer.py | sha256sum; git -C /home/tk/work_new/metax_sglang status --short -- python/sglang/srt/layers/moe/fused_moe_triton/layer.py; git -C /home/tk/work_new/metax_sglang rev-parse HEAD`
- `mx_server_args_py`: `sha256sum /home/tk/work_new/metax_sglang/python/sglang/srt/server_args.py; git -C /home/tk/work_new/metax_sglang show HEAD:python/sglang/srt/server_args.py | sha256sum; git -C /home/tk/work_new/metax_sglang status --short -- python/sglang/srt/server_args.py; git -C /home/tk/work_new/metax_sglang rev-parse HEAD`
- `mx_deepseek_v4_config_py`: `sha256sum /home/tk/work_new/metax_sglang/python/sglang/srt/configs/deepseek_v4.py; git -C /home/tk/work_new/metax_sglang show HEAD:python/sglang/srt/configs/deepseek_v4.py | sha256sum; git -C /home/tk/work_new/metax_sglang status --short -- python/sglang/srt/configs/deepseek_v4.py; git -C /home/tk/work_new/metax_sglang rev-parse HEAD`
- `mcoplib_moe_sum_reduce_cu`: `sha256sum /home/tk/work_new/mcoplib-0.4.15/op/sglang/csrc/moe/moe_sum_reduce.cu; git -C /home/tk/work_new/mcoplib-0.4.15 show HEAD:op/sglang/csrc/moe/moe_sum_reduce.cu | sha256sum; git -C /home/tk/work_new/mcoplib-0.4.15 status --short -- op/sglang/csrc/moe/moe_sum_reduce.cu; git -C /home/tk/work_new/mcoplib-0.4.15 rev-parse HEAD`

## Recorded deployment artifacts

| id | status | recorded match | path | recorded in | line/span | expected sha256 | snippet sha256 |
|---|---|---|---|---|---|---|---|
| deploy_libmctlassex | unverifiable | True | `/opt/maca-3.10.0/lib/libmctlassEx.so` | `docs/evidence/probe_summary_49477_20261214.md` | [39, 40] | `35bb2c972540e33bdd60afdee9715ca78c0b2442b70a9411333f0052e2985aaf` | `d598ea845021c53c9363f03cc20e050c30a5ffa3d93030d57940cca82ee0eb43` |
| deploy_mctlassex_h | unverifiable | True | `/opt/maca-3.10.0/include/mctlassEx/mctlassEx.h` | `docs/evidence/probe_summary_49477_20261214.md` | 41 | `6809b894129aab2d423a81134c419bb60078a329edcd43e2b2e4b3f6f6af17ce` | `15c58f2cea7aafa57f79b3b029e36ce6aac9aa00e13f564fee96c42bbd69d2e8` |
| deploy_fused_moe_gemm_py | unverifiable | True | `/opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py` | `docs/evidence/probe_summary_49477_20261214.md` | 44 | `55043afba3265bfffd5306477a7d99bb981fc5f37e196735ecc98304f2d93fb4` | `ed55535505d1cd0287b98f9e78f1e95beeaf2ce076f9261f3a2bcdba5f69a260` |
| deploy_masked_grouped_gemm_combine_py | unverifiable | True | `/opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py` | `docs/evidence/probe_summary_49477_20261214.md` | 45 | `772bb7e55f09f345d5615c68c77f7305c676f6c8fe93792efae27921ddda6847` | `423f524fec29d99e19f08ee2cca21578bf933cb0f60510225aecb762c16b2f94` |
| deploy_mctlassex_init_py | unverifiable | True | `/opt/conda/lib/python3.10/site-packages/mctlassEx/__init__.py` | `docs/evidence/probe_summary_49477_20261214.md` | 46 | `2ec08dbc51c725cb2bce6ea7a88e1eccb3a22397fd76226ea01a512452bc32fe` | `0bc23c9ae36a4e692d7afc92718e4b4ee5a3a55e0f52f0be25b01f0f81418069` |
| deploy_mctlassexin_so | unverifiable | True | `/opt/conda/lib/python3.10/site-packages/mctlassEx/mctlassExIn.cpython-310-x86_64-linux-gnu.so` | `docs/evidence/probe_summary_49477_20261214.md` | 47 | `4bf1f302a38ed12d29fa303951362595a704015723100840153bbc6b6186cdc8` | `6a95001bbf7401859320ada70c37fc787de9a255679eb85fb6dfa3c2fd56ec93` |
| deploy_dunder_mctlassexin_so | unverifiable | True | `/opt/conda/lib/python3.10/site-packages/mctlassEx/__mctlassExIn__.cpython-310-x86_64-linux-gnu.so` | `docs/evidence/probe_summary_49477_20261214.md` | 48 | `1f9457559b99701f610599fe9ee7e94d2e437969ef87dee960771e309ba6f77d` | `f70e29c0537baff25425f4f3775a982e74c9a1a69eb49c91a4ff0a9a89e1235f` |
| deploy_mctlass_moe_gemm_h | unverifiable | True | `/opt/maca-3.10.0/include/mctlass/frontend_op/mctlass_moe_gemm.h` | `docs/evidence/probe_summary_49477_20261214.md` | 42 | `df5bceab274c941ca45b3939ba02dd61e384195ff816452d12212d3f45a2cde1` | `949d83423ed6d52cddf64ea26495afc5b5e5f1b5d5ba57ba7d32213c1b5b7289` |
| deploy_maca_linear_combination_moe_h | unverifiable | True | `/opt/maca-3.10.0/include/mctlass/epilogue/thread/maca_linear_combination_moe.h` | `docs/evidence/probe_summary_49477_20261214.md` | 43 | `101595f63dc084a186a674a11951fdd3d00ae17541b32b08a8d6c91c78a657ab` | `469a8e9cef10ec3950dfc77f41b56cb436ba5e341d931397e6a05595ee9f05f9` |
| deploy_model_config | unverifiable | True | `/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel/config.json` | `docs/evidence/probe_summary_49477_20261214.md` | 49 | `0c8fb6739599b7f6dbb26216502a56e27f0c3fb54a41e20e30cf3d52fc5782d6` | `ee5da89e54101fed3dc24708398a943f5da881b433db64fd7945e74c60f6c70f` |
| deploy_xcore1000_inventory | unverifiable | True | `/opt/maca-3.10.0/lib/mctlassEx_xcore1000.mcfb` | `docs/evidence/probe_summary_49477_20261214.md` | [125, 126] | `None` | `12c604b4f5d4090351a971e7dfeb332508e94bc2a7d78bbe85f0026c51f85754` |
| deploy_arch3_combine_inventory | unverifiable | True | `/opt/maca-3.10.0/lib/libmctlassEx.so` | `docs/evidence/probe_summary_49477_20261214.md` | [119, 122] | `None` | `831345fbd7a87273b576e2df2dd6183b0ff539bd4264406abc26ab2316e0cbd5` |

### Recorded artifact commands

- `deploy_libmctlassex`: path `/opt/maca-3.10.0/lib/libmctlassEx.so`, command `sha256sum /opt/maca-3.10.0/lib/libmctlassEx.so`
- `deploy_mctlassex_h`: path `/opt/maca-3.10.0/include/mctlassEx/mctlassEx.h`, command `sha256sum /opt/maca-3.10.0/include/mctlassEx/mctlassEx.h`
- `deploy_fused_moe_gemm_py`: path `/opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py`, command `sha256sum /opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py`
- `deploy_masked_grouped_gemm_combine_py`: path `/opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py`, command `sha256sum /opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py`
- `deploy_mctlassex_init_py`: path `/opt/conda/lib/python3.10/site-packages/mctlassEx/__init__.py`, command `sha256sum /opt/conda/lib/python3.10/site-packages/mctlassEx/__init__.py`
- `deploy_mctlassexin_so`: path `/opt/conda/lib/python3.10/site-packages/mctlassEx/mctlassExIn.cpython-310-x86_64-linux-gnu.so`, command `sha256sum /opt/conda/lib/python3.10/site-packages/mctlassEx/mctlassExIn.cpython-310-x86_64-linux-gnu.so`
- `deploy_dunder_mctlassexin_so`: path `/opt/conda/lib/python3.10/site-packages/mctlassEx/__mctlassExIn__.cpython-310-x86_64-linux-gnu.so`, command `sha256sum /opt/conda/lib/python3.10/site-packages/mctlassEx/__mctlassExIn__.cpython-310-x86_64-linux-gnu.so`
- `deploy_mctlass_moe_gemm_h`: path `/opt/maca-3.10.0/include/mctlass/frontend_op/mctlass_moe_gemm.h`, command `sha256sum /opt/maca-3.10.0/include/mctlass/frontend_op/mctlass_moe_gemm.h`
- `deploy_maca_linear_combination_moe_h`: path `/opt/maca-3.10.0/include/mctlass/epilogue/thread/maca_linear_combination_moe.h`, command `sha256sum /opt/maca-3.10.0/include/mctlass/epilogue/thread/maca_linear_combination_moe.h`
- `deploy_model_config`: path `/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel/config.json`, command `sha256sum /mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel/config.json`
- `deploy_xcore1000_inventory`: path `/opt/maca-3.10.0/lib/mctlassEx_xcore1000.mcfb`, command `strings -a /opt/maca-3.10.0/lib/mctlassEx_xcore1000.mcfb | grep -i combine`
- `deploy_arch3_combine_inventory`: path `/opt/maca-3.10.0/lib/libmctlassEx.so`, command `nm -D --defined-only /opt/maca-3.10.0/lib/libmctlassEx.so | grep -i Combine; strings -a /opt/maca-3.10.0/lib/libmctlassEx.so | grep -iE 'masked_group_gemm_combine|GemmMaskedGroupedCombine'`

## Recorded evidence

| id | status | sha256 | missing items |
|---|---|---|---|
| deploy_probe_49477 | match | `1ed0b98e007eaf79db6a2ea27d5fe474769126e7615491b36f98abeaf5f3956e` | [] |
| gap0_deployment_claims | match | `18f9e292e73096fb818ec543bd8489d9bb0127deffff2e4478907fbed8365dbe` | [] |
| handoff_status | match | `194c339429ab6dcd9711458725a6246dbcd7db4a67e8d63a293e899012168c56` | [] |

## Provenance facts

| id | status | details |
|---|---|---|
| mx_pinned_commit | match | `{"actual_head": "15ec9fce0b85d212032e3f543e00a51efec835c7", "expected_head": null, "expected_object": "a5817cbea75f11e59446c912f2d70145ad81a9af", "object_present": true}` |
| shared_tree_drift | match | `{"actual_head": "15ec9fce0b85d212032e3f543e00a51efec835c7", "drift_observed": true, "expected_head": null, "note": "The shared metax_sglang checkout is not task-owned and may move; the deployment is reproduced from the pinned commit plus the recorded staged diff.", "pinned_commit": "a5817cbea75f11e59446c912f2d70145ad81a9af"}` |
| mcoplib_head | match | `{"absent_commit": "28d5782", "absent_commit_present": false, "actual_head": "e83f730a158a5432000488d19d77b23d22df6803", "expected_head": "e83f730a158a5432000488d19d77b23d22df6803"}` |
| deployment_dist_info | match | `{"classification": "source-consistent-binary-unverified", "evidence_path": "docs/evidence/probe_summary_49477_20261214.md", "expect_text": "mcoplib: 0.4.15+g28d5782", "found_line": 24, "snippet": "mcoplib: 0.4.15+g28d5782.maca3.9.0.31.torch2.10", "snippet_sha256": "eadbbd22081835f21f6bddf34a0dfc5b04a51b788ef4b51e1465663824834083"}` |
| task_branch | match | `{"actual_base_commit": "57cf4dfd5294401ac8207bf5c86e857f031a24ff", "actual_branch": "kda/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677", "expected_base_commit": "57cf4dfd5294401ac8207bf5c86e857f031a24ff", "expected_branch": "kda/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677"}` |
| staged_diff_kernel_key | match | `{"actual_head": "15ec9fce0b85d212032e3f543e00a51efec835c7", "drift_observed": true, "expected_head": null, "pinned_commit": "a5817cbea75f11e59446c912f2d70145ad81a9af", "reconstructed_ok": true, "reconstructed_sha256": "528dd238763a71d2205792f18a63ceb671c5e3e167b64d30796d15cd90c944cf", "recorded_staged_diff_path": "tools/fixtures/recorded_staged_diff_kernel_key.patch", "staged_diff_added_lines": ["    kernel_key: str = \"\",", "                kernel_key=kernel_key,"], "staged_diff_numstat": [2, 0], "staged_diff_sha256": "83fd710c458ccfc86b25e1cf9b7f2fad636a415562390d1f5c37901208754ab2"}` |
| initial_tree | match | `{"absent_dirs": {"baseline": {"entries": [], "present": false}, "bench": {"entries": [], "present": false}, "solution": {"entries": [], "present": false}, "tools": {"entries": [], "present": false}}, "docs_present_at_base": false, "docs_present_at_docs_commit": true, "repo_root": "/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677", "task_branch": "kda/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677", "task_head_commit": "2d613d78e92eccecbeb579f53317f8f24248e741", "task_prefix": "llm/dsv41_flash__moe_down_gemm_epilogue_metax/", "task_worktree_status": ["M docs/evidence/classifier_dispatch_audit.md", " M docs/evidence/final_blocked_vendor_audit.md", " M docs/gate2_harness_spec.md", " M docs/golden_oracle.md", " M docs/vendor_request_moe_down_gemm_epilogue.md", " M tools/audit_no_gpu.py", " M tools/build_artifact_manifest.py", " M tools/check_consistency.py", " M tools/golden_oracle.py", " M tools/test_audit_no_gpu.py", " M tools/test_check_consistency.py", " M tools/test_golden_oracle.py", " M tools/test_verify_gate0_evidence.py", " M tools/verify_gate0_evidence.py"]}` |

## Staged diff (fused_moe_triton_kernels.py)

```diff
diff --git a/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py b/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py
index 49240380..141105fd 100644
--- a/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py
+++ b/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py
@@ -850,6 +850,7 @@ def invoke_fused_moe_kernel(
     use_fp4_w4a8: bool = False,
     scale_b: Optional[torch.Tensor] = None,
     scale_t: Optional[torch.Tensor] = None,
+    kernel_key: str = "",
 ) -> None:
     assert topk_weights.stride(1) == 1
     assert sorted_token_ids.stride(0) == 1
@@ -1040,6 +1041,7 @@ def invoke_fused_moe_kernel(
                 num_tokens_post_padded,
                 mul_routed_weight,
                 filter_expert=filter_expert,
+                kernel_key=kernel_key,
             )
         elif use_int4_w4a16: 
             assert block_shape is not None, "int4_w4a16 need block_shape is not None"
```

