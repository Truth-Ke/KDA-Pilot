# MetaX-KernelWiki queries — Gate 1A (CPU only)

Date: 2026-12-14. Wiki commit: `738a12684143734c19ebe749b4ee0990f82470ff`.
Tool: `/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/query.py` and `get_page.py`.

The wiki's primary validation target is SDK 3.8.2.6. A wiki page is a lead,
not evidence: it cannot prove that the deployment's MACA 3.10.0.10 wheel
instantiates a C550/xcore1000 per-channel combine. Per RULES §7, a strict
exit code 3 means stop searching that route, not widen the query.

## Q1 — strict int8 MoE query (stop route)

```bash
python3 /home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/query.py --operator moe --chip c550 --dtype int8 --strict 
```

Output:
```text
No contract match.
```
Exit code: 3

## Q2 — strict bf16 MoE query (stop route)

```bash
python3 /home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/query.py --operator moe --chip c550 --dtype bf16 --strict 
```

Output:
```text
No contract match.
```
Exit code: 3

## Q3 — non-strict free-text lead discovery

```bash
python3 /home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/query.py mctlassEx\ FusedMoeGEMM\ epilogue\ combine --chip c550 --limit 8 --compact 
```

Output:
```text
# showing 8 of 80 matches; use --limit 80 to see all
[wiki-api] api-mctlass-epilogue: mcTlass epilogue | chips=c500,c550 conf=verified variants=0 preferred=0 | wiki/api/mctlass-epilogue.md
[wiki-api] api-mctlass-ex-fused-moe: MCTlassEx fused MoE GEMM | chips=c500,c550 conf=verified variants=0 preferred=0 | wiki/api/mctlass-ex-fused-moe.md
[wiki-api] api-mctlass-ex-linear-combination-scale: MacaLinearCombinationScale epilogue | chips=c500,c550 conf=verified variants=0 preferred=0 | wiki/api/mctlass-ex-linear-combination-scale.md
[wiki-api] api-mctlass-ex-scaled-gemm: MCTlassEx ScaledGEMM | chips=c500,c550 conf=verified variants=0 preferred=0 | wiki/api/mctlass-ex-scaled-gemm.md
[wiki-api] api-mctlass-ex-hc-prenorm-gemm: MCTlassEx HC prenorm GEMM | chips=c500,c550 conf=source-reported variants=0 preferred=0 | wiki/api/mctlass-ex-hc-prenorm-gemm.md
[wiki-technique] technique-epilogue-fusion: Epilogue fusion and scaled output | chips=c500,c550,c600u conf=source-reported variants=0 preferred=0 | wiki/techniques/epilogue-fusion.md
[wiki-api] api-mctlass-authoring-guide: mcTlass operator authoring guide | chips=c500,c550 conf=verified variants=0 preferred=0 | wiki/api/mctlass-authoring-guide.md
[wiki-api] api-mctlass-ex-contiguous-grouped-gemm: MCTlassEx contiguous grouped GEMM | chips=c500,c550 conf=verified variants=0 preferred=0 | wiki/api/mctlass-ex-contiguous-grouped-gemm.md
```
Exit code: 0

## Q4 — non-strict MoE kernel-type lead discovery

```bash
python3 /home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/query.py --kernel-type moe --chip c550 --limit 8 --compact 
```

Output:
```text
# showing 8 of 24 matches; use --limit 24 to see all
[wiki-kernel] kernel-moe: MoE gating, routing, activation and expert GEMM on MACA | chips=c500,c550,c600u conf=source-reported variants=8 preferred=0 | wiki/kernels/moe.md
[source-commit] commit-mcoplib-a34a77e1441a: mxbench changes | chips=c500,c550 conf=- variants=0 preferred=0 | sources/commits/mcoplib/a34a77e1441a.md
[source-doc] doc-mcoplib-dsv3-dense-gemms: mcoplib dsv3 dense BF16 GEMMs (fused-A and router) | chips=c500,c550 conf=- variants=0 preferred=0 | sources/docs/mcoplib-dsv3-dense-gemms.md
[source-doc] doc-mcoplib-moe-w4a16: mcoplib W4A16 fused MoE MCTlassEx path | chips=c500,c550 conf=- variants=0 preferred=0 | sources/docs/mcoplib-moe-w4a16.md
[source-doc] doc-mcoplib-operator-manual: mcoplib operator manual (197 pages) | chips=c500,c550 conf=- variants=0 preferred=0 | sources/docs/mcoplib-operator-manual.md
[source-repo] repo-mcoplib-readme: mcoplib README | chips=c500,c550 conf=- variants=0 preferred=0 | sources/repos/mcoplib/README.md
[source-repo] repo-sglang-mctlass: SGLang mcTlassEx consumer surface | chips=c500,c550 conf=- variants=0 preferred=0 | sources/repos/sglang/README.md
[wiki-api] api-mctlass-ex-fused-moe: MCTlassEx fused MoE GEMM | chips=c500,c550 conf=verified variants=0 preferred=0 | wiki/api/mctlass-ex-fused-moe.md
```
Exit code: 0

## Q5 — page summary: api-mctlass-ex-fused-moe

```bash
python3 /home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/get_page.py api-mctlass-ex-fused-moe --summary 
```

Output:
```text
id: api-mctlass-ex-fused-moe
title: MCTlassEx fused MoE GEMM
type: api
chips: ['c500', 'c550']
sdk_versions: ['3.8.2.6']
confidence: verified
sources: ['sdk-maca-3-8-2-6', 'repo-mcoplib-readme', 'doc-mcoplib-moe-w4a16', 'commit-mcoplib-f325795aac1e', 'repo-vllm-metax-python-api-ops', 'repo-vllm-metax-fused-moe-utils', 'repo-vllm-metax-release-notes', 'repo-sglang-mctlass', 'repo-mctlass-readme-mx']

Two API surfaces, one feature family:

Sections: Line-level map | Python dispatch and config | C++ template, Arguments, and device-side parameters | Type and layout gates | Selectors (exact conditions) | INT8 (`gemm_i8_tnt_kernel_selector`, `:273-347`) | W4A16 (`gemm_w4a16_tnt_kernel_selector`, `:349-379`) | BF16 (`gemm_bf16_tnt_kernel_selector`, `:381-401`) | Query and status | Execution branches | `run_w8a8` branch table (`:570-2402`) | `run_w4a16` (`:2404-2730`) | `run_bf16` (`:2732-2828`) | Kernel tile geometry contradicts the header
```
Exit code: 0

## Q6 — page summary: api-mctlass-epilogue

```bash
python3 /home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/get_page.py api-mctlass-epilogue --summary 
```

Output:
```text
id: api-mctlass-epilogue
title: mcTlass epilogue
type: api
chips: ['c500', 'c550']
sdk_versions: ['3.8.2.6']
confidence: verified
sources: ['sdk-maca-3-8-2-6', 'repo-mctlass-readme-mx', 'doc-mcoplib-gemm-tn-configure', 'repo-flashmla-readme', 'repo-flashattn-readme', 'repo-mcflashinfer-readme']

Two epilogue stacks exist in the same tree:

Sections: Scope of the public inherited stack | Coverage matrix | `thread/` (29 SDK files; 22 shared, 7 SDK-only) | `threadblock/` root (42 SDK files; 39 shared, 3 SDK-only) | `threadblock/maca_epilogue_direct_store/` (16 SDK files, all SDK-only) | `threadblock/maca_group_epilogue_direct_store/` (21 SDK files, all SDK-only) | `threadblock/maca_masked_group_epilogue_direct_store/` (3 SDK files, all SDK-only) | `threadblock/maca_contiguous_group_epilogue/` (5 SDK files, all SDK-only) | `threadblock/maca_moe_epilogue_direct_store/` (12 SDK files, all SDK-only) | `warp/` (15 SDK files, all shared) | Public/SDK diff detail (20 files) | Selection chain and no-op paths | Plain GEMM | Grouped / masked / contiguous / MoE
```
Exit code: 0

## Q7 — page summary: technique-epilogue-fusion

```bash
python3 /home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/get_page.py technique-epilogue-fusion --summary 
```

Output:
```text
id: technique-epilogue-fusion
title: Epilogue fusion and scaled output
type: technique
chips: ['c500', 'c550', 'c600u']
confidence: source-reported
sources: ['doc-mcoplib-gemm-tn-configure', 'doc-mcoplib-moe-w4a16', 'repo-mctlass-readme-mx', 'repo-mcflashinfer-readme', 'repo-mcoplib-readme', 'sdk-maca-3-8-2-6']

A GEMM followed by separate bias, activation, scale and quantization kernels
writes the full GEMM output to global memory, reads it back, and launches one
kernel per operation. For a `[tokens, hidden]` output this is an extra
write-plus-read of the largest tensor in the layer, often larger than the GEMM
itself for decode shapes. The epilogue is the natural fusion point: the
accumulator fragment is already in registers, and the output store happens
exactly once. The constraint

Sections: Problem | Mechanism | Linear combination | Scaled epilogue | Quantized output | MACA implementation | Applicable chips and shapes | Code example | Kernels that use it | Success and failure cases | Version dependencies | Evidence
```
Exit code: 0

## Result and limitations

- Q1 and Q2 both exited 3 with `No contract match`. This is recorded as a stop,
  not as a reason to widen the strict query.
- Q3 and Q4 are non-strict lead discovery only. They list pages such as
  `api-mctlass-ex-fused-moe`, `api-mctlass-epilogue`,
  `technique-epilogue-fusion`, and `kernels/moe`.
- No page read here documents a C550/xcore1000 per-channel int8xint4 combine
  kernel or a `FusedMoeGEMM` combine output mode. The pages cover W8A8/
  W4A16/BF16 grouped GEMM and general epilogue fusion, validated primarily on
  SDK 3.8.2.6, not the deployment's MACA 3.10.0.10.
- Therefore the wiki evidence supports the Gate 1A BLOCKED-VENDOR direction
  but does not itself prove or disprove the deployment wheel's instantiation.

## Q8 — page summary: kernel-moe

```bash
python3 /home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677/external/MetaX-KernelWiki/scripts/get_page.py kernel-moe --summary
```

Output:
```text
id: kernel-moe
title: MoE gating, routing, activation and expert GEMM on MACA
type: kernel
chips: ['c500', 'c550', 'c600u']
confidence: source-reported
hardware_validation: source-reported
sources: ['doc-mcoplib-operator-manual', 'doc-mcoplib-moe-w4a16', 'doc-mcoplib-c600-optimization-guide', 'repo-mcoplib-readme', 'repo-tileops-readme', 'repo-tilekernels-readme', 'commit-mcoplib-39511c53f37e', 'commit-mcoplib-f325795aac1e', 'commit-tileops-metax-f7e03a759435', 'commit-tilekernels-metax-6de5ba78ca3c', 'sdk-maca-3-8-2-6', 'exp-c500-device-query', 'repo-vllm-metax-python-api-ops']

A sparse MoE layer has four kernel stages:

Sections: Operator Contract | Implementations (cross-repo) | Variants | Consumer dispatch: vLLM-MetaX mcTlassEx (pinned 02de88f4) | MACA Implementation | Optimization Techniques | Hardware Applicability | Correctness | Performance | Variant Selection | Known Issues | Sources
```
Exit code: 0

`kernel-moe` is a lead page (`wiki/kernels/moe.md`, 24 matches, 8 variants).
It describes MoE routing, activation, and expert GEMM on MACA but does not
document a C550/xcore1000 per-channel combine or an output-combine mode.

Truncation note: Q3 and Q4 are first-page views (`8 of 80` and `8 of 24`).
They are recorded as lead discovery only; the full result sets were not
enumerated and no truncated list is presented as a complete search.
