# Baseline source / provenance — GAP-IDX-01 (Gate 1)

Status: CPU-side record written 2026-12-14 during the W2a parked window. No
GPU work; no SGLang import at benchmark time.

## Baseline kind: binary/API (rules §4)

The deployed consume score operator is the prebuilt DeepGEMM wheel op
`deep_gemm.int8_mqa_logits` (no checkable source). The baseline adapter calls
that exact deployed API through a task-local wrapper; we do **not** claim a
source baseline.

| item | value | source |
|---|---|---|
| op | `deep_gemm.int8_mqa_logits` | `flat_index_logits_tiles` (`MX index_logits.py:72-140`, int8 call `:121`) |
| wheel | `deep_gemm 0.6.0+maca3.10.0.4.dsv41torch2.10` | container 49477 dist-info |
| signature (live) | `(q, kv: tuple, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, backend='maca_c', schedule_meta=None)` | `docs/run_log.md` |
| loaded package path | `/opt/conda/lib/python3.10/site-packages/deep_gemm` | container |
| no compact output | live signature has **no `max_seqlen_k`** | `docs/run_log.md` |
| int8 epilogue | `Int8MqaPolicy`: INT4/int32, 16x16x16 int8 MMA (xcore1004), exact int ReLU, fp32 weighted pair FMA, TF32 cross-quad reduce, kv scale after | `mqa_dtype_policy.hpp:67-142,235-338`, `mqa_epilogue.hpp:60-84`, `mqa_reduce.hpp:28-48`, `nonpaged/dense_kv128.hpp:193-260` |
| header hashes | see `docs/run_log.md` | read-only, container 49477 |
| live call-site hashes | `scoring.py ec492849…`, `index_logits.py 480a4039…`, `dense_blocks.py 1cb20209…` (P0c; consume +3 lines) | `docs/run_log.md` |

## Container and platform provenance

Known values are quoted from the read-only container probe in
`docs/run_log.md`; values that need the stopped container or the coordinator
GPU slot are marked **BLOCKED** with the exact probe. Nothing is invented.

| item | value | status |
|---|---|---|
| host / SSH | `kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0`, port 49477, `10.140.158.130` | known (read-only probe) |
| SGLang-MetaX build | SGLang 0.5.22, sgl_kernel 0.4.9; live tree `/root/metax_sglang` @ `a5817cbe` (`release/v0.5.22` merge) + staged KDA patches | known from `docs/run_log.md` / gap audit; exact full build string **BLOCKED** |
| container image | — | **BLOCKED: coordinator container window**; probe `cat /etc/os-release` and the image digest from the coordinator |
| MACA SDK / KMD / BIOS | `3.10.0.10` / `3.4.24` / `1.30.0.0` (`mx-smi` 2.3.4) | known |
| MACA toolchain (`mxcc`) | — | **BLOCKED: coordinator container window**; probe `which mxcc; mxcc --version` |
| PyTorch | `2.10.0+metax3.10.0.4.dsv41` | known |
| Python | 3.10 (`/opt/conda/lib/python3.10/site-packages`) | known |
| mcTriton | `3.6.0` (`/opt/conda/lib/python3.10/site-packages/triton`) | known |
| DeepGEMM | `0.6.0+maca3.10.0.4.dsv41torch2.10`; package path `/opt/conda/lib/python3.10/site-packages/deep_gemm` | known |
| DeepGEMM loaded `.so` | — | **BLOCKED: coordinator container window**; probe `python -c "import deep_gemm, deep_gemm._C; print(deep_gemm.__file__, deep_gemm._C.__file__)"` and record the sha256 |
| mcoplib | `0.4.15+g28d5782.maca3.9.0.31.torch2.10` | known |
| physical GPU (historical) | GPU7, PCI `0000:e4:00.0`, UUID `GPU-47586373-e8d8-6161-b128-fd4d78a86b6b`, NUMA 6, `taskset 96-111,224-239` | known from the earlier Gate 1 Step-0 window; **not** the current assignment |
| physical GPU (current) | — | **BLOCKED: coordinator GPU slot**; all cards were `Not Available` after the queue-subsystem fault; probe `mx-smi -L` and `mx-smi --show-process` only after coordinator recovery |
| benchmark stream | PyTorch current stream on the assigned card | defined; not yet exercised |

## Baseline adapter (task-local)

`bench/adapter.py` calls the deployed op with the same operands and current
stream as production:

```
deep_gemm.int8_mqa_logits(q, (k_payload, k_scale), w_eff,
                          starts, ends, clean_logits=False)
```

where `starts`/`ends` are the deployed per-request window tensors (the live
signature has no `max_seqlen_k`). The API returns its own full-width output;
`call_baseline` copies it into the preallocated buffer, and that allocation and
copy is counted and reported as part of the baseline call. For a **single
request** (`start=0`) the installed wheel's global-column output coincides
with request-relative columns; `compare_outputs` gathers the baseline values
at the candidate columns. The deployed `flat_index_logits_tiles` row tiling
(`_DEEP_GEMM_SCORE_BUDGET_BYTES = 512 << 20`) is reproduced (`rows=1024` tile
at `lc=131,072`); the composite aggregate row is run per chunk outside the
single-call harness.

## Candidate

`solution/candidate_scores.py` (mcTriton) and `solution/contract.py` (guard,
input validation, CPU epilogue mirror). It is a **new kernel**, not a copy of
a CUDA baseline; the copy-baseline rule does not apply. The kernel's `tl.sum`
epilogue is **not bitwise-aligned** with the modeled pair-FMA/sequential
order; the comparison contract is the documented mask/ULP/selected-score-
multiset fallback in `docs/benchmark_method.md`.

## K operand layout (resolved 2026-12-14, read-only MX source)

Source tree: `/home/tk/work_new/metax_sglang`, HEAD
`15ec9fce0b85d212032e3f543e00a51efec835c7`, working tree clean at read time
(empty `git status --short`). This is the tree that actually contains the
gather implementation below; an earlier revision of this note cited hashes
from a different checkout (`/home/tk/work_new/data/metax/MetaX-MACA/sglang`)
that does not contain `dsv4_fp4_index_k_cache.py`, so those citations were
wrong and are replaced here.

The deployed int8 index-K pool stores one slot as **132 bytes** per page:
`page_size * 128` payload bytes followed by `page_size * 4` fp32 scale bytes
(`python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py:29`,
`INDEX_K_INT8_SLOT_BYTES`). The consume path does **not** hand a 132-byte
strided view to the score op:

- `get_index_k_fp4` in
  `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:954-984` dispatches
  the int8 kind to `gather_int8_index_k` when the buffer is on device, and its
  docstring records the `(payload int8 [n,128], scales float32 [n])` return;
- `gather_int8_index_k` in
  `python/sglang/kernels/ops/kvcache/dsv4_fp4_index_k_cache.py:168-199`
  allocates `payload int8 [n, 128]` and `scales float32 [n]` and its gather
  kernel writes them densely; the returned pair is contiguous
  (`payload.view(torch.int8)`, `scales.view(torch.float32)`);
- the CPU branch in `get_index_k_fp4` applies advanced indexing for the payload
  rows and `.contiguous()` for the scales.

Consequence for this task: the candidate ABI's contiguous
`k_payload [columns,128] int8` + `k_scale [columns] fp32` assumption matches
the deployed gathered operand, so the kernel needs no per-position stride and
no per-row contiguous copy. The 132-byte record is the **cache** layout, not
the gathered operand layout. Source hashes (read-only, same tree):

| file | sha256 |
|---|---|
| `python/sglang/kernels/ops/kvcache/dsv4_fp4_index_k_cache.py` | `2681a1f806c2f9e6dd28d02e5414c0b6d489357830c43ab504998a229c63f4a7` |
| `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` | `dc0afced38f980ab8816a6cc75f3739e7a34a5add2cf5556ab0fd05b6be96d04` |
| `python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py` | `1e48b6df41b3721ad95ac95900ca6567f440b1cb223bbce87f9bdbeb946fb8e6` |

The live container tree must be re-hashed at the next window; the local MX
tree is the source reference for this layout fact.

## Bench assets (resolved)

The official MetaX assets are resolved from the main KDA-Pilot repository
commit `9d37021` and copied into `bench/`; source paths, commit, and sha256
values are recorded in `docs/benchmark_method.md`. `platforms/metax.py` is a
main-worktree untracked file used only for container environment setup and is
not copied. The NVIDIA template is not substituted.
