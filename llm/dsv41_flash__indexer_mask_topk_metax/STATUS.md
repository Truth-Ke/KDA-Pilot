# STATUS — indexer-mask-topk-c550

Updated 2026-12-10 (after the local machine restart). State: **window OPEN,
0.5.22 service stopped by the coordinator; all GPUs free. This agent never
started/stopped/signalled the service.** GPU work runs on `DEVICE=4`,
`taskset -c 144-159`.

## 1. Newest work: candidate-block torch-topk call-site replacement

Cross-review asked to replace the two torch-topk call sites with the existing
in-tree JIT kernels, gated by one flag, default OFF:

- **Flag**: `SGLANG_OPT_DSV4_CAND_TOPK_JIT` (EnvBool, default False), next to
  the other `SGLANG_OPT_*_CANDIDATE` flags in `sglang/srt/environ.py`.
- **Call sites**: `candidate_blocks.select_candidate_block_mask` (decode mask
  path) and `candidate_blocks.select_candidate_block_ids` (prefill publish
  path) now dispatch to `amax8_varlen` + `topk_transform_paged_v2` (the same
  pair behind `amax_topk_blocks`) when the flag is set; otherwise the original
  torch code path runs unchanged. A `_keep_from_ids_kernel` scatters ids into
  the one-byte keep mask. `dense_blocks._publish_prefill_blocks` uses
  `width_align=8` only under the flag (8-float row alignment).
- **Prerequisite infra fix**: `kernels/jit/utils/compile/toolchain.py`
  `base_include_paths()` now adds `$CUDA_HOME/include` and `$MACA_PATH/include`
  on MACA. Without it the in-tree JIT cannot compile any MACA kernel (the
  cu-bridge driver, unlike nvcc, does not add its own headers); the deployed
  service never hit it because `MX_OPT_TOPK_TRANSFORM=1` uses prebuilt mcoplib.
- **Backups / revert**: pristine files (hash-verified against Gate 0) in
  `runs/run_dev_stopwindow/tree_backup/` and on the host at
  `/root/metax_sglang_patch_backup_20261210/`. Patch + per-file pristine/patched
  hashes in `docs/patches/0001-dsv4-jit-candidate-topk.patch` and
  `docs/patches/0001-hashes.txt`.
- **Correctness (flag ON)**: `runs/run_dev_stopwindow/check_jit_topk.json`
  all_pass=true over 10 decode + 2 prefill shapes: ids **identical** (set and
  −1 counts), keep mask equal, kept-block value multiset equal, selected-score
  multiset equal; heavy ties, NaN rows, zero-length rows and 1M captured width
  included. Flag OFF is bit-identical to the frozen torch reference on every
  case.
- **Operator-level AB (same process, wall clock + sync, eager)**: decode
  0.94 → 0.23 ms/call at the production shape (4.06x; rows 4/16: 1.61x/2.14x;
  lens 65536: 3.42x; 131072: 3.05x). Prefill 0.31 → 0.16 ms (1.96–1.98x).
  Launch-floor util (same JIT pipeline at lens=1): 96.4–101.4% for lens ≤
  65536, **70.3% at 131072**; prefill 98.6–99.7%.
- **Per-step attribution (measured, not window totals)**: Gate 0 trace shows
  exactly one `select_candidate_block_mask` per verify step (1 maxima + 1 torch
  block topk + 1 publish); the prefill call site does not run in decode. The
  eager AB delta is ~0.71 ms/step; the trace's torch multiblock topk kernel is
  ~200 µs/step GPU, so the replay-side saving is bounded by that plus CPU
  dispatch — no claim is made beyond the measured AB.
- **Not done**: no service restart (guardrail); Gate 3 e2e and model QA remain
  the coordinator's later window.

## 2. Earlier operator candidates (unchanged)

- Mask (coverage guard + persistent `s8_t512_w8`): accepted at lens ≤ 16384 —
  28.3 µs vs 166.1 µs at rows60/lens8192 (5.87x, 80.9% of the 22.9 µs launch
  floor); 78.9–83.0% util and 1.32–5.87x across all decode buckets.
- Block selection (two-pass native top-k): accepted at rows ≥ 16 —
  410.1 µs vs 913.9 µs (2.23x, 103.5% of the 424.6 µs pipeline floor); guard
  `rows>=16`, deployed default below it.
- **Long-lens mask (lens ≥ 16376)**: diagnosed to hardware. Store-path probes
  (candidates_020) show C550 runs fully-active contiguous waves at 466–514
  GB/s but partially-active wave stores at 60–180 GB/s regardless of codegen
  (Triton scalarizes masked stores to `stg.predicator.f32`; the native
  `stg_b128_predicator` builtin is equally slow). A correct scattered mask
  write is therefore capped near 80 GB/s. Triton shift scan: 0.245 ms at
  131072 (9.2x vs deployed, 11.8% of the 29.0 µs traffic roofline);
  native C++/cucc (exact): 0.370 ms (6.1x, ~8%); read-kept + unconditional
  store: 0.069 ms (~42%). None reaches the 70% floor on the traffic roofline.
- **Fused mask+top-k (candidate_021)**: 2 launches (dense gather + page map,
  native top-k over the 16384-wide compact row with `page_size=1`). Exact by
  selected-score multiset. 0.1223 ms vs the deployed mask+topk pair 0.2506 ms
  at rows60/lens8192 (2.05x) and 0.1251 ms vs 2.228 ms at 131072 (17.8x).
  Not accepted on a roofline yet: the gather is scattered-read bound and the
  fixed-width top-k costs ~50 µs; the launch-floor probe is invalid (all-−inf
  compact rows hit a slow top-k tie path). Recorded as `revise`, open.

## 3. Deliverables

`docs/gate0.md`, `docs/gate1.md`, `docs/results.md`, `docs/dispatch.md`,
`docs/patches/0001-dsv4-jit-candidate-topk.patch` (+ hashes),
`candidates.jsonl` (31 records), `benchmark.csv`,
`runs/run_dev_stopwindow/` (check JSONs incl. `check_jit_topk.json`,
`check_token_topk_v2.json`, `check_fused_select.json`, graph/fused/probe bench
JSONs, `probe_fast_topk.json`, `fast_topk_select.json`,
`fast_topk_skipshort.json`, `tree_backup/`).

## 4. Round 3 (2026-12-10): consume kernelization, per-step counters, long-context decision

- **Dense consume selection kernelized** (candidate_024, flag-gated): Triton
  candidate gather (NaN→+inf to reproduce torch's NaN-first ranking) + JIT v2
  top-k + Triton position remap; exact on 7 cases (values, −1 underfill, NaN
  picks, ties); 3.37–4.92x (0.65–0.69 → 0.136–0.147 ms).
- **Per-step attribution measured** (candidate_026, counters in
  `_CAND_TOPK_STATS`): exactly 1 `select_candidate_block_mask`/step; flag0
  1.3301 → flag1 0.4227 ms/step (delta 0.907 ms, 3.15x on the publish pair);
  prefill/consume counters are 0 in the decode loop; consume path measured
  separately 0.813 → 0.178 ms. Eager numbers; the trace's torch block-topk is
  ~200 µs/step GPU and bounds the replay saving.
- **Long-context re-check**: at lens 16376 the mask is guard-no-op
  (`masked_cols=0`); our Triton candidate measures 28.4 µs = 77.6% of its
  22.0 µs floor (5.70x vs deployed) — the 41.8% figure is not reproduced by
  this measurement. The exact C++ mask (candidate_025) is the guarded-region
  best: 96.5/99.8/101.3% util at 8192/16376/16384 (7.7x vs deployed at 8K).
- **Dispatch vs fusion: fusion** — no replay-safe lens dispatch exists; fused
  mask+topk is flat ~0.122–0.126 ms across all contexts vs split 104.6 µs
  (8K) → 426.5 µs (131072). Fusion is the direction, pending gather
  optimization; the split with candidate_025 remains the accepted short-context
  path. Patch/hashes updated (`docs/patches/`), flag still default OFF, no
  service restart.

## 5. Deliverables added at the coordinator's request (2026-12-10)

- `docs/hardware_utilization.md` — profiled hardware reflection for the
  below-floor kernels: torch-profiler trace (`profile_failing_131072.json`,
  summary JSON), eight store-path probes, and the negative mx-smi result
  (0%/3 MB/s even during a 1.36 TB/s copy; device mapping verified). Feature
  audit covers mcTlass tile/stage, SMMA/XCORE, async copy/TMA-equivalent,
  clusters, PDL, L2/SMEM, warp specialization, vectorization, occupancy and
  MCCL, with MetaX-KernelWiki page citations and the concrete next steps
  (full-line merge, fused gather with `ldg_b128_bsm` staging, PDL).
- `docs/kda_experience.md` — task/result summary, KDA strengths, concrete
  shortcomings (KDA CLI `ModuleNotFoundError: yaml` with the documented
  interpreter; `task.yaml` has no stage commands; `check-benchmark` rejects the
  harness schema with six concrete field errors; no remote-host/device-lease or
  stop-window support; environment/toolchain traps with time estimates), a
  critical MetaX-KernelWiki review with query examples, and ten concrete
  improvement suggestions.
- Evidence: `runs/run_dev_stopwindow/kda_cli_probe.txt`,
  `kda_check_benchmark.txt`, `mxsmi/`, `mxsmi_samples_summary.json`,
  `profile_failing_summary.json`.
- Binding-gate stance unchanged: short-context operators accepted; the
  long-context region stays open (fusion is the chosen direction, gather
  optimization next). Flag `SGLANG_OPT_DSV4_CAND_TOPK_JIT` remains default OFF;
  patch/hashes unchanged by this round; no service restart.

## 6. GPU ownership rule (binding, 2026-12-10) and gate evidence

- This session owns **GPU4 only** (`CUDA_VISIBLE_DEVICES=4`,
  `MACA_VISIBLE_DEVICES=4`, `taskset 144-159`). The service is never
  started/stopped/signalled.
- Every run now passes `scripts/gpu_preflight.sh` first: the rule-mandated
  mx-smi check (GPU4 no process, 0% util) plus a cooperative
  `flock /tmp/kda_gpu4.lock`; the workload itself runs under the same lock, so
  this session's runs cannot stack. Validation: lock held → preflight exit 3,
  runner exit 3, no artifact; lock free → exit 0 (evidence:
  `runs/run_dev_stopwindow/gpu_observability_probe.txt`).
- **Caveat that must be reported**: on this host mx-smi 2.3.4 reports 0% util
  and "no process found" even during our own 1.36 TB/s copy, and the busy
  process holds no MACA device fd — so the mx-smi busy check cannot detect
  real contention, including other agents' processes. The cooperative lock is
  the enforceable part; an out-of-band busy signal is needed for
  cross-agent exclusion.

## 7. Score-stage evaluation (2026-12-10)

`docs/score_stage_evaluation.md`: verified the int8 MQA-logits flow and
profiled it from the production VERIFY trace (20 bins), now with per-bin
steady-state medians (`scripts/score_stage_bins.py`,
`runs/run_dev_gate0/score_stage_bins.json`; the 20-bin means were inflated by
outlier bins — stage span median 521 µs vs max 1336 µs). Steady per step:
flat-walk logits 35.5 + 17.9 µs (8 calls, actual-length schedule), schedule
builders 23.9, topk v1 93.7 (5 calls), topk v2 33.0 (3), torch multiblock
topk 97.5 (targeted by CAND_TOPK_JIT), indexer q rope/hadamard/quant 22.5.
The 0.5.21 `int8_mqa_logits` 3.95 s CPU self time is first-call module load
(2.5-6.0 s/rank; steady 1.3-2.0 ms/call, family ~5.2 ms/16 calls at ~2.5K
tokens) and is not used for sizing; sizing uses this 0.5.22 trace + Gate 1
TPOT, with the confirmed decode all-reduce 2.145 ms/step and ~2.4% mask/topk
share as cross-checks.
The 979 µs/step `_per_token_quant_int8` is MoE/W8A8, not the indexer (verified
callers). Verdicts: (a) streaming topk rejected at 8K (≤45 µs/step upside,
requires vendor scorer rewrite; DeepGEMM 0.6.0 has fp8 but no int8 fused
topk); (b) per-request lengths already satisfied by the paged schedule;
(c) tile/policy tuning is vendor-scope; the v1→v2 token top-k call-site swap
has ~40 µs/step headroom (measured and made default in §9);
(d) max_seqlen_k confirmed absent, but the store is length-bounded so the shim
is allocation/locality only. No service restart; flag remains default OFF.

## 8. Scope rule: single-instance only (binding, 2026-12-10)

- This task's operator work is **single-instance decode only**. No PD
  disaggregation and no context-parallel (CP/DCP) path is touched. If a future
  candidate is gated by `is_cp_active`, PD, DCP, disaggregation or mooncake,
  stop and record it as out of scope.
- Audit of the changed and called paths:
  - `kernels/ops/attention/dsv4/candidate_blocks.py`,
    `srt/layers/attention/dsv4/v41_indexer/dense_blocks.py`,
    `kernels/jit/utils/compile/toolchain.py`: zero references to
    `is_cp_active`, PD, DCP, disaggregation or mooncake.
  - The DCP-specific top-k entry `topk_transform_candidates_v2`
    (`kernels/ops/attention/dsv4/topk.py:273`) is called only by
    `srt/layers/attention/dsa/dsa_dcp_sharded.py:379`; the candidates here use
    `topk_transform_paged` (v1) and `topk_transform_paged_v2`, which take no
    DCP arguments.
  - `srt/environ.py` contains pre-existing registry entries for PD/DCP/mooncake
    and the withdrawn `MX_ENABLE_PREFILL_COMPRESSED_KV_REUSE`; our patch adds
    only `SGLANG_OPT_DSV4_CAND_TOPK_JIT`. The environ hunk in
    `docs/patches/0001-dsv4-jit-candidate-topk.patch` is generated against the
    deployed file + that flag only (hash-verified), so unrelated local DCP
    entries from another agent's uncommitted work are neither included nor
    synced.
- `MX_ENABLE_PREFILL_COMPRESSED_KV_REUSE` is PD/CP-gated and withdrawn from the
  task list; it was never used in this workspace.
- The production trace's MCCL all-gathers are TP communication inside the
  single instance (decode all-reduce 2.145 ms/step); they are outside this
  operator and not a PD/CP path.

## 9. Round 5 (2026-12-10 20:45): v1->v2 full-shape equivalence + default; fused block select

**A. Decode token top-k v1 -> JIT v2 (flag `SGLANG_OPT_DSV4_TOKEN_TOPK_V2`).**
- The call-site swap (`dense_blocks._token_topk_transform`, guard predicate
  `_token_topk_v2_eligible`) is in the tree; this round ran the full-shape
  equivalence + measurement; the delivered **default is OFF** for the Gate 3
  baseline and is enabled with `SGLANG_OPT_DSV4_TOKEN_TOPK_V2=1` (the earlier
  default-ON decision is superseded by the 23:05-23:15 acceptance update;
  `MX_OPT_TOPK_TRANSFORM=1` keeps AOT v1 as the OFF control).
- Correctness `check_token_topk_v2.json` all_pass=true: 10 decode shapes
  (rows 4/16/60; lens 8192/16376/65536/131072; captured width 1M; mixed lens),
  consume-masked, underfill (3296/3296 -1), zero-length (1465/1465), quant ties
  (values equal; at 131072 v2 matches the torch reference 60/60 while the
  deployed AOT v1 picks 126.0 where the reference is all 127.0), guard
  predicate 7/7. NaN is out of contract for the finite int8 scorer (v2 emits
  duplicate picks under NaN; recorded for Gate 2).
- Graph-regime measurement (production replay, 5 calls/step,
  `token_topk_graph.json`): v1->v2 delta 0.030/0.035/0.108/0.122 ms/step at
  lens 8192/16376/65536/131072; speedup 1.27-1.47x; v2 util vs the measured
  launch floor 49.8%/39.3%/18.2%/11.4%. Width=lens vs width=1M identical
  (length-bounded, no captured-width regression). Eager timing is host-bound
  and only used for the checker.
- Report: `docs/results.md` §9. Patch/hashes regenerated:
  dense_blocks `fa932837...`, environ `b3c8697c...`, patch applies cleanly to
  pristine and reproduces the deployed tree.

**B. Fused block selection on the nv radix template (prototype, not integrated).**
- `src/fused_block_select.py`: 2 kernels (length-bounded keys + chunked
  4-level radix select, keep zeroed as int32 words and scattered in the select
  kernel), k<=2048, no mcoplib. Exact (ids, keep over the valid prefix, value
  multiset) on all 13 non-NaN cases incl. quant ties at 65536/131072 and a
  mixed NaN row; `check_fused_select.json` all_pass_values=true.
- Graph timing (rows 60, captured width 1M): deployed 756/759/714/753/836 us
  vs fused 80.8/82.2/108.5/182.3/292.2 us at lens 8192/16376/32768/65536/131072
  = 9.4x/9.2x/6.6x/4.1x/2.9x. Util vs the 79.6 us lens=1 launch floor:
  98.4%/96.8%/73.3%/43.6%/27.2%.
- Verdict: accepted at 8K/16K/32K; 64K/128K are operator-level faster but
  below the 70% floor (residual: one-program-per-row select = 154 us at 128K,
  ~300 GB/s keys read). Proposed flag `SGLANG_OPT_DSV4_FUSED_BLOCK_SELECT`
  after the multi-CTA histogram/streaming-loop round. Report: results §10.
- Revised findings applied: the JIT mask chain is 3 launches (amax8_varlen +
  topk_transform_paged_v2 + keep scatter; `plan_topk_v2` launches nothing on
  MACA), and long-context numbers follow `docs/results.md` (mask 11.3% at
  131072, 77.6% at 16376; select 78.4% at 131072) — the withdrawn 41.8%/4.7%
  figures are not used.
- Evidence synced to `runs/run_dev_stopwindow/`: `check_token_topk_v2.json`,
  `token_topk_graph.json`, `debug_v2_ties.json`, `check_fused_select.json`,
  `fused_graph.json`, `fused_graph_32k_64k.json`, `fused_phases.json`.
- GPU4 only, preflight+flock before every run; service never touched.

## 10. Round 6 (2026-12-10 22:40): mcoplib top-k deep dive + fast_topk; McFlashInfer review

**Source reading (mcoplib 0.4.15, /home/tk/work_new/mcoplib-0.4.15).** v1's
production-lens path is branch A `histogram_4096_topk` (single pass,
register-held row, **one** 4096-bin shared histogram fed by `atomicAdd` from
all 1024 threads, then a 4096-bin shared-memory scan); v2 uses the
register-resident `Register4` path over 256-bin radix levels. Both are
single-pass at lens 16376, so the gap is the 4096-bin coarse histogram's
atomic contention plus scan, which branch A cannot split per warp (16 x
4096 x 4 B = 256 KB smem); branch B (`>16384`) already uses per-warp
`s_warp_hist[16][256]` and its header calls atomics the dominant MACA cost.
Re-measured with the unit_test bandwidth formula (`bs*(2*seq+k)*4`,
test_sgl_topk_transform_512.py), eager and graph: at bs60/seq16376 v1 46.9 us
eager / 25.3 graph, v2 15.9 / 18.2 (graph GB/s 315 vs 438); at bs132/seq66551
branch B v1 147.9 / 126.7, v2 82.9 / 85.3 (GB/s 557 vs 827). The eager column
inflates v1 by ~23 us of AOT dispatch; graph matches the production trace
(19.8 vs 19.0 us), and the graph gap plus dispatch explains the traced
18.7 vs 11.0 us.

**fast_topk (official, fixed k=2048).** `torch.ops.sgl_kernel.fast_topk`
exists in the installed build (`0.4.15+g28d5782`) and is registered by
`import sgl_kernel` (already done by the tree; `mcoplib.sgl_kernel` works too;
a bare `import torch` does not). Contract: fp32 score dim 2 with
stride(1)==1 (row stride free), contiguous int32 indices `[rows, 2048]`,
contiguous int32 lengths, row_starts None for decode. Probe
(`probe_fast_topk.json`): length<=2048 keeps positions 0..len-1 and -1 pads
(no sort; scores not read); longer rows run the exact 1024-bin + 4-round
radix core; all 2048 slots written; set/value equal to torch on every case.

**Chain comparison** (`select_candidate_block_mask`, k=2048, rows 60,
captured width 1M, graph replay; `fast_topk_select.json`,
`fast_topk_skipshort.json`; full table in `docs/results.md` §11):

| lens | torch | JIT chain | maxima+fast_topk | **amax+ft+word-keep (H2)** | H3 (+skip-short) |
|---|---:|---:|---:|---:|---:|
| 8192 | 746.0 us | 195.6 | 311.8 | **61.0** | 60.2 |
| 16376 | 752.4 | 196.1 | 313.5 | **62.0** | 62.3 |
| 32768 | 710.5 | - | - | **90.0** | 90.5 |
| 65536 | 750.3 | 244.1 | 375.0 | **105.1** | 108.4 |
| 131072 | 833.9 | 290.8 | 403.3 | **160.9** | 152.4 |

`fast_topk` alone is 4.9/4.9/21.8/27.8 us; the deployed maxima pass it
replaces costs 149.7-165.0 us, and the full-width `torch.zeros` keep costs
~143 us (H2 zeroes only the row's own blocks with int32-word stores). H2/H3
are exact vs deployed on all normal/mixed/quant-16376/NaN cases (ids sorted,
value multiset, keep valid prefix); quant-131072 ids differ only in tie
permutations with equal value multiset. Launch floor (same chain at lens=1):
61.8 us H2 / 62.2 us H3. H3 util: 103%/99.8%/68.7%/57.4%/40.8%;
operator-level speedups 12.4x/12.1x/7.9x/6.9x/5.5x at
8K/16K/32K/64K/128K. Verdict: accepted at 8K/16K; 32K borderline (68.7%);
64K/128K below the 70% floor but 6.9x/5.5x deployed. The custom fused
prototype (candidate_028) is superseded on this chain by 1.3-1.9x.

**Integration proposal:** flag `SGLANG_OPT_DSV4_FAST_TOPK_SELECT` in
`select_candidate_block_mask` = `amax8_varlen` + `fast_topk(keys, ids,
ceil(lens/8), None)` + length-bounded keep word-zero + `_keep_from_ids`
scatter; guards in `docs/dispatch.md` §7; fallback to the deployed torch path
everywhere else; no mcoplib rebuild.

**Counter-evidence recorded (topk_decode.cu):** the prefill windowed-sampled
single-pass candidate stage loses on decode (191 vs 275 GB/s; the decode
metric counts one read) and at length 107520 sampling variance drops real
top-k members (strict set equality fails) - do not pursue LiteTopK sampling
for decode. **Clean-rebuild warning:** a packed-key variant once "passed"
only via a stale object file; a clean build of the wrong variant mis-selected
~97%; validate after deleting `.o` and `.so`, and `__floats2half2_rn(a,b)`
puts `a` in the LOW half (swapping fails decode set equality).
`McFlashInfer` comparison added to `docs/hardware_utilization.md` §5
(b128 BSM/cp.async not applicable to the two-pass topk because the global
threshold is unknown until the full histogram; per-warp sub-histograms are
already in v1 branch B and proposed for our fused radix; swizzle does not
apply to value-hashed histograms; predicated b128 stores apply only to the
contiguous keep zero-fill).

**GPU discipline:** another tenant cycles short python processes on GPU4;
every run still passes the binding mx-smi preflight first. A new
`scripts/run_remote_wait.sh` fuses the wait loop with the run under the same
flock to remove the preflight/start race; aborted preflights never ran any
workload. Service never touched.

## 11. Gate 3 request (2026-12-10 23:25) — prepared, waiting for the coordinator's window

Full document: `docs/gate3_request.md`. Bench script: `scripts/gate3_bench.sh`
(HTTP client only; the service is never touched by this session).

- **Remote tree confirmed default OFF and env-enableable** (host
  `/root/metax_sglang/python`, sha256-verified): environ.py:770
  `SGLANG_OPT_DSV4_CAND_TOPK_JIT = EnvBool(False)`, environ.py:776
  `SGLANG_OPT_DSV4_TOKEN_TOPK_V2 = EnvBool(False)`; dense_blocks gates at
  :117/:399; hashes candidate_blocks `d96e5cda...`, dense_blocks
  `fa9328...`, environ `5bf8909b...`, toolchain `48a7241a...`; the patch
  applies to pristine and reproduces them (`docs/patches/`). `start_0522.sh`
  does not clear extra env, so the flags are enabled by exporting them in the
  launching shell. **The earlier TOKEN_TOPK_V2 default-ON decision is
  superseded by the 23:05-23:15 acceptance update: the delivered default is
  OFF and Gate 3 decides.**
- **Switches / ablation units**: S1 `SGLANG_OPT_DSV4_CAND_TOPK_JIT=1` (decode
  mask/select chain; also the prefill publish and dense consume JIT call
  sites - disclosed), S2 `SGLANG_OPT_DSV4_TOKEN_TOPK_V2=1` (5 decode token
  top-k calls, independent). Matrix: A/A-1, S1, S2, S1+S2, A/A-2, >=3 rounds
  each, both shape groups, interleaved; no packed attribution. S3 (fast_topk
  chain, candidate_029) is measured but not integrated and is excluded; it
  is mutually exclusive with S1.
- **Shapes**: 8K GSP (7782+410, output 64, c15, 64 prompts, warmup 15) and
  long-context GSP (120K system, output 64, c4, 8 prompts); metrics
  output_throughput (primary), median TPOT/TTFT.
- **Expectations**: S1 ~0.4-1.1% (traced torch block top-k 97.5-200 us/step
  on TPOT 17.8-24.3 ms); S2 ~0.13-0.2% at the production bucket (likely below
  the 0.5% line alone; recorded as a live ablation unit); S1+S2 ~0.5-1.2%.
  Acceptance: median improvement >= 0.5% and outside the A/A band.
- **Rollback**: env OFF (defaults already OFF, no file change); pristine
  hashes/backups and the standalone patch for a code revert.
- **Precision**: S1/S2 full-shape equivalence evidence unchanged; model QA
  (>=100 prompts, GSM8K, logprob) if the coordinator requires it.
- Waiting for the coordinator to announce the window; no GPU work from this
  session while the service is up.

**Window standby (23:32-):** the Gate 3 window is owned by kda-qknorm (service
start/stop and bench). This session runs no GPU work and does not touch the
service. CPU-only preparation done: `scripts/gate3_analyze.py` (A/A noise
band, per-config ablation verdict; self-tested on synthetic rounds) and the
window runbook appended to `docs/gate3_request.md` §9 (per-config env, 3
rounds, bench + analyze commands).

## 12. Gate 3 window 2 execution (2026-12-11 01:45-, executor: this session)

Method: 8K GSP (system 7782 + question 410, output 64, 64 prompts, c15,
warmup 15), two cache regimes per arm per the coordinator's methodology -
**cold** (`--flush-cache` each round, attribution) and **warm shared-prefix**
(no flush, production regime; primary judgment = warm paired, cold
auxiliary). Each arm: one service start/stop, >=3 rounds per regime. Service
start/stop only by this session inside the window; GPUs verified free between
arms.

- **A/A-1 baseline (CAND=0, TOKEN=0)**: environ confirmed on the service
  process. Cold 180.3/188.3/181.2 tok/s (median TPOT 32.8/29.5/33.3 ms,
  TTFT 620/415/549 ms); warm 461.6/431.1/456.8 tok/s (TPOT 23.6/26.4/23.3 ms,
  TTFT 357/529/487 ms). 10 rounds, no crash. The pre-flush cache-learning
  rounds (196.9/399.7/386.6/502.2 tok/s) are archived under
  `runs/gate3/aa1_preflush/` and are not used for the verdict.
- **S1 (CAND=1, TOKEN=0)**: environ confirmed. Cold r1 already 27% below
  baseline (131.1 tok/s, TPOT 60.5 ms, TTFT 991 ms); during the next round the
  service hit a **memory-handle/VMM exhaustion** (`failed to create memory
  handle, size 20 MB`, `[vmm_map_nodes_to_gpu] ioctl map mem failed`), then a
  prefill MoE `torch.empty` raised `RuntimeError: CUDA driver error: invalid
  argument`; the scheduler exception triggered the watchdog and the process
  tree was killed. r2/r3 and the warm rounds failed (connection refused / not
  ready). A/A-1 ran the same protocol for 10 rounds without a crash, so the
  regression and crash are candidate-correlated; S1+S2 was **skipped as
  unsafe** (same S1 code). S1 e2e verdict: **FAIL (crash + 27% cold
  regression)**; the flag stays default OFF. Evidence: `runs/gate3/s1/`
  (r1 JSON), `runs/gate3/s1_crash/crash_trace.txt`, `launch.gate3-s1.log`.
- **Tooling fixes found during the window**: the bench client needs the MACA
  `LD_LIBRARY_PATH` (`libmpi.so.40`); bash reserves `GROUPS` (it is the
  caller's group-id array, root=0) so the group selector is `BENCH_GROUPS`;
  per-round cache state is selected with `CACHE_FLUSH=1/0`.
- **S2 alone (CAND=0, TOKEN=1)** started as the remaining independent arm
  (the matrix's "S2 单独" item); results appended below when complete.
- **Window lesson (service restart plumbing)**: after the S1 crash the start
  script refused to start because the crashed main PID (431653) was a zombie
  (`Z`, PPID=1) and `kill -0` treats zombies as alive; the container's init
  does not reap them. GPUs and port were free; removing the stale
  `sglang_0522.30000.pid` (this window's own crashed service) was required
  before the next start. Any post-crash window should check `/proc/<pid>/stat`
  state, not only `kill -0`.
- **S2 alone (CAND=0, TOKEN=1)**: environ confirmed. Cold 172.2/187.4/192.4
  tok/s (TPOT 33.6/36.0/39.5 ms); warm 474.6/468.4/478.6 tok/s (TPOT
  21.6/23.9/22.0 ms). Paired analysis (`scripts/gate3_analyze.py`,
  `runs/gate3/analysis/`): **warm (primary) throughput paired +4.77%**
  (pairs +2.83/+8.66/+4.77, all positive; median-based +3.90% vs the baseline
  warm band [-5.64%, +1.04%]), **TPOT paired +8.39%**, TTFT paired +25.2%.
  Cold (auxiliary): throughput paired -0.46% (inside the cold band),
  TPOT paired -18.8%, TTFT -76% - no cold signal and apparent regressions;
  S2 touches only decode call sites, so the cold TTFT deltas cannot come from
  the operator and are attributed to arm-order drift, but the cold TPOT
  regression is recorded rather than explained away. A/A-2 was not run
  (window time), so "exceeds the A/A paired band" is assessed against the
  within-baseline warm band.
- **Window verdict**: S2 (TOKEN_TOPK_V2) meets the updated e2e bar in the
  primary warm shared-prefix regime (+4.77% paired throughput, +8.39% TPOT)
  -> **KEEP the candidate; flag stays default OFF and is enabled with
  `SGLANG_OPT_DSV4_TOKEN_TOPK_V2=1`**; next optimization may start.
  **Superseded by §13**: the 10:10 recheck did not reproduce this (paired
  median -7.75% with w1 discarded, inside the A/A-2 band); S2 is NOT
  accepted and stays default OFF. S1
  (CAND_TOPK_JIT) **FAIL: service crash (memory-handle/VMM exhaustion) plus a
  27% cold regression**; keep default OFF and do not propose for e2e until
  the prefill-time memory peak is understood (the operator-level evidence
  remains valid, the serving integration does not). S1+S2 was skipped as
  unsafe (same S1 code). S3 (fast_topk chain) was not integrated and remains
  a follow-up.
- **Window close state**: `ACTION=stop` -> "stopped port=30000 pid=467760";
  port 30000 free; `mx-smi` shows no process on any of the 8 GPUs. Evidence
  synced to `runs/gate3/` (`aa1/`, `s1/`, `s2/`, `s1_crash/`,
  `aa1_preflush/`, `analysis/`).
- 2026-12-11 10:52, updated 11:35: `docs/kda_experience.md` updated (551 lines) — this round's Gate 3 cases (policy-12 activation, request 8192 vs served 8398/8376.5, prefix-cache drift, zombie pidfile, missing curl, S1 VMM crash, cross-session/window ownership, compaction), MetaX-KernelWiki review, mcoplib-0.4.15 + McFlashInfer source experience; the S2 recheck verdict (negative), the A/A-2 noise datum (−9.09%) and the subreaper lifecycle change (pidfile = supervisor; activation PID = service child) are included; written CPU-only.

## 13. S2 recheck window (2026-12-11 10:10-11:10): OFF-ON-OFF + A/A-2 — S2 NOT confirmed

- **Protocol**: A/A-1(0,0) -> S2(0,1) -> A/A-2(0,0); one start/stop per
  arm; warm 8K GSP only (3 rounds/arm, warmup 15; primary judgment discards
  the first round per the coordinator); no cold rounds.
- **Activation proof (policy 12)**: S2 arm (pid 482831) environ
  `SGLANG_OPT_DSV4_CAND_TOPK_JIT=0, SGLANG_OPT_DSV4_TOKEN_TOPK_V2=1`; a
  `/start_profile` + 5-token `/generate` + `/stop_profile` trace (8 TP files
  under `/tmp/gate3b_s2_profile/`) contains the v2 JIT kernel
  `sglang::topk_mode_1::topk_main_kernel<false, 2, (TopKMode)1>` (defined at
  `sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh:574`) 9 times on TP-0 and
  TP-7, plus the v1 AOT `topk_transform_kernel<512u, false, 4096u>` 15 times
  from the remaining call sites. A/A-2 arm (pid 491263) environ both flags 0;
  `launch.gate3b-aa2.log` has 0 matches for
  `topk_v2|topk_transform_paged_v2|JIT module.*topk`, i.e. the v2 JIT module
  was never built at baseline. Counts: `runs/gate3b/activation_s2.json`,
  `activation_aa2.json`.
- **Rounds (output tok/s / median TPOT ms)**: A/A-1 186.4/37.49,
  469.3/23.13, 471.4/21.98; S2 201.2/31.45, 403.4/26.98, 464.6/22.28; A/A-2
  186.4/44.45, 477.5/22.67, 428.6/22.59.
- **Primary judgment (w1 discarded, pair w2/w3)**: S2 vs A/A-1 throughput
  -14.05%, -1.44% -> median **-7.75%**; A/A-2 vs A/A-1 paired band
  **[-9.09%, +1.75%]**. S2 fails both >=+0.5% and > band; TPOT also negative
  (-16.63%, -1.37%). Reference with w1 included: S2 median -1.44%, still
  inside the band. **Verdict: S2 NOT confirmed** — the window-2 +4.77%
  (candidate_030) did not reproduce; candidate_030 is superseded by
  candidate_032 (reject), the flag stays default OFF, and S2 is recorded as a
  negative e2e result. The A/A-2 arm itself swung -9.09% at w3, so the
  3-round warm bench noise swamps the operator-level bound (0.13-0.2% of
  TPOT); this protocol cannot confirm a sub-percent candidate.
- **Window close**: A/A-2 `ACTION=stop` -> "stopped port=30000 pid=491263";
  port 30000 free; `mx-smi` no used/process lines; 111 defunct
  `sglang::schedul` zombies (Z, PPID=1, harmless, un-reaped by container
  PID 1) remain; process checks must filter by state (`ps -o stat=`) rather
  than `kill -0`/pgrep alone.
- **Evidence**: `runs/gate3b/` (`8k_{aa1,s2,aa2}_w{1,2,3}.json`,
  `analysis_warm.txt`, `verdict_w2w3.txt`, `activation_s2.json`,
  `activation_aa2.json`); profiler traces on the host at
  `/tmp/gate3b_s2_profile/`.

## 14. Lifecycle change (2026-12-11 11:30, coordinator): subreaper supervisor

- The deployment entry now defaults to `SGLANG_USE_SUBREAPER=1`
  (`/root/kda-tasks/tools/subreaper_exec.py`, `PR_SET_CHILD_SUBREAPER`):
  the supervisor fork/execs the service and `waitpid`s orphaned
  `sglang::schedul`. Unit test: no-supervisor control +1 zombie, supervisor
  +0, whole-group TERM +0; each stop previously leaked ~19 zombies (one per
  TP rank).
- **PID semantics changed**: the pidfile PID is the **supervisor**; the real
  service is its child. Activation checks (`/proc/<pid>/environ`,
  `/proc/<pid>/maps`) must use
  `pgrep -f 'python -m sglang.launch_server'` (the supervisor cmdline does
  not contain that string). `ACTION=status` prints the supervisor in the
  pidfile line; `ps --ppid <pidfile-pid>` shows the service.
- Stop recognises `subreaper_exec.py` and TERMs the whole group; the
  supervisor reaps and exits with zero new zombies. If start fails in the
  supervisor (exec/prctl), fall back to
  `SGLANG_USE_SUBREAPER=0 ACTION=start /root/metax_sglang_start_0522.sh` and
  record the fallback.
- Per-arm lifecycle evidence (§5.2): before every arm record `ACTION=status`
  (pidfile state, port owner, health, zombie count); stop before every
  start; never kill zombies; after a crash status -> stop -> start; record
  zombie start/end counts in the arm record.
- Applied to `task.yaml` (`deployment_activation.lifecycle_2026_12_11`),
  `docs/gate3_request.md` §8, and `docs/kda_experience.md` case 5. No service
  action was taken by this session during the coordinator's validation.

## 15. New direction (2026-12-11 11:40): mask+select 5->1 radix fusion — Gate 0/1

- **Gate 0 from the existing production trace** (VERIFY, 20 bins, 60 rows,
  captured lmax 1,000,448, actual lens ~8K): the report's "5 roles" are
  **12 launches/step** — consumer mask `_mask_candidate_scores_kernel` 4×48.7
  = 194.8 µs, block maxima `_candidate_maxima_kernel` 1×58.3, publish keep
  `_publish_candidate_keep_kernel` 1×5.6, native token top-k
  `topk_transform_kernel<512u>` 5×19.0 = 94.8, torch block top-k `mbtopk`
  family 1 op / ~18 kernels = 200.5; total 553.9 µs/step.
- **Fusion boundary**: only F1 (source-side maxima + block top-k + keep,
  3 launches) can legally become one pure-Triton per-row kernel (nv
  `select_candidate_block_ids_triton` template). F2 (consumer mask + native
  top-k) needs replacing the AOT mcoplib top-k (out of pure-Triton scope);
  F3 (all 5 roles in one kernel) is not legal — the 4 mask and 5 top-k calls
  belong to different layers/tensors.
- **Gate 1 / e2e bound**: whole in-scope chain 2.52% of 21.98 ms TPOT
  (absolute ceiling); F1 absolute upper bound 1.20%; realistic F1 saving
  0.84% (fused prototype 80.8 µs at 8K vs 264.4 µs deployed). PASS against
  the current 0.5% bar; the legacy 1% line is met only by the absolute bound,
  recorded as risk. Stop rule: if the fused 8K graph time exceeds ~155 µs,
  the direction falls below 0.5% and stops.
- **Implementation (written, compile-checked; GPU4 validation pending)**: the
  1-kernel prototype is `src/fused_select_1k.py` — one program per row,
  length-bounded block max recomputed in each streaming pass (no keys scratch
  buffer, unlike the 2-kernel prototype's 30 MB `[rows, width/8]` array),
  4×256-bin `tl.histogram` + reverse-cumsum radix rounds, emission of ids and
  keep in the same kernel, `do_not_specialize(["WIDTH","SCORE_ROW","KEEP_ROW"])`
  so lens/width do not recompile, k≤2048. Checker
  `src/check_fused_select_1k.py` reuses the deployed torch reference and adds
  the S1 memory-growth sampling (allocation/reserved deltas over a 20-call
  loop; small shapes 1×512 / 4×8192 / 16×8192 first, then the production
  shapes). Both files pass `py_compile`; no GPU run has been made because the
  0.5.22 service is up for the coordinator's validation (TP8 holds all 8
  GPUs). The tree patch (default OFF `SGLANG_OPT_DSV4_FUSED_BLOCK_SELECT`,
  coverage/fallback, `_CAND_TOPK_STATS["fused"]` counter) is not written yet
  and will not touch `/root/metax_sglang` while the service is up.
- Details: `docs/fusion_gate01.md`, `runs/run_dev_gate0/fusion_gate01.txt`.

## 16. Evidence contract v2 (policy §7, 2026-12-11): adopted, tooling added

- **Freeze (§7.1)**: `scripts/gate3_freeze.py` (run on the host per window)
  writes `freeze.json` + `benchmark_help.txt`: sglang version string from the
  launch log, sha256 of the four patched tree files + `benchmark/serving.py` +
  `start_0522.sh` + `subreaper_exec.py` + the patch manifest, live server
  command (model/TP/EP/DP/cache/graph/DSpark), torch/mcoplib/MACA versions,
  OS/`mx-smi`. **The host has no `git`** — recorded as a deviation; source
  identity is the version string + per-file sha256 (`git_note` in the
  manifest). Known values for this host: sglang
  `0.5.22+detached.dc2f7dfc49.maca3.10.0.8.dsv41`, mcoplib
  `0.4.15+g28d5782.maca3.9.0.31.torch2.10`, start script sha256
  `383e5ee7...`, subreaper sha256 `aab6d454...`.
- **Normalized rows (§7.2)**: `scripts/gate3_record.py` reads the raw JSONs +
  `freeze.json` and writes `records.jsonl` with framework/commit, candidate,
  model, status, measurement_kind, hardware, workload (input p50/p95 from
  per-request details), SLA block, p50/mean/p99 metrics, spec_decode (mean
  accept length + `accept_length_source`), cache (prefix cache flag, hit
  rate), server/benchmark commands, artifacts; failed arms are appended.
- **Per-request records (§7.5)**: `scripts/gate3_bench.sh` now runs both
  groups with `--output-details --cache-report` (per-request input/output
  lens, ttfts, itls, errors, cached tokens) and `tee`s the full stdout to
  `<group>_<tag>.log`. The command line is echoed into the log for the
  benchmark_command field.
- **Post-timing proof (§7.4)**: added to the runbook — after the last timed
  round, repeat the activation trace/dispatch counter and store
  `post_trace_<arm>.json`; pre-arm proof (policy 12) remains.
- **Retrospective gaps** in the closed S2 recheck: no `--output-details`
  (per-request arrays absent), no post-timing trace, no single freeze
  manifest (versions/hashes were in launch logs and `docs/patches`). The S2
  verdict stands; future windows use the tools above.
- Compliance checklist written into `docs/gate3_request.md` §11.

## 17. Remote container outage (2026-12-11 ~12:18): all remote operations halted

- The test container at `10.140.158.130:49459` became unreachable around
  12:18 (ping and TCP 49459 fail). Port 49300 (the 0.5.21 service) is still
  open and is out of bounds — nobody touches it.
- **This session's status**: the last remote action was a read-only freeze
  metadata check before the outage; no service start/stop, no signal, no
  remote tree change and no container restart was attempted. No ssh retry
  loop is running from this session. All remote work is paused until the
  coordinator confirms recovery.
- **Blocked**: the GPU4 small-scale validation of `src/fused_select_1k.py`
  (correctness + memory sampling) and any further Gate 3 preparation.
- **Local artifacts intact**: `src/fused_select_1k.py`,
  `src/check_fused_select_1k.py`, `scripts/gate3_freeze.py`,
  `scripts/gate3_record.py`, the Gate 0/1 analysis, and the locally pulled
  S2/A/A JSONs (`runs/gate3b/`) with `records`-style evidence summaries.
  The S2 negative verdict and candidate_032 remain valid.
- **Remote-only artifacts at risk** if the container is rebuilt: the
  profiler traces under `/tmp/gate3b_s2_profile/` and the remote task
  workspace copies of `runs/gate3b/`. The S2 verdict does not depend on
  them (raw bench JSONs and the parsed activation summaries are local).
- **Resume condition**: coordinator confirms the container is back on the
  new port **49152** (49459 deprecated). First action on resume: read-only
  `ACTION=status` (pidfile = supervisor per §14; service PID via
  `pgrep -f 'python -m sglang.launch_server'`), port/GPU checks, and no bench
  until a window is announced.
- The stale background ssh sessions that had started the (long closed)
  A/A-1, S2 and A/A-2 arms exited 255 during the outage — expected connection
  drops of completed arms' shells, not live service actions. No retry was
  made; all three arms had already been stopped before the outage.

**Update 2026-12-11 12:35 — new container, new port**: the old container was
restarted; the new SSH endpoint is `root@10.140.158.130 -p 49152` (same key).
The new rootfs is temporary: `/root/metax_sglang`, `/root/kda-tasks` and
`start_0522.sh` are **gone**; 0 zombies, all 8 GPUs present, `/mx-data` models
present. The coordinator is redeploying `/root/metax_sglang` from the local
`release/v0.5.22` worktree, rebuilding the start script and then the
baseline. All sessions stay paused: no use of 49459, no touching 49300, no
self-deployment or service start until the coordinator sends **go**. This
session made no connection to 49152.

- **Evidence impact**: remote-only artifacts are lost with the rootfs — the
  `/tmp/gate3b_s2_profile/` profiler traces and the remote
  `/root/kda-tasks/.../runs/gate3b/` copy. Locally we still have the pulled
  raw bench JSONs (`runs/gate3b/8k_{aa1,s2,aa2}_w{1,2,3}.json`), the parsed
  activation summaries (`activation_s2.json`, `activation_aa2.json`), the
  verdict files and all docs; the S2 negative verdict does not depend on the
  lost traces, but the raw traces themselves are not recoverable.
- **At go, before any window**: verify the redeployed tree against
  `docs/patches/0001-hashes.txt` (or re-apply
  `docs/patches/0001-dsv4-jit-candidate-topk.patch`); record the new
  `start_0522.sh` sha256 and confirm the subreaper supervisor
  (`/root/kda-tasks/tools/subreaper_exec.py`) was re-provisioned — the §14
  lifecycle assumes it; confirm both candidate flags default OFF; then
  read-only `ACTION=status` + port/GPU checks. Only after that, on GPU4, run
  the fused-select 1-kernel correctness + memory validation (still no
  service change without a window).

## 18. Host OOM hard rule (policy §8, 2026-12-11): adopted; script audit clean

- **Rule**: no `numactl --membind=<single node>` for the service or bench;
  CPU `taskset` affinity is allowed but never combined with single-node
  membind. Before the service starts record `numactl --hardware`,
  `/sys/fs/cgroup/memory.max`, `free -g`, `/proc/pressure/memory`,
  `numastat -m`, uptime/PID 1 and the dmesg OOM tail. During an arm monitor
  `numastat -m` and `numastat -p <service_pid>`; a node free ratio below 10%
  stops adding load; dmesg OOM signs stop the arm and are reported. After a
  host OOM audit the container (uptime/PID 1), the 0.5.21 service (read-only;
  do not touch port 49300), zombies/GPU/port/tree before any restart.
- **Audit of this task's scripts**: `grep -rn "numactl|membind|numastat"
  scripts/ src/ task.yaml docs/` finds no memory binding in executable
  scripts. The only affinity use is `taskset -c 144-159` on GPU4
  (`window_matrix.sh`, `run_remote.sh`, `run_remote_wait.sh`,
  `stopwindow.sh`, `remote_kda.sh`) — CPU affinity, explicitly allowed.
- **Tooling**: `scripts/gate3_freeze.py --phase pre` now records a
  `host_memory` block (numactl --hardware, cgroup memory.max, free -g,
  /proc/pressure/memory, numastat -m, uptime, PID 1, dmesg OOM tail) to
  `freeze_pre.json`; the post phase still writes `freeze.json`. New
  `scripts/gate3_numastat.py` samples `numastat -m` / `numastat -p <service
  pid>` during arms, computes per-node free headroom, writes JSONL and exits
  STOP (code 2) when any node is below 10%.
- **Runbook**: `docs/gate3_request.md` §8 and `task.yaml`
  (`host_memory_safety`) updated. Still paused: no connection to 49152, no
  remote operations, waiting for the coordinator's **go**.

## 19. Environment restored on 49152; mhcplain window active (2026-12-11 16:15)

- The new container (`root@10.140.158.130 -p 49152`) has the 0.5.22 baseline
  restored and healthy (16:15). `49459` is deprecated; all local scripts
  (`remote_kda.sh`, `stopwindow.sh`, `fetch_trace.sh`, `run_remote.sh`,
  `run_remote_wait.sh`, `window_matrix.sh`), `task.yaml` (`host_port: 49152`)
  and `docs/kda_experience.md` were updated to the new port.
- The current window belongs to **mhcplain** (A/A-1 -> E -> A/A-2) and the
  service occupies all 8 GPUs. This session stays CPU-only for the duration:
  no service start, no GPU work, no remote interference. qknorm runs run_005
  after this window closes.
- **Pending after the window** (in order): re-sync the local workspace to
  `/root/kda-tasks/indexer-mask-topk-c550` on the new container (the old
  rootfs was temporary and lost it); verify the redeployed tree against
  `docs/patches/0001-hashes.txt` or re-apply
  `docs/patches/0001-dsv4-jit-candidate-topk.patch`; confirm the subreaper
  supervisor is re-provisioned; record the new `start_0522.sh` sha256; then,
  with the service stopped and GPU4 free, run
  `src/check_fused_select_1k.py` (correctness + memory growth) before any
  graph timing or tree patch.
- 2026-12-11 port audit: full-workspace `grep 49459` — every operational
  reference now uses **49152**: the six ssh scripts
  (`remote_kda.sh`, `stopwindow.sh`, `fetch_trace.sh`, `run_remote.sh`,
  `run_remote_wait.sh`, `window_matrix.sh`), `AGENT_TASK.md`, `task.yaml`
  (`host_port: 49152`), `docs/kda_experience.md`; this task has no
  `remote_graph.sh`. Only the historical outage narrative in §17 keeps the
  old port as a factual record; no script or runbook invokes it.

- 2026-12-11 **HANDOVER_DONE**: `docs/handover.md` and `docs/process.md` written for KDA-Pilot (identity/resume id, current 49152 state, completed conclusions incl. S2 negative and S1 crash, next-step commands, hashes/evidence, risks/prohibitions, timeline of decisions/commands/failures). No new experiments and no service action from this session; the mhcplain window owns the service and will stop/revert it.
