# Process log — Claude KDA session, 2026-12-10 → 2026-12-11

Companion to `handover.md`. This is the chronological decision/command/result
record for the session, including failures and corrections. Times are
Asia/Shanghai and are taken from STATUS timestamps, logs, or the session
transcript; approximate costs are marked "~". The session covered four tasks:
`router-fuse-v2-c550` (primary), `skip-chunk-tail-c550`, `kda-router2`,
`decode-attn-c550`.

## 1. Timeline overview

| time | task | key action | outcome |
|---|---|---|---|
| 12-10 ~14:00–19:15 | router-fuse-v2 (GPU3) | KDA loop on fused pre-MoE chain; Triton candidate; C++ escalation | candidate_000 1.4347× weighted, 35/35; REVISE under old util rule; candidate_001 REJECT |
| 12-10 ~19:35–20:10 | skip-chunk-tail (GPU3) | source/trace analysis; verify parent feature | Gate 0 blocker: `enable_decoder_swa_bounded_replay=False`; closed |
| 12-10 ~22:00–22:30 | kda-router2 (GPU3) | trace >1% selection; mcoplib provenance; Gate 1 A/B | negative: deployed already official at copy bandwidth |
| 12-10 ~22:30–22:45 | decode-attn (GPU3) | McFlashInfer xcore1500 feasibility Gate 0 | REJECT source replacement; patterns-only |
| 12-10 23:05–23:30 | policy | new acceptance (util floor relaxed, e2e ≥0.5%) | two conditional Gate 3 requests prepared |
| 12-11 10:30 | policy 12 | activation/coverage rule (m=8368) | task.yaml/STATUS/Gate 3 requests updated |
| 12-11 ~11:00 | docs | `kda_experience.md` updated (now 625 lines) | report complete |
| 12-11 11:30 | lifecycle | subreaper supervisor; pidfile=supervisor | pre-arm checks updated |
| 12-11 12:18 | incident | 49459 container lost (ping/TCP fail); 49300 untouched | all remote work stopped |
| 12-11 16:15 | recovery | new container 49152; 0.5.22 baseline healthy | wait for go/windows; port refs updated |
| 12-11 (handover) | all | write handover/process; no new experiments | HANDOVER_DONE |

## 2. router-fuse-v2-c550 (2026-12-10, ~14:00–19:15)

### 2.1 Decisions

- Treat the deployed chain (`_router_triton_kernel` → align → stage-1
  `per_token_quant_int8`) as the baseline; optimize operator-level
  kernel-vs-kernel, not e2e, because the task's binding rule at the time was
  the 70% util floor and a ≥5% operator win.
- Candidate_000: two-launch Triton fusion (router body with one exact tuple
  reduction; one launch running align concurrently with one quant row per
  program). Guard: `n_experts==384`, topk≤8, sqrtsoftplus/log1p, no packed/
  shared-fused experts, M≤64, numel≤384; prefill/uncovered → deployed chain.
- Escalate to C++/cucc only after the Triton candidate's util was known to
  miss the floor; do not patch vendor binaries.

### 2.2 Commands and results

- KDA formal runs (remote GPU3, `remote_stage_inner.sh`):
  `kda.py run --stage build|validate|benchmark --device 3 --log-dir
  runs/run_001/... --expect-json ... --artifact ... --check-benchmark
  --window-floor-ms 2.0 --formal`.
  - build attempt 3: PASS, `candidate_000 two_launch_router_plus_align_quant_v2`,
    source `bb673b6d…9ae8`, binary `8b5f4941…4a6`.
  - validate attempt 3: PASS, `correctness.json` pass=True, 35/35 cases,
    hash-chained.
  - benchmark attempt 2: PASS, `benchmark_check.passed=true`, weighted
    **1.4347×**, all 31 shapes valid.
- In-process ABBA + CUDA-graph replay for device timing; launch floors
  1.92–2.24 µs; windows ≥2 ms; A/A ≤0.60%.
- C++ escalation: cucc standalone build
  (`$CUCC_PATH/bin/cucc --maca-path=$MACA_PATH -O3 -std=c++17 -shared -fPIC
  src/cpp/raq.cu -lmcruntime -o build/raq.so`); formal `run_002` build/validate
  exit 0, benchmark exit 7 (BELOW TARGET): 0.974–1.628×, M=1/2 below the 1.03×
  rule, util 13.6–14.9%.

### 2.3 Failures/corrections in this task

1. **PYTHONPATH / `_hicache_ops` circular import** (~20 min): the documented
   PYTHONPATH did not include the in-place AOT extension; first probe died
   with `ImportError: cannot import name '_hicache_ops' from partially
   initialized module 'sgl_kernel'`. Fix: prepend
   `/root/metax_sglang/python/sglang/kernels/aot/build/lib.linux-x86_64-cpython-310`.
   Evidence `runs/run_dev_probe_v2.log`.
2. **MACA teardown abort after evidence** (~15 min + hung process): validate
   printed `CORRECTNESS PASS` and wrote `correctness.json`, then
   `terminate called after throwing an instance of 'MxcException' what():
   DestroyQueue failed.` (exit 134); `set -euo pipefail` failed the stage; a
   PID spun at 187% CPU (killed after ~10 min). Fix: tolerate a complete
   passing JSON and otherwise exit non-zero. Evidence
   `runs/run_001/validate/stderr.log`.
3. **Benchmark JSON schema undiscoverable** (~15 min): fields such as
   `samples/baseline_samples`, `min_ms/max_ms`, `aa_threshold_pct`,
   `burst_candidate_min/burst_baseline_min`, raw `window_ms`, clock fields
   were only in `/root/kda/scripts/benchmark_evidence.py`.
4. **`candidate.txt` stale identity**: build.sh default wrote
   `candidate_000 mask_exact_v1` (leftover from another task); the formal
   manifest carried the wrong variant until fixed and rebuilt (attempt 3).
5. **TASKSET mismatch**: task book 128-143 vs script default 144-159.
6. **C++ arithmetic differences**: cucc cannot select Triton's
   `llvm.mxc.sqrt.f32`; `roundf(x*inv)` mis-rounds ties. Fixes:
   `copysignf(floorf(fabsf(v)+0.5f),v)` for quant (bit-exact); sqrt ≤1 ulp
   (weights margin 2.6e-8, documented). `__shfl_xor_sync` is 32-lane scoped on
   a 64-thread wave — required a hybrid half-wave+shared combine.

## 3. skip-chunk-tail-c550 (2026-12-10, ~19:35–20:10)

- Read `AGENT_TASK.md`/`task.yaml`; decoded the skip predicate
  (`deepseek_v4_backend.py:2229`) and tail layout
  (`late_layer_tail_layout`), incl. the `SWA_WINDOW=128` floor and the
  final-chunk self-containment argument.
- Pulled/analyzed the production EXTEND trace
  (`scripts/analyze_trace.py` → `docs/gate0/trace_extend_tp0.json`); wrote
  `docs/gate0.md` with the correctness invariant and affected kernels.
- Verified the parent feature: `enable_decoder_swa_bounded_replay` is False in
  the resolved `server_args` of all five old launch logs
  (`launch.0522-final2/cand2/off/cand/49459`), the CLI default is False, and
  no code/env auto-enables it. The skip env is inert.
- Outcome: Gate 0 blocker recorded in `STATUS.md`; task stopped per the scope
  rule. A prepared Gate 1 harness (`src/bench_moe_skip.py`) failed on the
  runtime context (`config namespace 'exec' not published`) and was not
  evidence.

## 4. kda-router2 (2026-12-10, ~22:00–22:30)

- Built `scripts/analyze_moe_nongemm.py` (Kineto attribution by `step[...]`
  spans, GPU-busy normalisation, family regexes, grid/duration modes).
- Result at `EXTEND bs=14 toks=2539` (432.1 ms GPU-busy): only
  `moe_sum_reduce` >1% (**1.17%**, 5,042.9 µs, 38 calls × 132.7 µs, grid
  10×2539). `topk` 3.34% is the indexer; `quant` 2.19% includes all W8A8
  linears (MoE parts isolated by grid 2539/1905).
- Provenance: trace signature `moe_sum_reduce_kernel<1,6>` matches mcoplib
  0.4.15 `op/sglang/csrc/moe/moe_sum_reduce.cu` (WPB=1, TOPK=6, 128-bit
  `BF16Vec8`, 64-lane warp); host dispatch grid.x=10 = trace grid.
- Gate 1: standalone cucc build `src/sum_reduce_variants.cu` (official live
  kernel WPB=1/4/8 + dead 32-lane VEC16 variant); `bench_sum_reduce.py` with
  bit-exact checks and torch copy baseline.
  - M=16384: 0.8189 ms, **1434 GB/s** (copy 1429); M=2539: 0.1357 ms,
    **1341 GB/s** (copy 1329); M=176: 662 vs 640; M=128: 576 vs 525.
  - v0 packed-warp ≤+1.0%; v1 32-lane **0.138–0.150×** at large M, 0.389× at
    176, 0.700× at 128; all bit-exact.
- Failure: calling deployed `fused_experts_impl` outside the service failed
  with `ValueError: config namespace 'exec' not published`
  (`runs/gate1_moe/run.log`); no GPU kernel ran. The runner was not used for
  the final Gate 1 (the mctlassEx path was measured via the official op).
- Outcome: negative, no candidate; docs written; coordination doc updated.

## 5. decode-attn McFlashInfer feasibility (2026-12-10, ~22:30–22:45)

- Read `mla_kernels_xcore1500.cuh`, `prefill_kernels_xcore1500.cuh`,
  `mla_utils_{base,128b,64b}.cuh`, `scheduler.cuh`, `mla.cuh`,
  `mla_params.cuh`.
- Relationship checks: deployed `flash_mla` 1.0.1 sha256 `8047a62d…`,
  85,680,728 B, sparse symbols/Arch1000/1500/1600; installed `flashinfer`
  0.2.6+metax is the McFlashInfer-lineage package; local checkout vs installed
  headers hash-differ (`f83cad78…` vs `79549b5e…` etc.).
- Arch probes: kernel writes `__MACA_ARCH__`; default **1004**; xcore1000
  image runs (1000); **xcore1500 fails to load**
  (`ErrorNoBinaryForGpu`); multi-arch picks 1000; smem 64 KiB → NUM_STAGES=1.
- Primitive probes: LDS_TRANS compile error (target feature xcore1500+);
  LDGBSM b128 compiles/runs on 1004/1000 (semantics unvalidated); swizzle
  usable; multistage not selectable.
- Sparse coverage: McFlashInfer MLA is dense paged MLA; no sparse/topk/sink.
- Outcome: reject source replacement; pattern review added to
  `mctlass-proposal.md`; Gate 0 doc `docs/gate0-mcflashinfer.md`.

## 6. Gate 3 policy timeline and our document updates

- 12-10 23:05/23:12/23:15: util floor relaxed; e2e ≥0.5% above A/A; 90-min
  no-gain rule; multi-switch ablation. We prepared two conditional Gate 3
  requests (router-fuse candidate_000; decode-attn candidate_008) with env,
  matrix, expected Δ, rollback.
- 12-11 10:30 policy 12: activation plan + coverage table; server-side
  `#new-token` (GSP 8K request 8192 → 8368); per-arm activation proof.
  We added `deployment_activation` to both task.yaml files and §5 coverage
  tables to both Gate 3 requests.
- 12-11 ~11:00: `docs/kda_experience.md` updated (625 lines; 18 cases, Wiki
  review, mcoplib/McFlashInfer experience, suggestions).
- 12-11 11:30: subreaper supervisor (`SGLANG_USE_SUBREAPER=1`; pidfile =
  supervisor; service child via `pgrep -f 'python -m sglang.launch_server'`;
  ~19 zombies/stop without supervisor; never kill Z/restart container).
  Pre-arm checks updated.
- 12-11 12:18: 49459 container lost; all remote work stopped; 49300 untouched;
  no retries.
- 12-11 16:15: 49152 baseline healthy; port references updated
  (scripts/task.yaml/docs, 0 residual old port in our dirs); no remote ops.
- 12-11: policy §7 evidence contract (freeze manifest, normalized rows,
  per-request records, OFF-ON-OFF, post-timing dispatch proof) and §8
  NUMA/OOM hygiene added to both Gate 3 requests; local scripts audited (no
  `numactl`/`membind`).

## 7. Failure/correction index (quick reference)

| # | command/situation | symptom | cost | fix / evidence |
|---|---|---|---|---|
| 1 | first probe import | `_hicache_ops` circular import | ~20 min | prepend AOT build path; `runs/run_dev_probe_v2.log` |
| 2 | formal validate | `MxcException: DestroyQueue failed` after evidence; exit 134; hung PID | ~15 min | tolerate complete passing JSON; `runs/run_001/validate/stderr.log` |
| 3 | `--check-benchmark` | schema fields unknown | ~15 min | read `/root/kda/scripts/benchmark_evidence.py` |
| 4 | build.sh default | `candidate.txt` stale `mask_exact_v1` | rebuild | fix label, rebuild attempt 3 |
| 5 | taskset | task 128-143 vs script 144-159 | small | override |
| 6 | cucc math | sqrt 1-ulp; `roundf` tie mis-round | ~40 min | accept ≤1 ulp; `copysignf(floorf(abs+0.5))`; `/tmp` probes |
| 7 | shuffle | 64-thread wave but `__shfl_xor_sync` only 32 lanes | ~30 min | hybrid half-wave + shared combine |
| 8 | skip verification | parent flag False in all launch logs | task closed | Gate 0 blocker; `skip-chunk-tail-c550/STATUS.md` |
| 9 | `bench_moe_skip.py` | `config namespace 'exec' not published` | ~10 min | not used; `kda-router2/runs/gate1_moe/run.log` |
| 10 | 32-lane sum-reduce variant | 0.138–0.150× | avoided regression | measured A/B; `runs/gate1/sum_reduce_ab.json` |
| 11 | McFlashInfer xcore1500 | image cannot load on xcore1004 | avoided port | arch probe; `runs/mcflashinfer_gate0/arch_xcore1500.log` |
| 12 | LDS_TRANS | target feature xcore1500+ | avoided design | `trans_*.log` |
| 13 | m=8368 | guard missed server chunk | one arm invalid | policy 12 coverage table |
| 14 | benchmark length | 8192 request = 8368 server tokens | shape rework | server `#new-token` source |
| 15 | host OOM | container loss/restart | window reset | §8; no membind; audit order |
| 16 | 49459 outage | ping/TCP fail; 49300 alive | pause | no retries; wait for go; 49152 |
| 17 | port update | scripts hardcoded 49459 | fixed | 49152 across our dirs |
| 18 | context compaction | lost detail | ~20–30 min | re-read; docs/STATUS evidence |

## 8. Reproducible steps (new container)

Environment used for all remote runs:

```bash
export PATH=/opt/conda/bin:$PATH
export MACA_PATH=/opt/maca-3.10.0
export CUCC_PATH=/opt/maca-3.10.0/tools/cu-bridge
export CPATH=/opt/maca-3.10.0/tools/cu-bridge/include
export LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib
export PYTHONPATH=/root/metax_sglang/python/sglang/kernels/aot/build/lib.linux-x86_64-cpython-310:/root/metax_sglang/python/sglang/kernels/aot/python:/root/metax_sglang/python:$PWD
export CUDA_VISIBLE_DEVICES=3
```

- GPU idle gate (every run):
  `mx-smi | grep -E '^\| 3  '` must show `0%`, process table no GPU-3 row.
- KDA formal (router-fuse):
  `bash scripts/remote_stage_inner.sh build run_001` then validate/benchmark;
  the inner script calls `kda.py run --stage ... --device 3 --log-dir ...
  --expect-json ... --artifact ... --check-benchmark --window-floor-ms 2.0
  --formal`.
- kda-router2 Gate 1: `cucc --maca-path=$MACA_PATH -O3 -std=c++17 -shared
  -fPIC src/sum_reduce_variants.cu -lmcruntime -o runs/gate1/sum_reduce_variants.so`;
  `python3 src/bench_sum_reduce.py --lib ... --out runs/gate1/sum_reduce_ab.json`.
- McFlashInfer probes: `cucc --maca-path=$MACA_PATH -O2 [--offload-arch=xcore1000|xcore1500]
  src/arch_probe.cu -lmcruntime -o ...` and run; same for
  `primitive_probe.cu`/`primitive_probe_bsm.cu`; logs in
  `runs/mcflashinfer_gate0/`.
- Gate 3 pre-arm checks: `ACTION=status`, `pgrep -f 'python -m sglang.launch_server'`,
  `/proc/<svc>/environ|maps`, `#new-token` from the latest launch log,
  `numactl --hardware`, cgroup memory.max, `free -g`, `/proc/pressure/memory`,
  `numastat -m/-p`, `mx-smi --show-process`.

## 9. Where time went (approximate)

- router-fuse: harness authoring 60–90 min; formal iterations + errors ~60 min;
  measurement/analysis ~60 min; C++ escalation ~45 min; docs/report ~45 min.
- skip: ~35 min (source/trace/Gate 0/verification).
- kda-router2: ~30 min (trace, provenance, cucc A/B, docs).
- decode-attn McFlashInfer: ~25 min (source/arch probes/Gate 0/proposal).
- Gate 3 policy prep, evidence contract, NUMA/zombie rules, reports: ~2.5 h.
- Outage/waits: ~4 h (12:18–16:15) with no remote work.

## 10. Lessons for KDA-Pilot

1. Verify the parent feature in the *resolved* server args before any
   optimization work (skip-chunk-tail).
2. Provenance first: trace signature ↔ source template ↔ fatbin/sha256; the
   deployed kernel may already be the official one (kda-router2).
3. Roofline with a same-size copy baseline; a "1% operator" may already be at
   the bandwidth limit.
4. Arch/compiler probes are cheap and decisive (xcore1004 vs 1500; LDS_TRANS
   target feature).
5. e2e is dominated by cache/JIT/acceptance regimes: use policy 12, §7.9,
   §7.10, paired same-seed/token-identical, OFF-ON-OFF, and the evidence
   contract before judging any candidate.
6. Service/window discipline: never start/stop; audit zombies/subreaper/NUMA
   before and after; container rootfs is temporary; old-container data is not
   transferable.
