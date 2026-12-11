# STATUS — prefill-sparse-attn-c550

**HANDOVER_DONE (2026-12-11 17:48):** work handed to KDA-Pilot;
`docs/handover.md` and `docs/process.md` written; no new experiment; the
0.5.22 service was not touched.

## 部署激活与 shape 覆盖（policy 12，2026-12-11 10:30 立即生效）

触发案例：qknorm candidate_005 的 guard 只覆盖 {4096, 8192, 16384}，GSP
服务端实测首个 prefill chunk 是 **8368** token，候选从未激活，整臂指标无效
（报告 §12.15）。本任务从下一个 Gate 3 起执行（候选已由 JIT consume 更新为
P0c AOT publish；`SGLANG_OPT_DSV4_CAND_TOPK_JIT` 因 S1 崩溃禁用、两臂均 OFF）：

- **启用方式**：`SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK=1`（默认 OFF；patch
  常驻但休眠；回滚 unset/`=0` 或 `git apply -R patches/p0c_aot_publish.patch`）。
- **激活证明**：`_AOT_PUBLISH_STATS {fast,fallback,guard_fail}` 计数
  （可选 `SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK_LOG=1` 退出时打印）+ 唯一 trace
  marker `sgl_kernel::fast_topk`/`topk_kernel`；baseline 必须 `fast=0`，
  candidate `fast>0` 且 `fallback=guard_fail=0`。部署 shape 每个 publish
  tile 一次（≤14/step）。
- **实测 serving shape 来源**：服务端 launch log `#new-token` 分布 + 生产
  trace；benchmark 8192 请求实际 m=8368（+176，约 2.1%）；publish block
  budget = `min(2048, ceil(m/8))`（m=8368 → 1048；128K → 2048）。
- **覆盖表**：`docs/gate3_request_p0c.md` §4（GSP 8368 与 long 128K）。guard
  是范围规则（`block_size==8`、`width%8==0`、contiguous、`lens.numel()==rows`、
  budget≤2048、AOT op 存在），不是 fixed allowlist。
- **未覆盖回退**：`block_size!=8`、奇数宽、非连续、budget>2048、AOT op 缺失
  → torch publish 循环（`fallback`/`guard_fail`）；部署 shape 预期零回退。
- **Gate 3 每臂前置**：env OFF/ON、`#new-token` 采样、trace marker 计数、
  GPU 干净、僵尸/pidfile 状态。激活检查的
  `/proc/<pid>/environ|maps` **必须用服务子进程 PID**（
  `pgrep -f 'python -m sglang.launch_server'`），不是 pidfile 里的
  supervisor PID（见下）。未激活的臂立即 stop、修 guard，**不得用该臂指标
  判定**。

## Phase 2 re-scope (2026-12-10 20:45, main control)

Phase 1 (Gate 0) is **closed** and its provenance is preserved below. Effective
now this task owns the **prefill-side indexer selection/writeback** (consume
top-k, publish block selection, `write_prefill`); the decode-side mask/selection
remains with `kda-idxmask`. Authority: `docs/nv_topk_prefill_findings.md`
(copied into this task dir; identical to the main-control brief). Priorities:
**P0** open `SGLANG_OPT_DSV4_CAND_TOPK_JIT` and run the prefill-consume
full-shape A/B (the 56-call, `[~180, 8384]`, k=512 hotspot: 29.0 ms CPU +
13.6 ms GPU) → **P0b** tile-level `amax8_varlen` + `topk_transform_ragged_v2`
for publish → **P2** `write_prefill` fusion → research items (LiteTopK Gate 0
only). Constraints unchanged: single-instance (no PD/CP/DCP/disaggregation/
mooncake; the withdrawn compressed-KV-reuse feature stays out of scope),
service stays stopped (never start/stop/signal), GPU7 only with an `mx-smi`
free-check before every run, `taskset -c 192-207`, runs under `run_NNN`.
Phase 2 results will be appended to this file; Gate 0 content below is not
rewritten.

### Phase 2 progress

- **Remote recovered on 49152 — mhcplain window active, CPU-only (2026-12-11
  16:15).** The new container's 0.5.22 baseline is restored and healthy;
  **49459 is deprecated, use 49152**. The mhcplain window (A/A-1 → E → A/A-2)
  occupies all 8 GPUs; other sessions do CPU-side work only: **no service
  start/stop, no GPU/bench, no mx-smi stress; 49300 remains untouchable**.
  This task's GPU7 validation and remote sync stay deferred until the window
  closes. History: old 49459 (now deprecated, use 49152) restarted with a
  temporary rootfs that lost
  `/root/metax_sglang`, `/root/kda-tasks` and `start_0522.sh`; 0 zombies,
  8 GPUs, `/mx-data` model present; coordinator redeployed from local
  `release/v0.5.22`. Consequences: the Gate 3 freeze manifest must be
  re-taken (policy §7: restart = new experiment; old JSON/ratios cannot be
  merged); after the window re-check the rebuilt entry for
  `SGLANG_USE_SUBREAPER=1` and the Z/zombie handling. Local task dir is
  intact; `patches/p0c_aot_publish.patch` sha256 `35fe57c3…`,
  `git apply --check` passes on the local `release/v0.5.22` worktree.
- **Memory/NUMA hard rule (policy §8, 2026-12-11, immediate).** User report:
  host kernel OOM killer (~03:00) killed all processes; task
  `kezengxiang-muxi-dsv41-flash-w4a8-8card5-worker-0` bound memory to a
  single NUMA node and exhausted node2. Rules: **no
  `numactl --membind=<single node>`** for service or bench; relax pod/cgroup
  single-node memory limits before TP8; before start record
  `numactl --hardware`, `/sys/fs/cgroup/memory.max`, `free -g`,
  `/proc/pressure/memory`; during run `numastat -m` and
  `numastat -p <server_pid>`, stop adding load when single-node headroom
  <~10%; on host OOM audit container/0.5.21 (read-only, never 49300)/zombies/
  GPU/tree before recovery, do not restart directly. Audit of this task: no
  `numactl`/`--membind` in our scripts; only `taskset -c 192-207` CPU
  affinity (allowed, not combined with membind). Gate 3 request §2b,
  analysis template §1d, analyzer memory check, experience §3.19.
- **Test evidence contract (policy §7, 2026-12-11, immediate).** Gate 3 / any
  e2e now requires: a frozen manifest (metax_sglang `release/v0.5.22` + git
  HEAD + `git status --porcelain`, patch manifest/sha256, `start_0522.sh`
  sha256, image/torch/MACA/mcoplib versions, model/tokenizer/quantization,
  TP/EP/DP, cache/graph/env, client version + prompt set/IDs/seed/warmup);
  one normalized result row per arm/round (hardware/workload/SLA p50/metrics/
  real spec-decode acceptance/server+benchmark commands/artifacts; failed arms
  kept); per-request records incl. failures/truncations; **OFF-ON-OFF
  alternating fresh starts**, ≥3 rounds/arm with median+spread and A/A band;
  and a **post-timing** candidate kernel dispatch/short-trace proof (pre-arm
  counters are not enough; fallback-only similarity proves nothing). P0c
  proof = `sgl_kernel::fast_topk`/`topk_kernel` + `_AOT_PUBLISH_STATS
  fast>0, fallback=guard_fail=0`. SLA fields are recorded, not a veto; pass
  remains ≥0.5% and above the paired band. Updated: `task.yaml`
  `evidence_contract`, `docs/gate3_request_p0c.md` §2a/§7,
  `docs/gate3_analysis_template.md`, `scripts/gate3_analyze.py`
  (`--allow-missing-evidence` for legacy inputs only), experience §3.17.
- **P0c AOT `fast_topk` publish — CPU-side implementation done (2026-12-11).**
  New candidate replaces the prefill **publish** block selection with
  `amax8_varlen` block maxima + the vendor AOT
  `torch.ops.sgl_kernel.fast_topk` (TopK=2048). Env
  `SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK=1` (default OFF); range guard + torch
  fallback; `_AOT_PUBLISH_STATS {fast,fallback,guard_fail}` and optional
  `..._LOG=1` atexit log. Code `src/phase2_p0c_aot_publish.py`; patch
  `patches/p0c_aot_publish.patch` (new module + `dense_blocks.py` call +
  `environ.py` EnvBool; `git apply --check` and `patch -p1 --dry-run` pass).
  P0c harness: short 8K 28.0×, long 128K 8.2×, 0 bad rows. **Scope: publish
  only; the 29.0 ms consume hotspot (k=512) is not addressed and the JIT
  consume path is banned after S1.** Gate 2/coverage table (GSP m=8368 and
  long 128K) and Gate 3 request: `docs/gate3_request_p0c.md`; implementation
  record `docs/phase2_p0c_impl.md`. GPU7 validation pending the end of the
  current service window (no GPU run now).
- **P0c GPU7 module-validation runner prepared (2026-12-11, CPU-only).**
  New `scripts/p0c_module_validate.py`: env-OFF no-op (False, counters
  frozen, buffer untouched), env-ON `fast` +1 with `fallback`/`guard_fail`
  +0 and module output bitwise equal to the raw AOT path on 8368/128K, plus
  `block_size!=8`/`budget>2048` guard fallback. `docs/phase2_p0c_impl.md` §5
  now includes the policy §8 memory preflight (numactl/cgroup/free/pressure;
  no membind) and the runner. Syntax-checked; execution waits for the
  mhcplain window to close and GPU7 to be free. No service/GPU action now.
- **Remote-port audit — use 49152, 49459 deprecated (2026-12-11, CPU-only).**
  `grep -rIn 49459` over this task dir: **no executable hardcoded string and
  no remote wrapper** (`scripts/remote_kda.sh` / `remote_graph.sh` do not exist
  here; they belong to qknorm/comm/router2). `task.yaml` `target.host_port`
  is already **49152**; the remaining `49459` strings in STATUS/docs are
  historical event labels explicitly marked old/deprecated, not connection
  targets. The served endpoint remains remote `127.0.0.1:30000`. No service,
  GPU or remote operation.
- **PID/zombie hygiene policy (2026-12-11, immediate).** Deployment entry
  `/root/metax_sglang_start_0522.sh` patched: start treats a `Z` pidfile as
  stale and removes it; status adds `== zombies ==` (currently **395**; PID 1
  is `sleep inf` and does not reap). Window rules: `ACTION=stop` before every
  `ACTION=start`; never `kill -0`/`kill` a `Z` pid; after a crash record the
  zombie delta via status → stop → start; KDA sessions must not restart the
  container. The source-tree `start_0522.sh` is a stale copy; use the root
  entry. Details: `e2e_activation_and_coverage.md` §5; Gate 3 precheck and
  analysis template updated; experience report §3.15.
- **Subreaper supervisor lifecycle change (2026-12-11 11:30, immediate).**
  The deployment entry now defaults `SGLANG_USE_SUBREAPER=1`: it forks/execs
  the service via `/root/kda-tasks/tools/subreaper_exec.py`
  (`PR_SET_CHILD_SUBREAPER`) which waitpid-reaps orphaned `sglang::schedul`;
  each stop leaked ~19 zombies before (one per TP rank). Unit test: no
  supervisor +1 zombie, supervisor +0, group TERM +0. **The pidfile now holds
  the supervisor PID, not the service**: `ACTION=status` `== pidfile ==` is
  the supervisor; the service child is
  `pgrep -f 'python -m sglang.launch_server'` (supervisor cmdline does not
  match); `ps --ppid <pidfile-pid>` shows the child. Activation checks
  (`/proc/<pid>/environ|maps`) must use the **service child PID**. If start
  fails on a supervisor exec/prctl error, fall back to
  `SGLANG_USE_SUBREAPER=0 ACTION=start /root/metax_sglang_start_0522.sh` and
  record the fallback in `gate3_result.md`. The coordinator is running a
  start/stop validation now: no service/GPU action from this task; task.yaml
  `pid_zombie_policy.subreaper`, the P0c Gate 3 request and the analysis
  template are updated; experience report §3.16. Details:
  `e2e_activation_and_coverage.md` §5.1a.
- **Experience report updated (2026-12-11, `docs/kda_experience.md`, 536
  lines, CPU-only).** Sections: KDA effective/ineffective practices (commands,
  symptoms, cost, paths); 19 concrete shortcomings (m=8368 activation,
  request-vs-server token drift, index_topk 512/640, Gate-0 harness gap,
  DECODE/EXTEND trace naming, remote env, P0c bandwidth bug, tie boundary,
  wall outlier, JIT/AOT name collision, compaction misinformation,
  service-access/cross-session, prefix-cache/warmup, zombie pidfile/PID 1,
  subreaper supervisor/pidfile semantics, OFF-ON-OFF/post-timing dispatch
  evidence contract, 49459 outage/remote pause, host OOM/single-NUMA membind;
  curl/service-VMM explicitly not observed); MetaX-KernelWiki review with
  page/query cases; mcoplib-0.4.15 and McFlashInfer 0.2.6 experience; KDA
  product/process suggestions; evidence index.
- **S2 retest window open (2026-12-11, `kda-idxmask` executes A/A-1 → S2 →
  A/A-2, warm 8K GSP).** Standby continues: no GPU jobs, no service
  start/stop/signal; remote sync and `mx-smi` checks deferred until the
  window closes. The bracketed A/A-1 / candidate / A/A-2 structure and the
  warm 8K GSP precondition are the same noise-band protocol the P0 Gate 3
  analysis template (`docs/gate3_analysis_template.md`) requires; when our
  window runs, the baseline A/A rounds bracket the candidate and the 8K GSP
  is warmed before measurement.
- **Second Gate 3 window open (2026-12-11 01:41, `kda-idxmask` runs the
  0.5.22 start/stop and bench).** Standby continues: no GPU jobs, no service
  start/stop/signal. Window-2 e2e lessons recorded in
  `docs/gate3_analysis_template.md` §1a and `docs/gate3_request_p0.md`:
  (1) the shape guard must cover the **GSP actual chunk m=8368**, not 8192
  (consume width `ceil(m/8)*8 = 8384`; trace rows 176–188, widths
  8368/8384); (2) **token trajectory / speculative acceptance length can
  fake throughput** — baseline and candidate must be paired same seed and
  token-identical (or `output_len=1`); unequal trajectories invalidate the
  e2e delta regardless of its size. Remote sync and `mx-smi` checks remain
  deferred until the window closes.
- **Gate 3 window open (2026-12-10 23:32, coordinator; `kda-qknorm` runs the
  0.5.22 start/stop and bench).** This task is on **standby**: no GPU jobs,
  no service start/stop/signal. CPU-only prep done:
  `docs/gate3_analysis_template.md` and `scripts/gate3_analyze.py` (per-arm
  medians, A/A noise band, ≥0.5% rule, decode-TPOT guard, PASS/FAIL JSON).
  Remote sync and `mx-smi` checks are deferred until the window closes.
- **Gate 3 request (P0 consume JIT) — WITHDRAWN 2026-12-11: S1 crash;
  `SGLANG_OPT_DSV4_CAND_TOPK_JIT` banned; superseded by
  `docs/gate3_request_p0c.md`.** Historical detail (acceptance updated
  2026-12-10 23:05–23:15): `docs/gate3_request_p0.md`: candidate is the
  single env switch
  `SGLANG_OPT_DSV4_CAND_TOPK_JIT=1`; baseline is the deployed
  `start_0522.sh` as-is with all candidate envs OFF; same script both arms;
  A/A noise band + baseline ≥3 rounds + candidate ≥3 rounds, single-switch
  ablation; workload 8K c15 (2,539 tok) + ~15,360-token long prefill + decode
  TPOT regression guard; e2e success ≥0.5% outside the A/A band; model QA
  (≥100 prompts + GSM8K + logprob) required; rollback = unset the env and
  relaunch the original script (no code/binary/model change). Roofline ≥70%
  is no longer a standalone veto (operator 2.57× wall / 4.13× CPU / 5.83×
  GPU). `candidates.jsonl`: `candidate_p0_consume_jit = GATE3_REQUESTED`.
  P0b/P0c/P2 are code changes or fallback-only, expected <0.5% e2e; they are
  recorded as deferred, not submitted. Service not started/stopped/signalled.
- **P0 (consume A/B) — PASS (2026-12-10).** `SGLANG_OPT_DSV4_CAND_TOPK_JIT=1`
  takes `_topk_among_blocks_jit` (gather + `topk_transform_paged_v2` + remap).
  Full 0.5.22 trace shape set: 60 calls `[rows 176–188, width 8368/8384]`,
  k=512. Correctness 60/60 set-equal (0 bad rows), edge 10/10 (1×8…181×8384),
  NaN 3/3; `_CAND_TOPK_STATS` 300/300 `among_jit` with no fallback. 60-call
  pass: **47.84 → 18.08 ms wall (2.65×)**, CPU self 4.15–4.29×, GPU 5.85×;
  per-call CPU 880→373 µs, GPU 858→350 µs. No small-shape regression; default
  dispatch condition: block_size==8, n*8≤16384, k≤2048, contiguous (satisfied
  by `candidate_topk_blocks=2048`, k=512). **0.5.21-equivalent 56-call subset**
  (width 8384): 43.27→16.86 ms (**2.57×**; a second run's JIT wall median
  21.01 gives a conservative 2.08×), CPU 4.11–4.13×, GPU 5.83×, 280/280
  `among_jit`, 56/56 equal. Special patterns A5/B5/D.2 verified: 128-bit
  LLIR (`<4 x float>`, `<2 x i64>`), vendor v2 radix histogram/cumsum,
  explicit -1/-inf tail. Record: `docs/phase2_p0.md` §4.1/§5.1; evidence:
  `runs/run_dev_probe/p0_consume_ab*.json`, `p0_edge_ab.json`.
  **Status 2026-12-11: withdrawn after the S1 crash; the JIT env is banned;
  keep this as operator-level evidence only, superseded by P0c AOT publish.**
- **P0b (publish tile-level fast path) — PASS (structural borrowing; nv
  `fast_block_topk` is SM90-only opt-in, nv default SM100 is per-request
  torch).** One tile (14 requests, 2527
  rows, width 8384): `amax8_varlen` (topk=0) + `topk_transform_ragged_v2`
  per tile gives 0 bad rows vs both torch and per-request JIT references;
  **0.212 ms wall vs 5.83 ms torch (28.7×) and 3.44 ms JIT-per-request
  (16.1×)**; CPU self 0.218 ms vs 7.86/3.84 ms. Record:
  `docs/phase2_p0b.md`; candidate `src/phase2_p0b_publish.py`; evidence
  `runs/run_dev_probe/p0b_publish_ab.json`.
- **P0c (publish with mcoplib `fast_topk`, k=2048) — PASS as an AOT
  replacement; P0b still faster.** `torch.ops.sgl_kernel.fast_topk` on
  `amax8_varlen` block-max keys: short 8K (2527 rows, nblk 1048)
  6.330→0.226 ms (**28.0×** vs torch); long 128K (181 rows, nblk 16384)
  1.736→0.212 ms (**8.2×**); 0 bad rows, newest block present, tie-only rows
  accepted by value multiset (0–1 per run). P0b ragged v2 is 5–6% faster
  (writes the exact budget; `fast_topk` always writes 2048 + scratch/slice at
  8K). Op bandwidth 1153 GB/s (8K, naive select-all) / 233 GB/s (128K, exact
  radix). Recommend P0b as primary, `fast_topk` as the vendor-AOT fallback.
  Low-CTA at 128K (181 rows → 1.7 CTA/AP) is recorded only; no split-row work
  per the main-control instruction. Record: `docs/phase2_p0c.md`; evidence
  `runs/run_dev_probe/p0c_publish_fast_topk_ab.json`.
- **McFlashInfer hardware comparison — added** to
  `docs/hardware_utilization.md` §9: predicated b128 writeback verified in
  the gather/remap LLIR (`<4 x float>`, `<2 x i64>`); BSM/cp.async/swizzle/
  LDS/MMA are not applicable to selection; scheduler
  partition/`block_valid_mask` mapped to one-CTA-per-row + lens/nblk masks,
  split-row not adopted (128K 181 rows, 57.3 µs op); `topk.cu` +41% sampling
  not ported (decode variance counter-evidence; flat rows ≤16384; JIT exact
  path retained).
- **P2 (`write_prefill` fusion) — PASS for the torch fallback path; low
  priority (revised brief).** nv `finish_prefill_indexer_topk` ported to MACA
  Triton: 14
  requests / 2527 rows / k=512 / lc=8384, raw and page outputs **0 element
  diffs** (1,293,824 each; raw-`-1` variant 0); **0.65 ms wall vs 5.27 ms
  torch (8.07×)**, CPU self 24.7×, GPU 45.1×. Caveat: `write_prefill` only
  serves the torch fallback (`SGLANG_DSV41_TORCH_PREFILL_INDEXER=1`) and
  `full_topk.py:89`; the deployed DeepGEMM consume uses `write_selection`
  (`scoring.py:140-151`, no sort; zero `aten::sort` in the EXTEND trace), so
  P2 does not benefit the default path. A no-sort variant of the same kernel
  is the production-relevant follow-up. Record: `docs/phase2_p2.md`; evidence
  `runs/run_dev_probe/p2_write_prefill_ab.json`.
- Research (LiteTopK Gate 0) — **CLOSED: NOT APPLICABLE.** The nv gate is DSA
  fp8/SM100 (`dsa_indexer.py:505-518`; `is_fp8_indexer_supported()` = CUDA
  CC 10.x), while the deployment is DSV4 int8 on C550 and the scores are
  produced inside `deep_gemm.int8_mqa_logits`, so the in-kernel threshold
  cannot exist. Simulation (200 trials, Gaussian/Laplace, L=8384/131072,
  topk=512): slab 1.34–2.90k keys (p99 ≤5.3k, cap 12,288), 0 misses. No port.
  Record: `docs/phase2_research_litetopk.md`; evidence
  `runs/run_dev_probe/litetopk_sim.json`.

Phase 2 status (2026-12-10): **P0 PASS; P0b PASS (structural); P0c PASS (AOT
alternative, P0b faster); P2 PASS for the torch fallback (low priority);
research closed.** All GPU runs on GPU7 with an `mx-smi` pre-check; GPU7
released (no process, 0%). Service never started/stopped/signalled. New
measurements were appended to the main report §12.11.6; McFlashInfer
comparison in `docs/hardware_utilization.md` §9.

Updated 2026-12-10 20:00 (+08:00). Closed 2026-12-10 20:00 (+08:00).
Task window: started 19:36 (24 min used of the 180-minute budget).

**FINAL VERDICT: CLOSED — Gate 0 REJECT.** The deployed prefill sparse
attention is a fixed prebuilt `flash_mla_cuda` binary
(`flash_mla.sparse_prefill_fwd`, sha256 `8047a62d…`) whose 13 callable
arguments are semantic; the real kernel variables (blockN 16/32, head-dim
512/576, xcore1000/1500/1600, dtype, KV format) are compile-time template
instantiations selected inside the `.so` with no user key. No legal tunable
exists on C550, so no Gate 1 A/B, Gate 2 sweep or candidate was produced.
Nothing was integrated. Per `AGENT_TASK.md`, the audit stopped at Gate 0.

Scope compliance (user rule): **single-instance only**. The audited route is
the `not is_cp_active(forward_batch)` branch; the CP-interleave branch
(`InterleaveContextParallelMetadata`) and the withdrawn PD/CP-gated
`MX_ENABLE_PREFILL_COMPRESSED_KV_REUSE` feature were not analyzed and are out
of scope. No PD, DCP, disaggregation or mooncake path was exercised or
proposed. No service control was exercised. All GPU work ran on GPU7
(`CUDA_VISIBLE_DEVICES=7`, `taskset -c 192-207`) only while `mx-smi` showed
GPU7 with no process and 0% util. GPU7 was released at close: `mx-smi
--show-process -i 7` = "no process found", GPU-Util 0% (20:00).

## Gate ledger

| gate | evidence | verdict |
|---|---|---|
| **Gate 0 identity + surface** | `docs/gate0.md` | **REJECT**. Identity: `sparse_attn_global_fwd_kernel<Flash_fwd_kernel_traits<512,64,16,8,…,bf16,…,512,2,KVcacheFormat0,0>, false>`, grid=s_q, block 512, 202 regs, 65536 B smem, 25% occupancy; 80 launches over two EXTEND steps (bs=1/toks=176, bs=14/toks=2539), 87.7588 ms (matches report 87.8 ms / 12.1%). Entry = 13 semantic pybind args; no split/tile/num_splits/key. Route = bf16 v2 (`KV_DTYPE=bfloat16`, `MX_OPT_DSV4_PREFILL_ATTN=True`, `SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=True`). Dead ends proven: all-valid hint no-op (2100.4 vs 2101.8 µs, bitwise-equal); DSA dense threshold not read by DSV4; Q8KV8 off, SM90-CUDA-only and absent from trace; template dispatch internal. |
| **Gate 1 operator A/B** | `docs/gate1.md` | Not reached (Gate 0 REJECT). No candidate, no util_pct/speedup. Context only: deployed sits at 37.6% of the compute roofline (2023.8 µs vs 760.8 µs at 280 TFLOPS bf16); the 70% floor implies ~1.86×, unreachable through any exposed setting. |
| **Gate 2 correctness/shape sweep** | — | Not reached. |
| **Gate 3 e2e / model QA** | — | Not reached; service stopped. |

## What was measured

- Production trace (TP-0 decode file with EXTEND bins): 80 sparse-attention
  launches; per-launch mean/median 170.2/176.1 µs at 176 tokens and
  2023.8/2097.7 µs at 2539 tokens; sum 87,758.8 µs. Early layers are shorter
  (min 57.9/609.8 µs) because their context is below topk.
- Contract-faithful probe on GPU7: 174.8 µs (176 tokens) and 2101.2 µs
  (2539 tokens), within 0.7% of the trace medians; same kernel name and
  resource args. topk sweep 512 vs 640 proved the deployed model runs
  **topk 640** (512 gives 145.7/1741.2 µs and does not match).
- Sustained `mx-smi`: GPU 97–98%, HBM 319.3–319.9 GB/s (20.5% of the measured
  1558 GB/s read envelope), XCORE 1500 MHz.
- Roofline: 213.04 GFLOP at 2539 tokens (topk 640) → 105.3 TFLOPS = 37.6% of
  the 280 TFLOPS bf16 peak; measured HBM traffic implies ~2.6× L2 reuse of the
  KV gather. Details in `docs/hardware_utilization.md`.

## Deliverables

- `docs/gate0.md` — identity, config-surface audit, REJECT verdict, W4A8
  quant-fusion lens, skill/wiki citations.
- `docs/gate1.md` — not reached, with the stage-share and roofline context.
- `docs/hardware_utilization.md` — profiling evidence, roofline/MFU, occupancy
  math, underused C550/MACA features (mcTlass/SMMA, async copy, clusters, PDL,
  L2/smem, warp specialization, vectorization, MCCL) with wiki citations.
- `docs/kda_experience.md` — task-specific KDA experience report: concrete
  failures (index_topk 512-vs-640; no Gate-0 evidence pipeline; surface
  taxonomy; identity card; trace naming; remote env; stopped-service limits),
  MetaX-KernelWiki review, and concrete improvement suggestions.
- `candidates.jsonl` — Gate 0 audit (REJECT) and the quant-fusion-lens entry
  (REJECT / not legal, 0.76% bound).
- `benchmark.csv` — schema header only (no candidate was benchmarked).
- `runs/run_dev_gate0/` — production trace, binary identity; 
  `runs/run_dev_probe/` — probe scripts, topk sweep, profiler trace, mx-smi log.

## Blockers / caveats (no fabrication)

- The served launch environment is not observable with the service stopped;
  the route was established from `start_0522.sh` defaults and the trace (no
  dequant/q8kv8/fp8 kernels). If the coordinator overrode a route env at
  launch, this audit could not see it.
- No CycleTrace/mcProfiler counters were available; the stall attribution
  (GPU busy 97–98% vs 37.6% MFU) is marked **[inferred]**.
- The probe KV is one 8 MiB region, not the production packed cache; the
  timing match (within 0.7%) is the representativeness evidence.
- The Q8KV8 route (`sparse_prefill_utils.py`) and the `_v41_i8` binary symbols
  were noted but not exercised: they change KV precision (model QA) and are
  not reachable from the deployed bf16 service.
- A custom mcTlass/TileLang kernel is the only conceivable optimization route
  and is deferred/out of scope per the Gate 0 stop condition; it would be new
  operator development, not a tuning candidate.

## Deferred work (not done; task closed)

1. Custom kernel with 32-head CTAs (32 KiB Q, 2 CTAs/AP), m64n32 tiles or
   index bucketing for L2 reuse — only with a new task/budget and a
   correctness harness.
2. Model-QA and served A/B — impossible while the service is stopped, and
   pointless without a candidate.
3. Q8KV8 / int8-KV evaluation — a precision/model-numerics decision, not a
   kernel tuning knob.
