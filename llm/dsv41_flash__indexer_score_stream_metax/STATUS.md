# STATUS — indexer-score-stream-c550

**HANDOVER_DONE (2026-12-11): `docs/handover.md` + `docs/process.md` written;
KDA work handed to KDA-Pilot; no new experiments. This session's final
action.**

Updated 2026-12-10 ~23:00. Single-instance only; GPU5 with the strict `mx-smi`
free check for every run; service never started/stopped/signalled.

**Gate 3 window active since 23:32 (run by kda-qknorm). This session is on
standby: no GPU jobs started, no service actions; CPU-only documentation.**
A second Gate 3 window (idxmask) is now running; standby continues. The two
e2e lessons from the windows are recorded in `docs/gate3_request.md`
(shape guard must cover GSP chunk m=8368, not 8192; token-trajectory /
speculation acceptance differences can fabricate throughput gains — paired
same-seed required, output_len=1 or token-identical when needed).
`docs/kda_experience.md` written 2026-12-11 (391 lines: KDA usage, 12
shortcomings, MetaX-KernelWiki review, mcoplib/McFlashInfer experience; the
zombie case was extended with policy §5 on 2026-12-11); the writing was
CPU-only during the S2 window.

**Gate 0 complete; Gate 1 (P2) executed → operator-level NEGATIVE; no code
promoted.** Per the 23:05 acceptance update, P2 is recorded as a negative
result and work moves to the next direction.

## Gate 0 (verdicts unchanged)

| option | verdict | key evidence |
|---|---|---|
| **P2** non-paged `schedule_meta` → sparse long-KV route | **PASS at Gate 0 (addressable)** — but Gate 1 measured a regression | `int8_mqa_logits(..., schedule_meta=None)` + `get_mqa_logits_metadata` exist; caller does not pass it; H32 and 7.14 % window eligible |
| P4 streaming/fused top-k | legal but secondary (report §12.11) | logits write+read only (~18 % at 8K–15K); LiteTopK default off/SM100 fp4; MACA int8 cannot fuse in DeepGEMM; `topk_decode.cu` sampling counter-evidence (191 vs 275 GB/s; 107520 set-equality fails) |
| P5 `max_seqlen_k` compact output | **blocked** | absent from the installed `int8_mqa_logits` (pybind rejects it) |

## Gate 1 — P2 call-site A/B (production geometry, GPU5)

Production shape: 14 requests × 8,384 (ratio 2) / 16,768 (ratio 1) compressed
= seq_kv 117,376 / 234,752 (→ the report's [2540, 117,504] = 1.11 GiB
allocation), 2,539 rows, windows 7.14 % of packed KV.

| shape | A deployed | B schedule_meta | speedup (kernel) | meta build |
|---|---:|---:|---:|---:|
| ratio 2, 2,539 rows | 0.901 ms, 191.4 TF (34.2 %) | 1.583 ms, 109.0 TF (19.5 %) | **0.57×** | 0.22–0.25 ms |
| ratio 1, 2,539 rows | 1.551 ms, 223.6 TF (39.9 %) | 2.751 ms, 126.1 TF (22.5 %) | **0.56×** | 0.23–0.24 ms |
| ratio 2, 15,360 rows | 3.679 ms, 268.0 TF (47.9 %) | 5.390 ms, 182.9 TF (32.7 %) | **0.68×** | 0.24–0.75 ms |
| ratio 1, 15,360 rows | 6.829 ms, 298.9 TF (53.4 %) | 10.864 ms, 187.9 TF (33.6 %) | **0.63×** | 0.23–0.24 ms |

- Logits on the true windows: exact cells 0.036 %, max abs 0.13–0.14 (TF32
  quad-reduce `mqa_quad_reduce_tf32`, not a semantic difference), top-64 sets
  equal on 95.2–95.6 % of rows, no non-finite.
- Metadata fields: `sparse_qgroup=4, sparse_max_window=8,384/16,768` — the
  sparse route is selected, and is slower: the deployed default already
  skips disjoint tiles, and the sparse route reloads KV per 4-query group.
- **Verdict: P2 NEGATIVE at operator level; no Gate 3 request.**

## Adjacent finding (actionable)

The installed wheel writes **global flat-KV columns** while the deployed
consumer reads **request-relative** columns (`topk_transform_ragged_v2` with
`row_starts` omitted; `logits[rows, :lc]` in the torch consume path). The
deployed tree's own comment says compact output is required for multi-request
batches, and `max_seqlen_k` is absent from this wheel. Verified on the
deployed functions: production selections equal the global-read set for
every row; passing `row_starts=starts` matches the true-window top-k 4/4.
This is a correctness candidate for a coordinator window (model QA), not a
perf candidate; it is independent of P2.

## McFlashInfer assessment (new section in docs/hardware_utilization.md)

- C550-PL reports 64 KiB smem/SM; McFlashInfer's own dispatcher selects
  `NUM_STAGES=1` (`mla.cuh:49-64`), so its multistage xcore1500 MLA cannot
  engage on this part, and the 1-stage body disables LDGBSM.
- McFlashInfer MLA is **dense paged MLA**; DSV4.1 decode is **sparse MLA**
  (union-KV bitmask). No sparse source in the tree → cannot replace the
  deployed operator; only LDS_TRANS P/V organization + split-KV scheduler
  are reusable references. Decode attention Gate 0 not re-opened.
- Feature table (BSM b128, cp.async, k64B stride==4 swizzle,
  advance_offset_by_*, kNoFill/BSM-predicator no-zero-fill, LDS_TRANS 64b,
  LDGBSM, arch dispatch, split scheduler) filed in
  `docs/hardware_utilization.md` §2 with adopted/not-adopted reasons.

## Acceptance update (23:05–23:15)

Roofline ≥70 % is no longer a standalone veto; 90 min without operator gain →
stop; e2e baseline (all candidate envs OFF) vs one-switch candidate, A/A noise
band, ≥0.5 % to pass. Gate 3 request protocol/template:
`docs/gate3_request.md`. P2 is not submitted (operator negative).

## 部署激活与 shape 覆盖（policy 12，2026-12-11 10:30，立即生效）

Per `/home/tk/work_new/data/e2e_activation_and_coverage.md` (report policy 12,
the qknorm m=8368 invalid-arm case):

- **启用方式**: one switch, default OFF; the only candidate that could go to
  e2e here is the `row_starts` consumer fix (correctness); P2 is negative and
  not queued. Rollback = revert the switch/file.
- **激活证明**: call-site patches have no new .so — use a per-call counter /
  marker line (e.g. `indexer consumer: row_starts=1` once per process, or a
  hit counter > 0), or `/proc/<pid>/maps` if a new module ships.
- **实测 serving shape**: server launch log `#new-token: <n>` histogram
  (`uniq -c | sort -nr`), not benchmark request lengths. Known drift:
  8192 request → **8368** server tokens (+176, +2.1 %).
- **覆盖表**: score GEMM and the consumer fix are shape-agnostic (no
  allowlist); any unlisted shape must fall back to the deployed path with a
  fallback hit counter. Allowlists need the measured shape set.
- **Gate 3 每臂前置**: baseline = candidate envs OFF, **zero hits**; candidate
  = ON, hits on the expected `#new-token` shape (e.g. 8368). Unactivated arm
  = invalid → stop immediately, fix the guard/enablement, never use its
  metrics. Record the evidence in `docs/gate3_result.md` "激活证据".
- Full plan in `task.yaml` (`deployment_activation`); pre-check commands and
  the request template in `docs/gate3_request.md`.

## PID/僵尸卫生（policy §5，2026-12-11，立即生效）

- Deployment entry: **`/root/metax_sglang_start_0522.sh`** (root, patched
  2026-12-11 with `Z`-state detection and a `== zombies ==` status section;
  backup `.bak-20261211-zombie`). The source-tree copy
  `/root/metax_sglang/start_0522.sh` is old/unpatched — never use it in a
  window.
- Before every `ACTION=start`: `ACTION=stop` first. If the pidfile PID is
  `Z`: do **not** `kill -0`/`kill`; `ACTION=start` removes the stale pidfile.
- Never kill a zombie; PID 1 is `sleep inf` and reaps nothing. Existing
  zombies (395 at the notification) are cleared only by a container restart;
  KDA/window sessions must not restart the container.
- After a crash/watchdog kill: `ACTION=status` (record zombie delta) →
  `ACTION=stop` → `ACTION=start`. Record zombie counts at arm start/end in
  `docs/gate3_result.md`.
- S1's crash case: PID 431653 became `Z` (PPID=1), `kill -0` returned
  success, the old script refused to start while GPU/port 30000 were free.
- **Subreaper supervisor (2026-12-11 11:30, default
  `SGLANG_USE_SUBREAPER=1`)**: the entry now forks the service through
  `/root/kda-tasks/tools/subreaper_exec.py` (`PR_SET_CHILD_SUBREAPER`) and
  reaps orphaned `sglang::schedul`; each stop without it leaked ~19 zombies
  (one per TP rank), unit test: no supervisor +1, supervisor +0, whole-group
  TERM +0. **The pidfile now holds the supervisor PID**; the service is its
  child. Activation `/proc/<pid>/environ|maps` checks must use
  `pgrep -f 'python -m sglang.launch_server'`, and `ps --ppid
  <pidfile-pid>` shows the service (`ACTION=status` `== pidfile ==` is the
  supervisor). If start fails at the supervisor (exec/prctl), fall back with
  `SGLANG_USE_SUBREAPER=0 ACTION=start /root/metax_sglang_start_0522.sh`
  and record it in `docs/gate3_result.md`.

## P4 — score+top-k streaming fusion (new direction, 2026-12-11)

P2 negative accepted by the coordinator; new direction is P4. **Gate 0 plan:
`docs/gate0_p4.md`. Harness authored: `src/p4_stream_score_topk.py` — NOT
run yet (the S2 e2e window is active; P4 runs only outside windows on GPU5
behind `scripts/gpu5_gate.sh`).**

- Deployed chain: DeepGEMM `int8_mqa_logits` writes the windowed logits,
  then the top-k stage reads them; P4 would fuse both into one kernel that
  keeps a per-row top-k histogram and never materializes the logits.
  Constraint: the score GEMM is DeepGEMM's closed kernel, so P4 requires a
  from-source replacement — the microbenchmark measures that penalty first.
- Upper bound from `runs/gate1_p2/ab.json`: logits write+read = 12.0–18.7 %
  of the score call at the production shapes (matches the brief's ~18 % at
  8K–15K); e2e ceiling = score share × that = **~1.0 %** at 15,360 tokens
  (5.6 % score share, report §12.9) and **0.3–0.8 %** at the 2,539-token
  step depending on the step denominator.
- Decision rule (coordinator): e2e upper bound < 0.5 % → fast negative;
  independently, if the Triton score-only kernel is slower than DeepGEMM's
  score call, the fusion is negative regardless of histogram overhead.
- Correctness note for the coordinator: `docs/note_row_starts_column_
  convention.md` (global flat-KV columns vs request-relative consumer;
  correctness item, not a performance candidate).

## indexer_k fusion chain — Gate 0 FAST NEGATIVE (2026-12-11, CPU-only)

Coordinator direction after P4: fuse the indexer-K norm+rope chain
(`fused_k_indexer_norm_rope`/`_store`). Gate 0 (`docs/gate0_indexer_k.md`)
found the premise does not match the deployed model and the e2e bound is
<0.5 % by >5×:

- The named pair is V3.2/DSA-only (`deepseek_v32/indexer_k.cuh`, call sites
  `dsa_indexer.py`); there is no dsv4 call site and no such kernel in the
  production trace. The deployed V4.1 kernel is
  `fused_norm_rope_indexer<bf16, int8, CompressExtend, pageBits=6,
  kUsePDL=false, 0, hadamard=false>` (`fused_norm_rope_v2_maca.cuh`), which
  **already fuses** RMSNorm+RoPE+int8 quant+132 B/token paged store; PDL is
  compiled out on MACA (`is_arch_support_pdl()` false).
- Trace (`docs/indexer_k_trace.json`, CPU parse of the existing
  profile_by_stage trace): 4 calls/step; 12.47 µs at VERIFY bs=1
  (**0.086 %** of kernel time), 12.23 µs at VERIFY bs=15 (0.046 %),
  13.57 µs at EXTEND 176 (0.0049 %), **23.81 µs at EXTEND 2,539
  (0.0053 %)**. Q prep for reference: 588 µs at the 2,539 EXTEND
  (0.132 %) — also <0.5 %.
- HBM model: ~660 B/token (256 B input + 256 B freqs + out_loc/plan +
  132 B int8 store) = 0.5–1.1 µs at 1,558 GB/s vs a 5.95 µs kernel;
  launch/latency-bound at deployed shapes. mcoplib `indexer_norm_rope` is
  the same 32-lane/4-float structure; McFlashInfer b128/swizzle/predicator
  target smem-staged kernels and cannot move the e2e ceiling.
- **Verdict: fast negative, no microbenchmark** (max observed share
  0.086 %; eliminating the kernel entirely cannot reach 0.5 %).

## e2e 证据契约（policy §7，2026-12-11，立即生效）

Every Gate 3/e2e must satisfy `/home/tk/work_new/data/
e2e_activation_and_coverage.md` §7 (paired-validation / result-schema).
Recorded in `task.yaml` `e2e_evidence_contract` and
`docs/gate3_request.md`:

- **Freeze** (per window): `git rev-parse HEAD` + `git status --porcelain`
  (or full diff), candidate patch manifest + sha256, start-script sha256,
  image/library versions (torch/MACA/mcoplib), model/tokenizer revision,
  quantization, TP/EP/DP, cache/graph/DSpark config, client version, prompt
  set/IDs/lengths, seed, temperature, request count, concurrency, warmup.
  A different machine/date/restart is a new experiment — never merge JSON.
- **Per-arm normalized result row** besides the raw JSON: hardware,
  workload (len p50/p95, prompts, rate, concurrency), SLA (p50 TTFT/TPOT,
  success), metrics (output throughput, p50/mean/p99 TTFT/TPOT/E2E),
  spec_decode (enabled/algorithm/num_steps/draft tokens/**real**
  acceptance length + source), cache, server/benchmark commands, artifacts;
  failed arms stay in the file.
- **Metric definitions**: throughput = output tokens / explicitly timed
  seconds with the success policy; TPOT = p50; interactivity = 1000/p50
  TPOT; simulated acceptance only for operator-cost experiments; server-log
  windows, streaming TPOT and request throughput are not interchangeable.
- **Post-timing proof**: candidate kernel dispatch count or a short trace
  per expected phase/backend after timing (a fallback-only run with similar
  perf does not count). Selection ops compare sets + integer metadata, not
  tie order.
- **Order/records**: OFF-ON-OFF (or repeated fresh starts), ≥3 fresh rounds
  median + spread with the A/A band; per-request records including
  failures/truncations. Pass = ≥0.5 % e2e above the A/A band; SLA fields
  are recorded for comparison, not a veto.

## 内存/NUMA 卫生（policy §8，2026-12-11，立即生效；本地记录，暂不同步）

Host OOM at ~3 AM killed all host processes; a task with single-node
`numactl --membind` blew up node2. Rules now in `task.yaml`
`host_memory_safety`:

- **Forbidden**: `numactl --membind=<single node>` for service or bench;
  CPU `taskset` allowed, but never combined with single-node membind; the
  coordinator/user must relax any pod/cgroup single-node memory limit before
  a TP8 service.
- **Before starting**: record `numactl --hardware`,
  `cat /sys/fs/cgroup/memory.max`, `free -g`, `cat /proc/pressure/memory`;
  8× scheduler ranks need ~100+ GB/rank resident.
- **During runs**: `numastat -m` and `numastat -p <server_pid>`; stop adding
  load when a single node's headroom is <10%; on dmesg oom-kill stop the
  arm, keep logs, report.
- **After a host OOM**: audit container uptime/PID 1, 0.5.21 (read-only,
  never touch 49300), zombies/GPU/ports/tree; do not restart the service
  directly.
- **Our audit (2026-12-11)**: no `numactl`/`membind`/`numastat` anywhere in
  this task's scripts; runs use only `taskset -c 160-175` +
  `CUDA_VISIBLE_DEVICES=5` (CPU affinity, single-GPU microbenchmarks, not
  the TP8 service). Clean — nothing to remove.

## 远端容器事故与恢复（2026-12-11）

- 12:18 左右 49459 测试容器失联（ping/TCP 均失败）；49300/0.5.21 未受影响
  （任何人不得触碰 49300）。所有会话暂停远端操作。
- 旧容器重启后新 SSH 端口 **49152**（root@10.140.158.130，key 不变）；
  新容器 rootfs 临时，`/root/metax_sglang`、`/root/kda-tasks`、`start_0522.sh`
  曾全部丢失；0 僵尸、8 卡在、`/mx-data` 模型在。
- **16:15 主控已完成 0.5.22 baseline 重部署并 healthy；49459 废弃，统一用
  49152。** 当前窗口归 mhcplain（A/A-1 → E → A/A-2，服务占 8 卡）；本会话
  只做 CPU 侧工作，不起服务、不跑 GPU。
- **恢复动作（本会话，CPU-only）**：`task.yaml` host_port 改为 49152；本地
  工作区（308 KB，docs/scripts/src/runs 全量）已重新同步到
  `/root/kda-tasks/indexer-score-stream-c550`，含 Gate 1 证据
  `runs/gate1_p2/*`；`/root/metax_sglang/python/sglang` 已确认存在
  （P2/P4 harness 从该树导入）。旧容器里的
  `prefill-compressed-kv-reuse-c550/src/merged/python` 副本已丢失，但当前
  harness 不依赖它。
- **49459 审计（2026-12-11）**：本任务目录 grep `49459` 无任何脚本命中
  （本任务没有 `remote_kda.sh`/`remote_graph.sh`，scripts/src 中也没有
  ssh/scp/host/port 常量）；`task.yaml` 的 `host_port` 为 **49152**，仅
  STATUS 事故段与 task.yaml note 保留“49459 旧端口/已废弃”的历史说明
  （不改成 49152，以免篡改事故记录）。

## Next step

1. File P2 negative result; report the column-convention finding to the
   coordinator with the consumer-fix evidence.
2. If a decode-attention Gate 0 is requested later: only with a
   sparse-capable source + synthetic headroom (C550 = 1-stage, 64 KiB).
3. No GPU work pending; GPU5 released.
