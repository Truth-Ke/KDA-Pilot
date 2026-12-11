# Handover — `prefill-sparse-attn-c550`

Status: **HANDOVER_DONE (2026-12-11 17:48)**. Work transfers to
KDA-Pilot; no new experiment was started for this document. The 0.5.22
service is coordinator-owned and was never started, stopped or signalled by
this task.

## 0. Identity and access

| item | value |
|---|---|
| task | `prefill-sparse-attn-c550` (KDA operator task, MetaX C550) |
| task dir | `/home/tk/work_new/data/kda-tasks/prefill-sparse-attn-c550` |
| Claude session id | `9691c5f7-6db9-45d5-8b6c-cf2e00001a4e` |
| resume | `claude --resume 9691c5f7-6db9-45d5-8b6c-cf2e00001a4e` (then `cd` to the task dir; the session's original cwd is the sibling `indexer-scores-c550`) |
| transcript | `/home/tk/.claude/projects/-home-tk-work-new-data-kda-tasks-indexer-scores-c550/9691c5f7-6db9-45d5-8b6c-cf2e00001a4e.jsonl` |
| KDA resume id | no separate KDA session/resume variable was exposed in this session; use the Claude session id and this task dir |
| GPU | **GPU7 only**: `CUDA_VISIBLE_DEVICES=7`, `taskset -c 192-207` |
| host / SSH | `root@10.140.158.130 -p 49152` (key `/home/tk/.ssh/id_rsa_metax`); **49459 is deprecated/dead** |
| served endpoint | remote `127.0.0.1:30000`; port **49300 must never be touched** |
| service control | coordinator only; this task must not start/stop/signal it |

## 1. Current state (as of the last coordinator notice, 16:15)

- **Container 49152**: the 0.5.22 baseline is restored and healthy. The
  container rootfs is temporary: `/root/metax_sglang`, `/root/kda-tasks` and
  the old `start_0522.sh` were lost in the 49459 restart; the coordinator
  redeployed `/root/metax_sglang` from the local `release/v0.5.22` worktree
  and rebuilt the start entry. 0 zombies, 8 GPUs, `/mx-data` model present.
- **Window**: `mhcplain` owns `A/A-1 → E → A/A-2` on all 8 GPUs. This task is
  **CPU-only** and must not run GPU jobs, benches or `mx-smi` stress until the
  coordinator reports the window closed.
- **Remote task dir**: `/root/kda-tasks/prefill-sparse-attn-c550` was lost
  with the old container and has **not** been re-synced from this task (remote
  sync was deliberately deferred during the outage/window). The local task
  dir is the source of truth; re-sync after the go.
- **Patch status**: the P0c patch is **local only**, not applied to the remote
  tree. `patches/p0c_aot_publish.patch` sha256
  `35fe57c32114ae3ea04c969d9441d7220a288ff4c9e3e08fed0ac9df95b12e89`;
  `git apply --check` passes against the local
  `/home/tk/work_new/metax_sglang` `release/v0.5.22` worktree (which also has
  other sessions' uncommitted changes — do not overwrite them).
- **Gate 3 / e2e**: **not run** for this task. No e2e number, baseline curve
  or `gate3_result.md` exists. The old P0 JIT Gate 3 request is WITHDRAWN
  after the S1 service crash; the ready request is
  `docs/gate3_request_p0c.md`.
- **Old-container data**: the 49459 restart is a new experiment (policy §7).
  Any old JSON/ratios/baselines must not be merged with runs on 49152. Our
  operator numbers (P0/P0b/P0c/P2) were measured on the old container GPU7;
  they remain engineering evidence and expectations, but must be re-measured
  on 49152 before a Gate 3 decision.
- **JIT cold/warm**: the new container's JIT/kernel cache is cold until
  warmed. P0c uses AOT `torch.ops.sgl_kernel.fast_topk` plus the JIT
  `amax8_varlen`; both arms must have the same JIT state and a discarded
  exact-workload warmup (policy §7.10). A serving-time compile in a timed
  round invalidates that round. The withdrawn P0 JIT candidate would have
  needed the same discipline; it must not be re-enabled.

## 2. Completed work and conclusions

### 2.1 Phase 1 — Gate 0: REJECT

Deployed path: `flash_mla.flash_mla_sparse_fwd` →
`flash_mla.sparse_prefill_fwd` (13 semantic args, no user kernel/split/tile
key); binary sha256
`8047a62d5af1b77ba19960c0d07f1d5ec8fe864d88ac50b211fefcb8c8d517d4`;
kernel
`sparse_attn_global_fwd_kernel<Flash_fwd_kernel_traits<512,64,16,8,...>>`,
grid=`s_q`, block 512, 202 regs, 65536 B smem, 25% occupancy. Production
trace: 80 launches, 87.7588 ms, 12.1% of EXTEND. Probe reproduced the trace
(174.8/2101.2 µs vs median 176.1/2097.7); a 512-vs-640 timing sweep proved
topk=640 (512: 145.7/1741.2 µs). The exposed `indices_all_valid_per_q` hint
is a measured no-op (2100.4 vs 2101.8 µs, bitwise-equal); the DSA dense
threshold is not read by DSV4; Q8KV8 is SM90-CUDA-only and changes KV
numerics. No legal tunable → REJECT. Evidence: `docs/gate0.md`.

Hardware reflection (`docs/hardware_utilization.md`): 213.04 GFLOP;
105.3 TFLOPS = 37.6% of the 280 TFLOPS bf16 roofline; HBM 319.5 GB/s =
20.5%; 25% occupancy; 64 KiB smem/AP; 202 regs. Underused features and the
McFlashInfer b128/swizzle/scheduler comparison are recorded there. Gate 1 was
not reached (`docs/gate1.md`).

### 2.2 Phase 2 — operator candidates

| candidate | operator result | status | evidence |
|---|---|---|---|
| **P0 consume JIT** (`SGLANG_OPT_DSV4_CAND_TOPK_JIT=1`) | 56 calls 43.27→16.86 ms wall (2.57×; conservative 2.08×), CPU 4.13×, GPU 5.83×; 60 calls 47.84→18.08 ms (2.65×); 56/56 and 60/60 set-equal; 280/280 `among_jit`; edge 10/10; NaN 3/3 | **WITHDRAWN_S1_CRASH**; env banned; old Gate 3 request withdrawn | `docs/phase2_p0.md`, `runs/run_dev_probe/p0_consume_ab*.json` |
| **P0b publish tile-level** (`amax8_varlen` + `topk_transform_ragged_v2`) | 14 requests/2527 rows/width 8384: torch 5.83 ms vs 0.212 ms (28.7×), 3.44→0.212 vs JIT-per-request (16.1×), 0 bad rows | operator PASS (structural; code change); not submitted: expected e2e <0.5% and uses the in-tree JIT path while JIT is banned | `docs/phase2_p0b.md`, `scripts/p0b_publish_ab.py` |
| **P0c AOT publish** (`amax8_varlen` + `torch.ops.sgl_kernel.fast_topk`, TopK=2048) | short 8K 6.330→0.226 ms (28.0×); long 128K 1.736→0.212 ms (8.2×); 0 bad rows; op 27.1 µs/1153 GB/s (8K), 57.3 µs/233 GB/s (128K); 128K low CTA 1.7 CTA/AP recorded, no split-row | **IMPLEMENTED_CPU_PENDING_GPU**; env-gated patch; GPU7 module validation pending; Gate 3 request ready | `docs/phase2_p0c.md`, `docs/phase2_p0c_impl.md`, `src/phase2_p0c_aot_publish.py`, `patches/p0c_aot_publish.patch` |
| **P2 `write_prefill` Triton** | 5.27→0.65 ms (8.07×); raw/page 0/1,293,824 diffs | PASS for the torch fallback; low priority: the default DeepGEMM path uses `write_selection` (`scoring.py:140-151`) | `docs/phase2_p2.md`, `scripts/p2_write_prefill_ab.py` |
| **Research LiteTopK** | DSA fp8/SM100 gate; int8 DeepGEMM cannot fuse the threshold; simulation 200 trials, slab 1.34–2.90k (cap 12,288), 0 misses | NOT APPLICABLE | `docs/phase2_research_litetopk.md`, `runs/run_dev_probe/litetopk_sim.json` |

No candidate reached Gate 3 PASS: P0 JIT was withdrawn; P0b/P0c/P2 are code
changes with small expected e2e; LiteTopK is not applicable.

### 2.3 Gate 3 status

- Old `docs/gate3_request_p0.md` (P0 JIT consume) is **WITHDRAWN** after the
  S1 crash; `SGLANG_OPT_DSV4_CAND_TOPK_JIT` must stay unset/0 in both arms.
- `docs/gate3_request_p0c.md` is the ready request: baseline = patched tree
  with both candidate envs OFF (patch dormant); candidate =
  `SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK=1` only. It includes policy 12
  activation/coverage (GSP m=8368 and 128K), the §7 evidence contract
  (freeze/normalized rows/per-request/OFF-ON-OFF/post-timing dispatch), and
  the §8 memory/NUMA preflight.
- Expected e2e is **small**: publish is ~14–15 calls ≈1.0 ms CPU/step; the
  29.0 ms consume hotspot (k=512) is not addressed by a k=2048 AOT op. Do not
  keep the candidate on an operator-only win; the 90-minute/0.5% rule
  applies.

## 3. Unfinished / next steps (precise commands)

Do these only after the `mhcplain` window closes and the coordinator gives
the go. No service control from this task.

### 3.1 Sync the task dir to 49152

```bash
cd /home/tk/work_new/data/kda-tasks/prefill-sparse-attn-c550
tar --exclude=runs --exclude=.git --exclude='__pycache__' --exclude='*.pyc' \
    -czf - . \
  | ssh -i /home/tk/.ssh/id_rsa_metax -p 49152 -o StrictHostKeyChecking=no \
      root@10.140.158.130 \
      "mkdir -p /root/kda-tasks/prefill-sparse-attn-c550 && \
       tar -xzf - -C /root/kda-tasks/prefill-sparse-attn-c550"
```

This task has **no** `scripts/remote_kda.sh` / `remote_graph.sh`. The sibling
`indexer-scores-c550/scripts/remote_kda.sh` still hardcodes 49459; do not use
it. Use the command above or a new wrapper with `-p 49152`.

### 3.2 Verify the rebuilt entry and service state

```bash
# read-only; do not start/stop
ACTION=status /root/metax_sglang_start_0522.sh
grep -n 'SGLANG_USE_SUBREAPER\|zombies\|/proc/.*/stat' /root/metax_sglang_start_0522.sh
PID=$(pgrep -f 'python -m sglang.launch_server' | head -1)
[ -n "$PID" ] && tr '\0' '\n' < /proc/$PID/environ | grep -E 'SGLANG_OPT|MX_OPT'
ps --ppid "$(cat <pidfile>)" -o pid,stat,cmd   # pidfile PID is the supervisor
```

Confirm `SGLANG_USE_SUBREAPER=1`, the `Z`-aware/zombie handling, and that the
active arm has no candidate env set. Record the pidfile/zombie counts.

### 3.3 Freeze manifest (policy §7)

Record in `gate3_result.md`: `release/v0.5.22` + `git rev-parse HEAD` +
`git status --porcelain` (identify other sessions' pre-existing changes),
patch manifest/sha256, `sha256sum /root/metax_sglang_start_0522.sh`, image and
torch/MACA/mcoplib versions, model checkpoint/revision + tokenizer, W4A8
per-channel, TP/EP/DP=8/1/1, cache policy (hicache/radix), CUDA graph settings
(prefill disabled, decode max bs=15), DSpark config, effective envs; client
path/version, prompt set/IDs, lengths, seed, temperature, concurrency and
warmup.

### 3.4 Apply the P0c patch to a workspace copy

```bash
cp -a /root/metax_sglang /root/kda-tasks/prefill-sparse-attn-c550/worktree
cd /root/kda-tasks/prefill-sparse-attn-c550/worktree
git apply --check /root/kda-tasks/prefill-sparse-attn-c550/patches/p0c_aot_publish.patch
git apply         /root/kda-tasks/prefill-sparse-attn-c550/patches/p0c_aot_publish.patch
```

The Gate 3 baseline must use the patched-but-dormant tree, so the coordinator
must install the patch in the arm tree (workspace copy or approved live-tree
change); the only delta between arms is the env. Do not patch vendor binaries.

### 3.5 GPU7 module validation (after the window; mx-smi free)

```bash
# before the run: policy §8 memory preflight
numactl --hardware; cat /sys/fs/cgroup/memory.max; free -g; cat /proc/pressure/memory
mx-smi   # GPU7 must show no process, 0% util
CUDA_VISIBLE_DEVICES=7 taskset -c 192-207 \
  PYTHONPATH=/root/kda-tasks/prefill-sparse-attn-c550/worktree/python \
  python scripts/p0c_module_validate.py \
    --tree /root/kda-tasks/prefill-sparse-attn-c550/worktree \
    --case both --out runs/run_00X/p0c_module_validate.json
```

Expected: env OFF = False/no counter move/buffer untouched; env ON = `fast`
+1, `fallback`/`guard_fail` 0, bitwise equal to the raw AOT path on
8368/128K; `block_size!=8` and `budget>2048` fall back cleanly. Then re-run
the raw operator A/B:

```bash
CUDA_VISIBLE_DEVICES=7 taskset -c 192-207 \
  PYTHONPATH=... python scripts/p0c_publish_fast_topk_ab.py \
    --case both --out runs/run_00X/p0c_publish_fast_topk_ab.json
```

### 3.6 Gate 3

Follow `docs/gate3_request_p0c.md` exactly: OFF-ON-OFF alternating fresh
starts, ≥3 rounds/arm, policy 12 activation (baseline fast=0, candidate
fast>0 with fallback=guard_fail=0), §7 normalized rows/per-request/artifacts,
post-timing dispatch proof, §7.9 cold/warm regime, §7.10 JIT compile check,
§8 memory/NUMA records, and model QA (≥100 prompts + GSM8K + logprob). Pass =
e2e ≥0.5% above the A/A band; else record a negative result and change
direction. Rollback: env OFF or `git apply -R`; no binary/model change.

### 3.7 Blockers / dependencies

- Coordinator-owned service and window; no service access from this task.
- GPU7 must be free; all 8 GPUs are currently with `mhcplain`.
- The remote task dir and patch are not yet on 49152; sync first.
- The rebuilt entry must be verified for subreaper/Z handling.
- Old-container operator numbers must be re-measured on 49152.

## 4. Key files, evidence paths, hashes

| path | content |
|---|---|
| `docs/gate0.md` | Gate 0 identity, config-surface audit, probe, topk sweep, REJECT (269 lines) |
| `docs/gate1.md` | Gate 1 not reached; roofline/EXTEND bound (41 lines) |
| `docs/hardware_utilization.md` | profiling, roofline, underused features, McFlashInfer comparison (269 lines) |
| `docs/phase2_p0.md` | P0 consume A/B, 56/60-call sets, edge/NaN, special patterns (211 lines) |
| `docs/phase2_p0b.md` | P0b tile-level publish A/B (111 lines) |
| `docs/phase2_p0c.md` | P0c AOT `fast_topk` A/B and bandwidth (116 lines) |
| `docs/phase2_p0c_impl.md` | P0c module/patch/guard/activation/coverage/validation (112 lines) |
| `docs/phase2_p2.md` | P2 `write_prefill` fallback result (98 lines) |
| `docs/phase2_research_litetopk.md` | LiteTopK applicability and simulation (112 lines) |
| `docs/gate3_request_p0c.md` | ready Gate 3 request: arms, §2a evidence, §2b memory, §3 activation, §4 coverage, §7 OFF-ON-OFF, §8 rollback (277 lines) |
| `docs/gate3_analysis_template.md` | result schema, evidence/activation gates, decision rule (205 lines) |
| `docs/kda_experience.md` | KDA experience, 19 concrete cases, wiki review, mcoplib/McFlashInfer, suggestions (536 lines) |
| `docs/gate3_request_p0.md` | **WITHDRAWN** P0 JIT request (243 lines; do not run) |
| `STATUS.md` | current state, policies, progress (378 lines) |
| `task.yaml` | task/gates/activation/evidence/NUMA/zombie policy |
| `candidates.jsonl` | 4 candidates: Gate 0 REJECT, fused-quant REJECT, P0 WITHDRAWN_S1_CRASH, P0c IMPLEMENTED_CPU_PENDING_GPU |
| `src/phase2_p0c_aot_publish.py` | P0c module source |
| `patches/p0c_aot_publish.patch` | **sha256 `35fe57c32114ae3ea04c969d9441d7220a288ff4c9e3e08fed0ac9df95b12e89`** |
| `scripts/gate3_analyze.py` | CPU-only reduction with activation + §7/§8 evidence gates |
| `scripts/p0c_module_validate.py` | env OFF/ON/guard integration validation (GPU7) |
| `scripts/p0c_publish_fast_topk_ab.py` | raw torch/P0b/AOT A/B and op bandwidth |
| `runs/run_dev_gate0/binary_identity.txt` | binary sha256 and collected commands |
| `runs/run_dev_gate0/trace/1796883584.064799-TP-0-DECODE.trace.json.gz` | production trace |
| `runs/run_dev_probe/*.json` | P0/P0b/P0c/P2/LiteTopK evidence; sizes 1.9–30.9 KB |
| `docs/gate0.md` binary sha | `8047a62d5af1b77ba19960c0d07f1d5ec8fe864d88ac50b211fefcb8c8d517d4` |
| P0c patch sha | `35fe57c32114ae3ea04c969d9441d7220a288ff4c9e3e08fed0ac9df95b12e89` |

## 5. Risks and prohibitions

1. **Service ownership**: never start/stop/signal the 0.5.22 service; the
   coordinator owns the window. Never touch port **49300**. **49459 is
   deprecated**; use **49152**.
2. **Policy 12 activation**: every arm proves activation before measurement;
   baseline zero hits, candidate positive; the GSP actual chunk is
   **m=8368**, not 8192 (benchmark request 8192 arrives as 8368). An
   unactivated arm is invalid.
3. **Evidence contract §7**: freeze manifest, normalized rows, per-request
   records (incl. failures/truncations), OFF-ON-OFF alternating order, and a
   **post-timing** dispatch/trace proof. Missing evidence cannot pass.
4. **Cold/warm §7.9**: same `CACHE_FLUSH`, warmup count (8k=15, bs1=2), seed,
   concurrency and rounds per arm; record `cache_report` hit rate/cached
   tokens; do not mix cold and warm in one A/A band. A/A-1/E/A/A-2 must be
   the same regime.
5. **JIT §7.10**: JIT/kernel cache is separate from prefix cache. Run a
   discarded exact-workload warmup per arm/start; scan for `Triton kernel ...
   took ... to compile after serving started`; a compile in a timed round
   invalidates it; the OFF arm must have the same JIT state as the candidate
   (use the middle OFF of OFF-ON-OFF as the primary baseline).
6. **§7.8 dispatch/numerical**: prove the call site selects the candidate in
   every expected phase/rank; kernel existence/default flag/microbenchmark is
   not serving dispatch. Compare selected sets/integer metadata; tie order is
   not set equivalence.
7. **§8 NUMA/OOM**: no `numactl --membind=<single node>` for service or
   bench; record `numactl --hardware`, cgroup `memory.max`, `free -g`,
   `/proc/pressure/memory` before start; `numastat -m`/`numastat -p` during
   the run; stop adding load below ~10% single-node headroom; after a host
   OOM audit container/49300 (read-only)/zombies/GPU/tree, do not restart
   directly.
8. **Zombie/subreaper**: pidfile is the **supervisor**; the service child is
   `pgrep -f 'python -m sglang.launch_server'`; activation `/proc` checks use
   the child PID. `ACTION=stop` before every start; a `Z` pidfile is stale
   (no `kill -0`/`kill`); after a crash status → stop → start; no container
   restart from a KDA session.
9. **Container ephemerality**: 49152 has a temporary rootfs; `/root/kda-tasks`
   and the start entry were already lost once. Keep the local task dir as the
   source of truth; re-sync after the go; do not assume the remote tree
   survives a restart.
10. **Banned candidate**: `SGLANG_OPT_DSV4_CAND_TOPK_JIT` is banned after the
    S1 crash; keep it unset/0. Do not use vendor-binary patches; do not
    fabricate data.

## 6. KDA-Pilot resume / acceptance suggestions

1. Read in this order: `STATUS.md` → this file → `docs/gate3_request_p0c.md`
   → `docs/gate3_analysis_template.md` → policy `§7.9/§7.10/§8` →
   `docs/kda_experience.md` §3/§9 → `docs/phase2_p0c*.md`.
2. Resume the session with the id above and `cd` to the task dir (the
   original cwd is the sibling `indexer-scores-c550`). Treat
   `/home/tk/work_new/data/kda-tasks/prefill-sparse-attn-c550` as the source
   of truth; re-sync to 49152.
3. Do not trust old-container JSON/ratios as a baseline. Re-run the P0c
   module validation and raw operator A/B on 49152 after the window; only
   then run Gate 3. Treat the P0 JIT operator result as withdrawn history.
4. Acceptance: e2e ≥0.5% above the paired A/A band with a valid activation
   proof, §7 evidence complete, cold/warm/JIT regime controlled, and model QA
   passing. If P0c is below 0.5%, record a negative result and change
   direction; do not keep it on the operator-only 28.0×/8.2× win.
5. Ask the coordinator for the window and the permission to install the
   patch in the arm tree; never touch the service or 49300 yourself. If the
   rebuilt entry lacks the subreaper/Z handling, stop and report before
   starting any arm.
