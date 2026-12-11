# KDA handover — Claude session → KDA-Pilot (2026-12-11)

Written as the session's last action before the Claude-side KDA uninstall.
No new experiments were started for this document; every number below is from
a local artifact or a recorded command output. Where the old test container
(49459) was lost, the artifact is marked **old-container**.

## 0. Identity and scope

| item | value |
|---|---|
| Claude session resume id | `b613cece-ed45-4f01-a532-ea151933e187` (from transcript `/home/tk/.claude/projects/-home-tk-work-new-data-kda-tasks-router-fuse-v2-c550/b613cece-ed45-4f01-a532-ea151933e187.jsonl`) |
| canonical project dir | `/home/tk/work_new/data/kda-tasks/router-fuse-v2-c550` |
| current task / doc dir | `/home/tk/work_new/data/kda-tasks/decode-attn-c550` (this handover lives here) |
| tasks covered | `router-fuse-v2-c550`, `skip-chunk-tail-c550`, `kda-router2`, `decode-attn-c550` |
| GPU (latest) | GPU3, `CUDA_VISIBLE_DEVICES=3`, `taskset -c 128-143`; decode-attn earlier ran on GPU5/taskset 160-175 (historical) |
| remote | `root@10.140.158.130 -p 49152` (new container; 49459 **deprecated**), key `/home/tk/.ssh/id_rsa_metax` |
| service | remote `127.0.0.1:30000`, 0.5.22 TP8/DP1/EP1; 0.5.21 on 49300 is **off-limits** |
| local policy docs | `/home/tk/work_new/data/e2e_activation_and_coverage.md` (policy 12, §2.5, §5, §5.1a, §7, §7.9, §7.10, §8), `mcoplib_deep_opt.md` (e2e protocol), `special_patterns_brief.md`, `mcflashinfer_hw_brief.md` |

## 1. Current state at handover (verify before acting)

- **Container 49152** was restarted after the 49459 outage/restart; its rootfs
  is **temporary**. `/root/metax_sglang`, `/root/kda-tasks` and
  `start_0522.sh` were lost and are being/have been rebuilt by the coordinator
  from the local `release/v0.5.22` worktree. `/mx-data` (model) persisted.
- The coordinator reported the 0.5.22 baseline **restored and healthy at
  16:15**. The mhcplain window (A/A-1 → E → A/A-2) was running and was told to
  `ACTION=stop` → `e2e_patch --revert` before this handover. **Re-check the
  live state** (`ACTION=status`, `pgrep -f 'python -m sglang.launch_server'`,
  `mx-smi`); do not assume.
- Our task directories were **not re-synced** to the new container at
  handover. The local workspaces are authoritative; remote copies must be
  re-staged from them.
- **Patches/deployment**: no vendor binary was patched. router-fuse-v2's
  integration patch is **not applied** (plan only). decode-attn's union kernel
  was built in the workspace mcFlashMLA on the **old** container (source
  preserved locally; `.so` must be rebuilt). No candidate env is enabled in
  the service by this session.
- This session has **no running remote jobs**. It did not start/stop/signal
  the service, did not touch 49300, and did not restart the container.

## 2. Completed work and conclusions

### 2.1 router-fuse-v2-c550 — fused pre-MoE dispatch chain (Triton)

- Gate 0/1/2 complete; candidate `candidate_000`
  (`two_launch_router_plus_align_quant_v2`) operator-level kernel-vs-kernel
  speedup **1.268–1.522×, weighted 1.4347×**; correctness **35/35 PASS**
  (ids/weights bit-exact, xq exact, small-align exact, generic-align
  per-expert multiset). Formal `run_001` build/validate/benchmark exit 0;
  evidence `runs/run_001/`.
- Frozen hashes (from `runs/run_001/build/manifest.json`):
  `source_sha256=bb673b6d59b9c01b4f01ca199b257163e8a92d889bfe76436169df14b0c99ae8`,
  `binary_sha256=8b5f49418d1e0943b08311ab4189716c1c42f5c5e9a2956e4ac9968b04b1b4a6`.
- C++/cucc escalation `candidate_001` (`run_002`): **REJECT** — 0.974–1.628×,
  fails the 1.03× zero-regression at M=1–2, util 13.6–14.9%.
- Old verdict: REVISE (operator win, 70% util floor missed). The 2026-12-10
  23:05 policy **removed the util floor as a standalone veto** and set the
  e2e bar at ≥0.5% above A/A, so this candidate is reopened.
- Gate 3 request: `router-fuse-v2-c550/docs/gate3_request.md` — **conditional**
  on an env-gated consume-once integration patch
  (`SGLANG_OPT_ROUTE_ALIGN_QUANT_FUSED_V2=1`, default 0).
- e2e: **none run** (no Gate 3 window for this candidate).

### 2.2 decode-attn-c550 — decode attention (sparse MLA + combine)

- Deployed identity: `flash_mla` 1.0.1 prebuilt extension
  `flash_mla_cuda...so`, sha256
  `8047a62d5af1b77ba19960c0d07f1d5ec8fe864d88ac50b211fefcb8c8d517d4`,
  Arch1000/1500/1600 fatbins, sparse decode/prefill; attention core
  **1.922 ms/step = 9.72%** of the 19.77 ms decode step (main 1.491 +
  combine 0.431). Kernel-level config surface REJECT (fixed binary, h_q ∈
  {64,128}, d ∈ {512,576}).
- Candidate `candidate_008` (mcTlass union-KV v1.1, 512-dim sparse): S=4
  premeta **98.0 µs vs deployed 165.5 µs = 1.689×**; host-metadata 150.5 µs =
  1.10×; util 9.66% of the union roofline (no longer a veto). Correctness
  6.02e-5 vs torch on the measured case; S=28 currently returns NaNs; full
  36-shape sweep not done.
- McFlashInfer xcore1500 feasibility Gate 0: **REJECT for source
  replacement** — device is **xcore1004**; an xcore1500 image fails to load
  (`ErrorNoBinaryForGpu`); LDS_TRANS is compiler-gated to xcore1500+;
  McFlashInfer MLA is dense paged MLA (no sparse/topk/sink); LDGBSM runs on
  1004/1000 but semantics unvalidated; swizzle usable; multistage not
  selectable at 64 KiB smem. Only pattern reuse remains; mcTlass proposal
  updated (`mctlass-proposal.md`, "McFlashInfer pattern review").
- Gate 3 request: `decode-attn-c550/docs/gate3_request.md` — **conditional**
  on the env-gated call-site patch (`SGLANG_DSV4_MCTLASS_UNION=1` + optional
  `..._PREMETA=1`) and the full sweep/correctness/graph prerequisites.
- e2e: **none run** for this candidate.

### 2.3 kda-router2 — MoE-chain non-GEMM official-kernel check

- Trace-first (>1% rule): the only MoE non-GEMM operator >1% is
  `moe_sum_reduce` **1.17%** of a 432.1 ms GPU-busy prefill step (5,042.9 µs,
  38 calls × 132.7 µs, grid 10×2539). Router 0.36%, align 0.15%, routed
  silu/clamp 0.38%, stage-2 quant 0.25%, stage-1 quant ≈0.51%, shared-expert
  silu+quant 0.23%; the 3.34% `topk` family is the **indexer**, not the MoE
  gate.
- The deployed kernel is already mcoplib 0.4.15's official
  `moe_sum_reduce_kernel<1,6>` (128-bit `BF16Vec8`, 64-lane warp, WPB=1); it
  runs at the copy bandwidth (M=16384: 1434 vs copy 1429 GB/s; M=2539: 1341
  vs 1329). Official packed-warp variant ≤+1.0%; the dead 32-lane optimized
  variant is 0.138–0.150×. **Negative result, no candidate, no Gate 3.**
- Evidence: `kda-router2/docs/{gate0.md,gate1.md,hardware_utilization.md}`,
  `runs/gate1/sum_reduce_ab.json`.

### 2.4 skip-chunk-tail-c550 — Gate 0 blocker, closed

- The optimization is gated first on `enable_decoder_swa_bounded_replay`; the
  old deployment resolved it **False** in all five recorded launch logs, the
  CLI default is False, and no code/env auto-enables it. The skip env is
  inert; Gate 0 blocker recorded and task closed. Evidence
  `skip-chunk-tail-c550/{STATUS.md,docs/gate0.md}`.

### 2.5 Gate 3 policy/process established this round

- 23:05 acceptance: util floor relaxed; pass = same-script e2e **≥0.5% above
  the A/A band**, plus model QA/full-shape fallback; 90-minute no-gain rule.
- policy 12 (10:30): activation plan + shape coverage table; server-side
  `#new-token` (GSP 8K request 8192 → **8368** server tokens, +176/+2.1%);
  pre-arm activation proof; unactivated arm invalid.
- §7 evidence contract: freeze git SHA/status, start-script sha, patch
  manifest, image/library versions; per-arm normalized row; per-request
  records incl. failures/truncations; OFF-ON-OFF; post-timing dispatch/short
  trace.
- §7.9 cold/warm cache discipline; §7.10 JIT/kernel-cache discipline
  (serving-time Triton compile; per-arm warm-up; same JIT state for OFF/ON).
- §5/§5.1a zombies/subreaper (pidfile = supervisor; service child via
  `pgrep -f 'python -m sglang.launch_server'`; ~19 zombies leaked per stop
  without supervisor; never kill zombies or restart the container).
- §8 memory/NUMA hygiene (no single-node `--membind`; record
  numactl/cgroup/free/pressure; numastat during run; <10% headroom stop).
- Our scripts were audited: no `numactl`/`membind`; only `taskset -c`.

### 2.6 Old-container / JIT status of every number

- All our operator measurements (`run_001`, `run_002`, kda-router2 Gate 1,
  decode-attn union/smoke, McFlashInfer probes) were taken on the **old
  49459** container. Per §7.9/§7.10 and the container restart, **absolute
  timings are not transferable** to 49152. The relative findings (speedup
  ratios, provenance, arch gates) remain useful but must be re-verified on the
  new container with a proper warm-up/JIT regime.
- All our microbenchmarks used explicit warm-up calls (JIT-warm). Service
  traces came from the production service's own warmup. The new container's
  JIT cache is cold: first requests compile Triton kernels (the coordinator
  measured 32 compiles, 2–3 s each, 434 new cache files in an A/A-1) — drop
  that round per §7.10.

## 3. Unfinished work / next steps (exact commands, dependencies, blockers)

### 3.1 Re-stage and freeze on 49152 (do first, outside any window)

```bash
SSH=(ssh -i /home/tk/.ssh/id_rsa_metax -p 49152 -o StrictHostKeyChecking=no root@10.140.158.130)
# re-stage each local task dir (local is authoritative)
for t in router-fuse-v2-c550 decode-attn-c550 kda-router2 skip-chunk-tail-c550; do
  tar -czf - -C /home/tk/work_new/data/kda-tasks "$t" | "${SSH[@]}" "mkdir -p /root/kda-tasks && tar -xzf - -C /root/kda-tasks"
done
# freeze §7 manifest on the NEW container
"${SSH[@]}" 'cd /root/metax_sglang && git rev-parse HEAD && git status --porcelain | head; sha256sum /root/metax_sglang_start_0522.sh; python3 -c "import torch;print(torch.__version__)"; cat /sys/fs/cgroup/memory.max; numactl --hardware | head'
```
Blockers: coordinator must have finished the 0.5.22 redeploy; never run inside
another session's window; no service start/stop by this task.

### 3.2 router-fuse-v2 candidate_000 → Gate 3

1. Implement the env-gated consume-once integration patch (route_quant_handoff
   pattern; three points: stage rows in the V4.1 MoE forward, fused branch in
   `select_experts`, consume in the W4A8 runner; default OFF).
2. Re-verify operator correctness/speed on 49152 GPU3 (the old run_001 was on
   49459): rebuild? (Triton candidate is source; no binary) → validate
   (`eval/validate.py`) and benchmark (graph replay) with warm-up.
3. Submit `docs/gate3_request.md` per policy 12/§7/§7.9/§7.10/§8.
Blockers: patch not written/applied; service window; new-container manifest.

### 3.3 decode-attn candidate_008 → Gate 3

1. Rebuild the union kernel on 49152 from
   `/home/tk/work_new/data/metax/MetaX-MACA/mcFlashMLA` (pinned `82c9f1b` +
   workspace union patch); re-apply the arch-1004→xcore1000 mapping if
   needed; smoke test vs torch.
2. Full 36-shape union sweep (decode bs 1..15, draft 3·bs, verify 4·bs), fix
   S=28 NaNs; fill the frozen `(kind, M)` guard; real-metadata correctness;
   graph capture.
3. Implement the env-gated call-site patch
   (`SGLANG_DSV4_MCTLASS_UNION=1`, optional `..._PREMETA=1`), then Gate 3.
Blockers: kernel not integrated; sweep incomplete/NaN; old-container numbers
must be re-measured.

### 3.4 skip-chunk-tail — only if the parent feature is enabled

- If the coordinator starts a window with `--enable-decoder-swa-bounded-replay`
  **and** `MX_ENABLE_DSV41_SKIP_INTERMEDIATE_CHUNK_TAIL=1`, re-run Gate 1
  (operator-level skipped-work measurement) and Gate 2 (chunk boundary, stale
  tail). Otherwise the task stays closed at the Gate 0 blocker.

### 3.5 kda-router2 — closed, no next step

- Negative result; the only structural idea (weighted top-k sum fused into the
  down-GEMM epilogue) is a GEMM-side change, out of that task's scope.

## 4. Key files, evidence paths, hashes

| task | artifact | path / hash |
|---|---|---|
| router-fuse-v2 | formal run | `router-fuse-v2-c550/runs/run_001/` (build/validate/benchmark); source `bb673b6d…9ae8`, binary `8b5f4941…4a6` |
| router-fuse-v2 | C++ escalation | `runs/run_002/`; binary `f080961b…` (truncated in STATUS) |
| router-fuse-v2 | candidate/evidence | `src/candidate.py`, `src/cpp/raq.cu`, `candidates.jsonl`, `benchmark.csv`, `docs/{gate0,gate1,results,hardware_utilization,kda_experience,gate3_request}.md` |
| decode-attn | Gate 0/1/results | `docs/{gate0,gate1,results,dispatch-table.md,hw-reflection.md,mctlass-proposal.md,gate0-mcflashinfer.md,gate3_request.md}` |
| decode-attn | union/KV evidence | `runs/mctlass_union/ours{,_nofill_s4,_nofill_s6,_s1,_s2,_s14,_s28}.json`, `runs/mctlass_smoke/`, `runs/triton_proto/` |
| decode-attn | McFlashInfer probes | `runs/mcflashinfer_gate0/{arch_*,trans_*,bsm_*,device}.log`; deployed `flash_mla` sha256 `8047a62d…d517d4` |
| kda-router2 | Gate 0/1 | `docs/{gate0,gate1,hardware_utilization}.md`, `runs/gate1/sum_reduce_ab.json`, `docs/gate0/moe_nongemm_{extend,decode}.json`, `ref_trace/*.gz` |
| skip-chunk-tail | Gate 0 | `STATUS.md`, `docs/gate0.md`, `docs/gate0/trace_extend_tp0.json`, `ref_trace/*.gz` |
| session | experience report | `decode-attn-c550/docs/kda_experience.md` (625 lines) |
| policy | activation/evidence | `/home/tk/work_new/data/e2e_activation_and_coverage.md`; `mcoplib_deep_opt.md` |

## 5. Risks and prohibitions

1. **Never start/stop/signal the 0.5.22 service**; the coordinator owns
   windows. 49300 (0.5.21) is off-limits. 49459 is dead; use 49152.
2. **Container rootfs is temporary**: `/root/metax_sglang`, `/root/kda-tasks`,
   start script can vanish on restart; `/mx-data` persists. Re-stage and
   re-freeze after any restart; never treat remote-only state as durable.
3. **Old-container data invalid**: do not mix 49459 absolute timings with
   49152; re-measure with the same harness and warm-up.
4. **policy 12**: pre-arm activation proof (env/counter/maps/service-child
   pid/#new-token); an unactivated arm is invalid; baseline must show 0 hits,
   candidate must hit the expected shapes.
5. **§7.9 cold/warm**: same `CACHE_FLUSH`, warmup count (8k=15, bs1=2), seed,
   concurrency, rounds per arm; record cache hit rate; don't compare cold
   baseline with warm candidate.
6. **§7.10 JIT**: drop the first full-workload round after each service
   start; confirm no `Triton kernel ... took ... to compile after serving
   started` in the measured round; OFF and ON arms need the same JIT state.
7. **§8 NUMA/OOM**: no `numactl --membind=<single node>`; record
   `numactl --hardware`, cgroup `memory.max`, `free -g`,
   `/proc/pressure/memory`; `numastat -m` / `numastat -p <server_pid>` during
   the run; stop at <10% single-node headroom; after a host OOM audit
   container/49300/zombies/GPU/tree first.
8. **Zombies/subreaper**: pidfile = supervisor PID; service child via
   `pgrep -f 'python -m sglang.launch_server'`; `ACTION=status` before/after
   each arm; `ACTION=stop` before `ACTION=start`; never kill a Z pid, never
   kill zombies, never restart the container from a session; record zombie
   deltas.
9. **No KDA-Pilot installation** and no new experiments before the
   coordinator's go; do not modify the deployed tree or vendor binaries.

## 6. Resume/acceptance suggestions for KDA-Pilot

1. Read this handover, then `STATUS.md` and `docs/process.md`; verify the live
   container/service state before trusting any "current" section.
2. Re-stage the local task dirs and re-freeze the §7 manifest (git SHA/status,
   start-script sha, image/library versions); the old manifest is void.
3. Re-run the operator harnesses on 49152 with JIT warm-up; treat the old
   absolute numbers as historical only; re-confirm the relative findings
   (router fusion ratio, union-KV ratio, sum-reduce roofline).
4. Before any Gate 3: complete the integration patch, policy-12 activation and
   coverage table, §7 evidence fields, §7.9/§7.10 regime, §8 memory checks.
5. Judge only with paired same-seed/token-identical arms and OFF-ON-OFF; pass =
   e2e Δ ≥0.5% above the A/A band **and** complete evidence; otherwise record
   a negative and switch direction.
6. Ask the coordinator for windows; never start/stop the service yourself; keep
   `STATUS.md` updated per round and write reusable numbers back to the main
   report.
