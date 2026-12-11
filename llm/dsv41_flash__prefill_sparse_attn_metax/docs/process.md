# Process log — `prefill-sparse-attn-c550`

Purpose: record the actual working process — decisions, commands, results,
failures and corrections, approximate cost — not only the conclusions.
Written at handover (2026-12-11 17:48) from the local task files, the
retained evidence and the session transcript. Times are from file mtimes and
coordinator notices unless marked approximate; no instrumented timekeeping
was used.

## 0. Environment and ground rules

- Task dir: `/home/tk/work_new/data/kda-tasks/prefill-sparse-attn-c550`.
- GPU: **GPU7 only**, `CUDA_VISIBLE_DEVICES=7`, `taskset -c 192-207`; before
  every run `mx-smi` must show GPU7 with no process and 0% util.
- Service: 0.5.22 is coordinator-owned; this task never starts/stops/signals
  it and never touches port **49300**. The served endpoint is remote
  `127.0.0.1:30000`.
- SSH: initially 49459; the 49459 container was lost at 12:18 on 2026-12-11
  and replaced by the **49152** container. 49459 is deprecated.
- KDA loop: Gate 0 identity/addressability → Gate 1 Amdahl → Gate 2 shape
  sweep/dispatch → Gate 3 e2e; operator-level kernel-vs-kernel acceptance.
- Acceptance changes during the session:
  - roofline ≥70% was relaxed (no standalone veto);
  - the 90-minute rule: if no operator-level gain, a candidate e2e ≥0.5%
    counts as success; otherwise record a negative result and change
    direction;
  - Gate 3: single-switch baseline vs candidate, A/A noise band, ≥3 rounds,
    paired same seed/token-identical outputs, e2e ≥0.5%.
- Later policies added: activation/coverage (policy 12), test evidence
  contract (§7), cold/warm cache (§7.9), JIT cache (§7.10), memory/NUMA
  hygiene (§8), zombie/subreaper rules.

## 1. Timeline

| when (approx) | phase | action / decision | command / evidence | result |
|---|---|---|---|---|
| 2026-12-10 19:36 | assignment | Read `AGENT_TASK.md`, `task.yaml`; task is Gate 0 for the prefill sparse-attention path | `AGENT_TASK.md` mtime 19:36 | Gate 0 focus fixed |
| 19:36–20:06 | Gate 0 | Trace-first identity: scan the production trace, extract kernel names/launch args/stage bins; read the `flash_mla` wheel and call chain | trace `runs/run_dev_gate0/trace/1796883584.064799-TP-0-DECODE.trace.json.gz`; `flash_mla_interface.py:392-489` | `sparse_attn_global_fwd_kernel<...>`; 80 launches; 87.7588 ms; binary sha256 captured (`docs/gate0.md`) |
| 20:02 | Gate 0 | Binary identity + probe reproduction | `runs/run_dev_gate0/binary_identity.txt`; `python scripts/probe_prefill.py` | 174.8/2101.2 µs vs trace median 176.1/2097.7 (within 0.7%) |
| 20:06 | Gate 0 | topk 512-vs-640 timing sweep; all-valid hint; dense threshold/Q8KV8 audit | `python scripts/probe_topk.py`; `inspect.signature(flash_mla.flash_mla_sparse_fwd)`; source grep | topk=640 (512: 145.7/1741.2 µs); hint exposed but no-op (2100.4 vs 2101.8, bitwise equal); dense threshold DSA-only; Q8KV8 SM90-CUDA-only → **REJECT** |
| 20:06–20:42 | deliverables | Hardware utilization/roofline reflection and Gate 1 note | `docs/hardware_utilization.md`, `docs/gate1.md` | 37.6% of compute roofline; 20.5% HBM; 25% occupancy; Gate 1 not reached |
| 20:42 | re-scope | Phase 2 re-scope: prefill selection/writeback; priorities P0 → P0b → P2 → research | coordinator brief `docs/nv_topk_prefill_findings.md`; STATUS re-scope 20:45 | P0 consume JIT first |
| 20:42–22:32 | P0 | P0 consume JIT full-shape A/B: 60-call, 56-call, edge, NaN; profiler/wall/per-call | `python scripts/p0_consume_ab.py --shapes report56 --time --out runs/run_dev_probe/p0_consume_ab56*.json`; `--edge`, `--nan` | 60 calls 47.84→18.08 ms (2.65×); 56 calls 43.27→16.86 ms (2.57×; first run 21.01 ms / 2.08×); CPU 4.13×; GPU 5.83×; 56/56 set-equal; 280/280 `among_jit`; edge 10/10; NaN 3/3 |
| 20:42 | P0b | Tile-level publish: `amax8_varlen(topk=0)` + `topk_transform_ragged_v2` | `python scripts/p0b_publish_ab.py --out runs/run_dev_probe/p0b_publish_ab.json` | 5.83→0.212 ms (28.7× vs torch; 16.1× vs JIT-per-request); 0 bad rows |
| 22:32 | P0c/P2/research | AOT alternative, `write_prefill` fallback, LiteTopK Gate 0 | `docs/phase2_p0c.md`, `docs/phase2_p2.md`, `docs/phase2_research_litetopk.md`; P0c harness `scripts/p0c_publish_fast_topk_ab.py` | P0c 28.0×/8.2×; P2 8.07× fallback-only; LiteTopK NOT APPLICABLE |
| 22:32–23:32 | Gate 3 prep | First Gate 3 request (P0 JIT env-only), analysis template/analyzer; acceptance updated 23:05–23:15 | `docs/gate3_request_p0.md`, `docs/gate3_analysis_template.md`, `scripts/gate3_analyze.py` | request ready; strict activation not yet enforced |
| 23:32 | window 1 | Gate 3 window by `kda-qknorm`; this task standby | coordinator notice | no GPU/service action; no data |
| 2026-12-11 01:41 | window 2 | Gate 3 window by `kda-idxmask`; e2e lessons: GSP m=8368, token trajectory/acceptance | coordinator notice | standby; policy corrections recorded |
| 10:15 | S2 window | S2 retest window `kda-idxmask` A/A-1 → S2 → A/A-2, warm 8K GSP | coordinator notice | standby; no GPU/service |
| 10:30 | policy 12 | Activation/coverage policy: enable method, activation proof, serving shape from `#new-token`, fallback/counters; m=8368 not 8192 | `task.yaml`, STATUS top, Gate 3 request/template/analyzer | policy added; qknorm case (guard only 4096/8192/16384) cited |
| 10:40 | experience | User asked for `docs/kda_experience.md` (KDA experience, ≥8 cases, wiki review, mcoplib/McFlashInfer, suggestions) | `docs/kda_experience.md` | first version 447 lines; later expanded to 536 lines/19 cases |
| ~11:00 | S1 crash | S1 service crash during the P0 JIT arm; pidfile PID became `Z`; JIT env banned; old Gate 3 withdrawn | coordinator notice; STATUS; `docs/gate3_request_p0.md` WITHDRAWN | P0 JIT candidate dead; pivot to AOT publish |
| 11:25 | P0c | CPU-side P0c implementation: module, `dense_blocks.py` call, `environ.py` EnvBool; range guard, torch fallback, `_AOT_PUBLISH_STATS`; patch verification | `src/phase2_p0c_aot_publish.py`; `patches/p0c_aot_publish.patch`; `git apply --check`, `patch -p1 --dry-run` | patch applies; candidates updated `IMPLEMENTED_CPU_PENDING_GPU` |
| 11:30 | lifecycle | Subreaper supervisor default `SGLANG_USE_SUBREAPER=1`; pidfile = supervisor, service child via `pgrep`; stop leaks ~19 zombies before | coordinator notice; policy §5.1a | task.yaml/STATUS/Gate 3 request/template/experience §3.16 updated |
| ~12:00 | evidence contract | Policy §7: freeze manifest, normalized rows, per-request records, OFF-ON-OFF, post-timing dispatch | coordinator notice; policy §7 | request/template/analyzer updated; experience §3.17 |
| 12:18 | outage | 49459 container unreachable (ping/TCP fail); 49300 open and untouched; all sessions paused; mhcplain paused | coordinator notice | remote operations stopped; no data |
| ~15:00 | restart | New container on SSH 49152; temporary rootfs lost `/root/metax_sglang`, `/root/kda-tasks`, `start_0522.sh`; 0 zombies, 8 GPUs, `/mx-data` present; coordinator redeployed release/v0.5.22 | coordinator notice | local task dir becomes source of truth; patch/validation wait |
| 16:15 | recovery | 49152 0.5.22 baseline healthy; mhcplain window A/A-1 → E → A/A-2 occupies 8 GPUs; other sessions CPU-only; 49459 deprecated | coordinator notice | this task CPU-only; GPU7/sync deferred |
| ~16:20 | memory rule | Host OOM (~03:00) from task `kezengxiang-...` single-NUMA membind; policy §8: no membind, preflight/runtime numastat, 10% headroom, OOM audit | coordinator notice; policy §8 | task.yaml/STATUS/request/template/analyzer/experience §3.19 updated |
| ~16:25 | port audit | `grep -rIn 49459` over task dir; check remote wrappers | local grep; `task.yaml host_port` | no executable 49459 in this task; port 49152; no remote wrapper; STATUS line added |
| 17:48 | handover | Write `docs/handover.md` and this file; no new experiment | this document | HANDOVER_DONE |

## 2. Decisions and rationale

### 2.1 Gate 0 REJECT

The entry is a prebuilt `flash_mla` binary with 13 semantic arguments; the
kernel template variants are compile-time instantiations. No user-accessible
kernel/split/tile/config key exists. The only route envs are v1/v2 selection
(`MX_OPT_DSV4_PREFILL_ATTN`, `SGLANG_OPT_FLASHMLA_SPARSE_PREFILL`), the
Q8KV8 precision route (off; changes KV numerics), and a debug log. The DSA
dense threshold is not read by DSV4. Therefore no legal operator candidate
existed; Gate 0 REJECT was the correct close.

The topk sweep was necessary because a local V4-Flash dummy config said 512
while the deployed V4.1 runs 640. Timing (512: 145.7/1741.2 µs; 640:
174.8/2101.2 µs; trace median 2097.7) proved 640; the kernel pads topk to a
multiple of 64/128.

### 2.2 Phase 2 order

P0 consume was the largest hotspot (29.0 ms CPU + 13.6 ms GPU on the 0.5.21
profile), so it went first. P0b was structural borrowing from nv
`fast_block_topk` (SM90-only opt-in, not nv's default SM100 path); it was
measured but not submitted. P2 was demoted after the brief correction:
`write_prefill` only affects the torch fallback/full_topk; the default
DeepGEMM path uses `data.write_selection` (`scoring.py:140-151`). LiteTopK
was closed after the Gate 0 applicability check (DSA fp8/SM100; int8
DeepGEMM cannot fuse the threshold).

### 2.3 P0 JIT withdrawal and P0c pivot

The P0 JIT candidate was operator-fast (2.57× wall, 4.13× CPU, 5.83× GPU)
but the S1 service crashed during its arm; the coordinator banned
`SGLANG_OPT_DSV4_CAND_TOPK_JIT`. The old Gate 3 request was withdrawn. P0c
uses the vendor AOT `torch.ops.sgl_kernel.fast_topk` (TopK=2048) for the
**publish** path only, which avoids the banned JIT consume path. Its scope is
honest: publish is ~1.0 ms CPU/step; the 29.0 ms consume hotspot (k=512)
remains unaddressed.

### 2.4 Why the policy work mattered

The m=8368 activation failure (a qknorm candidate guarded only at
4096/8192/16384) showed that an e2e arm can look valid while the candidate
never runs. Policy 12, the §7 evidence contract, cold/warm §7.9 and JIT
§7.10 were added to prevent exactly this class of false positive. The
subreaper/pidfile change showed that even the activation check can inspect
the wrong process. The §8 NUMA rule came from a host OOM that killed all
processes. These are now part of the handover contract, not optional advice.

## 3. Failures and corrections (with cost)

| failure | symptom | correction | cost |
|---|---|---|---|
| index_topk 512 vs 640 | local dummy config said 512; trace timing implied 640 | timing sweep at both shapes; 640 matched trace; recorded kernel padding rule | ~15 min |
| all-valid hint assumed internal | compaction summary said hardcoded; installed wrapper exposes `indices_all_valid_per_q` | `inspect.signature` + `flash_mla_interface.py:392-489`; measured no-op (2100.4 vs 2101.8 µs, bitwise equal) | ~5 min |
| P0c bandwidth accounting | first harness printed 3960.6/1727.0 GB/s | used logits width instead of block-max key width; fixed `bytes = total*(nkeys+2048)*4` → 1153.2/232.7 GB/s | ~10 min |
| tie-boundary correctness | first 128K P0c run `p0b_bad=1 fast_bad=1` | row was a k=2048 boundary tie; added `value_multiset_equal` on selected block-max values; final 0 bad rows | ~10 min |
| wall outlier | first 56-call JIT wall median 21.01 ms (2.08×) vs rerun 16.86 ms (2.57×) | CPU/GPU ratios stable; report both runs; rerun policy | ~5 min |
| JIT vs AOT `fast_topk` name collision | two different `fast_topk` symbols | JIT wrapper (`kernels/ops/attention/fast_topk.py`, k=512/2048) vs AOT `torch.ops.sgl_kernel.fast_topk` (k=2048, `common_extension.cc:142`); `fast_topk_v2` asserts 2048 | ~5–10 min |
| S1 crash / JIT ban | service crash during the P0 JIT arm; pidfile PID `Z`; start refused | env banned; old Gate 3 withdrawn; P0c AOT replacement; zombie-aware start patched | window lost; no e2e |
| m=8368 activation | benchmark 8192 arrived as server m=8368; a candidate guard covered only 8192 | policy 12: serving shape from `#new-token`; coverage table; baseline zero/candidate positive activation proof | ~30 min policy/docs |
| zombie pidfile / PID 1 | S1 PID 431653 was `Z` (PPID=1); `kill -0` returns success; start refused while GPU/port free | entry reads `/proc/<pid>/stat`, removes stale pidfile; status prints `== zombies ==`; never kill Z; 395 zombies; PID 1 is `sleep inf` | ~10 min docs + policy |
| subreaper pidfile semantics | after `SGLANG_USE_SUBREAPER=1`, pidfile is the supervisor; `/proc/<pidfile>/environ\|maps` would inspect the wrong process | service child via `pgrep -f 'python -m sglang.launch_server'`; `ps --ppid`; fallback `SGLANG_USE_SUBREAPER=0`; docs/template updated | ~10 min |
| 49459 outage / rootfs loss | ping/TCP 49459 failed at 12:18; 49300 stayed up; restart lost `/root/metax_sglang`, `/root/kda-tasks`, start script | pause all remote ops; wait; new 49152; local task dir source of truth; re-freeze Gate 3 manifest | window paused; no data |
| host OOM / single-NUMA membind | host kernel OOM killed all processes ~03:00; node2 exhausted by a single-NUMA-bound task | policy §8: no membind; preflight/runtime numastat; 10% headroom; OOM audit; task scripts audited (no `numactl`) | ~15 min docs |
| cold/warm and JIT pollution | mhcplain A/A-1 was polluted by serving-time Triton compiles; cache hit rates differ by regime | policy §7.9/§7.10: same regime per arm; discarded exact-workload warmup; record compile counts/cache files; middle OFF as primary baseline | policy rework; no direct run |
| not observed | `curl` missing; service VMM crash | did not occur in this task; no evidence path; recorded as not observed, not confirmed | — |

## 4. Time accounting (approximate)

| block | span | notes |
|---|---|---|
| Gate 0 identity/probe/reflection | 19:36–20:42 (2026-12-10) | trace, probe, topk sweep, hardware docs |
| Phase 2 operator work | 20:42–22:32 | P0/P0b/P0c/P2/LiteTopK harnesses |
| Gate 3 prep + window standby | 22:32–01:41+ | request/template/analyzer; windows owned by qknorm/idxmask |
| Policy/experience/implementation | 2026-12-11 10:15–12:18 | activation, experience, P0c implementation, subreaper, evidence contract |
| Outage/recovery/port/NUMA docs | 12:18–17:48 | remote paused; CPU-only policy work |
| Handover | 17:48 | this document + handover |

The session was dominated by standby during coordinator windows and by the
outage; the active operator runs were relatively short (seconds to minutes
each) and are recorded in the JSON evidence.

## 5. Reproducible steps

### 5.1 Environment (remote GPU7, after the window)

```bash
# Example; the exact MACA paths are in the deployment start script.
export CUDA_VISIBLE_DEVICES=7
export MACA_PATH=/opt/maca-3.10.0
export LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:\
/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib
export PYTHONPATH=/root/metax_sglang/python
mx-smi   # GPU7 must show no process, 0% util
```

### 5.2 Gate 0 probes

```bash
python scripts/probe_prefill.py          # writes /tmp/prefill_sparse.json
python scripts/probe_topk.py             # topk 512 vs 640 timing
```

Trace identity: scan the gzipped Chrome trace for
`sparse_attn_global_fwd` launches and stage annotations; compare with the
probe. The binary hash is in `runs/run_dev_gate0/binary_identity.txt`.

### 5.3 Operator harnesses

```bash
python scripts/p0_consume_ab.py --shapes report56 --time \
  --out runs/run_dev_probe/p0_consume_ab56.json
python scripts/p0_consume_ab.py --edge --out runs/run_dev_probe/p0_edge_ab.json
python scripts/p0_consume_ab.py --nan  --out runs/run_dev_probe/p0_nan_ab.json
python scripts/p0b_publish_ab.py --out runs/run_dev_probe/p0b_publish_ab.json
python scripts/p0c_publish_fast_topk_ab.py --case both \
  --out runs/run_dev_probe/p0c_publish_fast_topk_ab.json
python scripts/p2_write_prefill_ab.py --out runs/run_dev_probe/p2_write_prefill_ab.json
```

The P0c harness prints torch/P0b/AOT wall, CPU, GPU and op bandwidth; the
P0b path is 5–6% faster but uses the in-tree JIT transform. The P0c harness
uses a tie-aware value-multiset comparison.

### 5.4 Patch verification and module validation

```bash
git -C /home/tk/work_new/metax_sglang apply --check \
  /home/tk/work_new/data/kda-tasks/prefill-sparse-attn-c550/patches/p0c_aot_publish.patch
# after syncing to 49152 and after the window:
CUDA_VISIBLE_DEVICES=7 taskset -c 192-207 \
  PYTHONPATH=/root/kda-tasks/prefill-sparse-attn-c550/worktree/python \
  python scripts/p0c_module_validate.py --tree .../worktree --case both \
  --out runs/run_00X/p0c_module_validate.json
```

### 5.5 Gate 3 reduction

```bash
python scripts/gate3_analyze.py --input runs/run_00X/gate3.json \
  --out runs/run_00X/gate3_analysis.json
```

The analyzer enforces activation (policy 12) and the §7/§8 evidence block;
missing evidence fails unless `--allow-missing-evidence` is used for a legacy
input. Present-but-invalid records (non-alternating order, dispatch hits
wrong, single-node headroom <10%, `oom_kill=true`) never pass.

### 5.6 Sync to 49152 (after the window)

```bash
cd /home/tk/work_new/data/kda-tasks/prefill-sparse-attn-c550
tar --exclude=runs --exclude=.git --exclude='__pycache__' --exclude='*.pyc' \
    -czf - . | ssh -i /home/tk/.ssh/id_rsa_metax -p 49152 \
    root@10.140.158.130 \
    "mkdir -p /root/kda-tasks/prefill-sparse-attn-c550 && \
     tar -xzf - -C /root/kda-tasks/prefill-sparse-attn-c550"
```

## 6. Evidence index

- Gate 0/1: `docs/gate0.md`, `docs/gate1.md`, `docs/hardware_utilization.md`,
  `runs/run_dev_gate0/` (trace, binary identity).
- Phase 2: `docs/phase2_p0.md`, `phase2_p0b.md`, `phase2_p0c.md`,
  `phase2_p0c_impl.md`, `phase2_p2.md`, `phase2_research_litetopk.md`;
  `runs/run_dev_probe/*.json`; `candidates.jsonl`.
- Gate 3: `docs/gate3_request_p0c.md`, `docs/gate3_analysis_template.md`,
  `scripts/gate3_analyze.py`; `docs/gate3_request_p0.md` is WITHDRAWN.
- Policy/experience: `STATUS.md`, `task.yaml`, `docs/kda_experience.md`.
- Handover: `docs/handover.md` (identity, current state, commands, risks).

## 7. Handover pointer

Continue from `docs/handover.md` §0–§6. The key constraint is that the
0.5.22 service is coordinator-owned and the current `mhcplain` window uses
all 8 GPUs; do not run GPU or service operations until the coordinator gives
the go on 49152. The local task dir is the source of truth because the remote
`/root/kda-tasks` was lost with the old container.
