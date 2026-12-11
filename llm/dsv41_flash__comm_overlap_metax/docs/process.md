# Process record — comm-overlap-c550 (timeline, decisions, failures)

Companion to `docs/handover.md`. This is the process record: what was decided,
what command was run, what came back, what failed and how it was corrected.
Times are local (UTC+8) and approximate where the session record does not pin
them; every estimate is labelled. "Old container" = the pre-restart container (port deprecated; 49152 is current)
before the 2026-12-11 restart; "new container" = port 49152.

## 0. Method

The task ran the KDA loop: Gate 0 (deployed baseline / addressability), Gate 1
(Amdahl bound), candidate rounds, then Gate 3 (e2e) when a candidate passed the
operator bar. All GPU work used the task's harnesses; the service was never
started, stopped or signalled by this session. Evidence was written to the
workspace as it was produced, and mirrored to the host while the container
existed.

## 1. 2026-12-10, ~13:45–15:00 — bootstrap and Gate 0/1 (CPU only)

**Decision**: do not code before Gate 0/1. The coordinator's DRAFT figure
(127.91 ms / 105 launches / 20 steps = 6.4 ms/step at 81.3%) had to be
segmented by stage and step before any claim.

Commands/analysis:
- `eval/stage_steps.py` over `/tmp/dsv41-0522/profile-stage-cand/` (8 ranks,
  profile_by_stage, captured 14:20–14:21); `eval/trace_exposure.py` for raw
  exposure with self-tests.
- Findings: 90 MCCL AllReduce calls/step (7 DRAFT + 83 VERIFY); exposed
  2.145 ms/step at bs=15 (9.29% of 23.09 ms TPOT), 0.878 ms/step at bs=1;
  hidden 0.000 ms. The DECODE trace contained 404.3 ms of prefill and a
  profiler-attach stall in the first step; the coordinator's DRAFT number was
  that stall averaged over 20 steps. Raw MCCL sums were 72% prefill.
- Gate 0 and Gate 1 PASS; `docs/gate0.md`, `docs/gate1.md`.

Failures/corrections:
- The report's Gate-1 formula `1 - 1/((1-f)+f/S)` is negative for every S>1;
  the worked rejections use the time-reduction form `f(1-1/S)`. Both recorded
  (`KDA_ISSUES.md` #4); the 1% reject test is unchanged.
- The trace state was a candidate state (indexer env), not the env-off
  baseline; labeled (`KDA_ISSUES.md` #2).

Time: ~1.5 h, no GPU.

## 2. 2026-12-10, 15:00–16:08 — first GPU window (C3 matrix + C6 v1)

**Decision**: sweep the documented MCCL runtime knobs first; if the selector
cannot be moved, build a user-space collective.

Commands/results:
- `bash scripts/mccl_knob_matrix.sh --i-have-slot`: 22 variants at exactly
  153,600 B, graph depth 10, taskset 176-191. Every variant 15.14–15.22 µs;
  `MCCL_DEBUG=INFO` prints `153600 FC Simple 8` in all cases; `MCCL_PROTO`
  and file tuning are parsed but do not override. C3 rejected.
- `MCCL_PROTO=LL` and `MCCL_LL_BUFFSIZE=1 MiB` hung in
  `mxkwCreateQueueBlock` ioctl timeouts (every 10 s); process-group killed;
  documented as unusable (`KDA_ISSUES.md` #3/#16).
- `MCCL_FC_MAX_BLOCKS=64` measured 8.63 µs (apparent 1.76x), but `-c 1`
  reported 72 wrong out-of-place / 59 in-place (repeat 80/62) while the base
  control reported 0. Rejected; correctness must gate every timing
  (`KDA_ISSUES.md` #18).
- C6 v1: workspace port of the MACA SDK vLLM custom allreduce, non-NVLink
  dispatch patched to two-stage RS+AG. Unfenced volatile barrier deadlocked;
  `__stwt`/`__ldcv` variants returned zero; system atomics deadlocked; a
  system fence in the poll loop fixed correctness but cost 52–75 µs; hoisting
  the fence deadlocked. Graph numbers initially used 1 collective/graph
  (68–75 µs), then 10/graph (23.5 µs) — the 1-per-graph numbers were inflated
  by ~45 µs and corrected (`KDA_ISSUES.md` #19).

Time: ~1 h of GPU window plus tool-building; the window ended at 16:08 and the
service restarted at 16:12.

## 3. 2026-12-10, 16:10–18:30 — window churn, GPU hold, leader-block barrier

**Decision**: the 16:10 closure was cancelled, then a GPU hold arrived
(GPU2/GPU4 in use by other tasks). Continue with short occupancy-checked runs;
record `NEED_TP8_SLOT`.

Commands/results:
- Every 8-rank launch was `mx-smi`-checked; several variants were `BUSY_SKIP`ped
  (`fcmltk16`, `minctas8`, `maxp2pch8`, `minp2pch8`, `fcblk128`); ~20 monitor
  attempts before a free window.
- Leader-block barrier (only block 0's 8 threads exchange flags; other blocks
  wait on a device-local sense flag) with the proven release/acquire flag
  protocol: correctness PASS, **23.5–23.8 µs graph at 4 CTAs** (37.9% util,
  0.646x). Barrier-only 128 B = 21.1 µs; data phase ~2.5 µs (~107 GB/s).
  CTA 1/4/8 and fence variants did not move the barrier floor.
- Cost decomposition and hardware reflection written to
  `docs/hw_utilization.md` (profiled C6 kernel: grid 4×512, 76 regs, 0 B SMEM,
  1% est. occupancy, 21.5 µs median; Wiki citations; MCCL queue blocks are the
  decisive missing feature).
- `docs/kda_experience.md` first version written.

Failures/corrections:
- The host was shared with other KDA tasks; the 90-minute exclusive slot did
  not materialize. Later the binding rule narrowed this session to GPU6 only
  (`KDA_ISSUES.md` #21), which blocked all further 8-rank work.
- A false "workspace process" cleanup was avoided by identifying processes via
  their own env (`/proc/PID/environ` matched `MCCL_TUNING_FILE`).

Time: ~2 h elapsed, ~45 min of actual GPU work (estimate).

## 4. 2026-12-10, ~18:30–21:30 — quant-fusion lens and C7 Gate 0/1

**Decision**: with GPU work blocked, use the production trace and the shipping
source to find a boundary-level fusion with a realistic e2e path.

Commands/analysis:
- `eval/prod_trace_adjacency.py` on the rank-0 DECODE trace: 2,170 MCCL kernels;
  1,738 are followed on the same stream by
  `mhc_post_tilelang_split_hidden_kernel` (median 3.01 µs); the steady sequence
  at bs=15 is AR 23.36 → post 6.24 → `_stats_kernel` 13.36 → `_fuse_kernel`
  30.09 → `_per_token_quant_int8` 4.85 µs.
- `eval/prod_trace_perstep.py`: per VERIFY bs=15 step AR 1.507 ms vs
  attributable chain 3.396 ms (2.25×); the 204 quant calls are scaled by the
  measured 1,659/1,659 `_fuse_kernel`→quant successor relation (63/204
  attributable).
- `eval/prod_boundary_shapes.py`: bs=1 vs bs=15 per-call medians; the AR
  changes family (FC8_LL 8.7 µs at bs=1 vs FC8 23.3 at bs=15); `_fuse_kernel`
  is nearly shape-independent (29.5 vs 30.1 µs) → the epilogue has a large
  fixed component.
- Source: `deepseek_v4.py:2544-2578` shows the Blackwell/TP4 fused
  `all_reduce_mhc_norm`; the gate at 3680-3696 requires
  `tp_size == attn_tp_size == 4`, so it is unreachable on C550 TP8. Fast-path
  contract and precision contract recorded.
- `docs/quant_fusion_analysis.md` and `docs/c7_gate01.md` written; C7 Gate 0/1
  PASS (f = 21.2%; e2e bar K_fused ≤ 76.2 µs under the later relaxed rule).
- Corrected an early inference: the measured 153,600 B payload is 15 rows
  (15 × 5120 × 2), not the 60 rows inferred from draft-token counts.

Time: ~2 h CPU.

## 5. 2026-12-10, ~21:30–23:00 — mcoplib source line and C6 one-shot

**Decision**: prepare the mcoplib official-allreduce measurement without a GPU;
build the requested C6 one-shot so the next slot can measure it.

Commands/results:
- Installed mcoplib: `mcoplib-0.4.15+g28d5782.maca3.9.0.31.torch2.10`
  (dist-info; `__version__` None; build MACA 3.9 vs runtime 3.10 warning).
  `torch.ops.sgl_kernel` has no comm ops; `sgl_kernel.allreduce` exports
  `init_custom_ar`, `all_reduce`, `meta_size` (3456), etc.
- Source: `custom_all_reduce.cu/.cuh` = vLLM v0.8.2; no non-NVLink dispatch
  branch for ws>2; SGLang refuses PCIe ws>2; forcing `full_nvlink=1` selects
  `cross_device_reduce_1stage` at 153,600 B. `quick_all_reduce.cu` is entirely
  `#ifdef USE_ROCM`; `mscclpp_allreduce.cu` needs MSCCL++/IB/NVLS and is not
  shipped. Harness `scripts/mcoplib_ar_probe.py` + run wrapper written;
  slot-gated; never run.
- C6 one-shot: `cross_device_reduce_oneshot` added (one-sided readiness,
  direct allgather+reduce, double-buffered inputs replacing the end barrier);
  mode plumbed through the extension and probe; compile-only build
  `scripts/c6_build_only.py` → `BUILD_OK`, `meta_size` 3968 B, device stubs
  for world sizes 4/6/8. Predicted 15–21 µs; not measured.

Failures/corrections:
- The installed package's `__version__` is None; version confirmation must use
  dist-info (`KDA_ISSUES.md` #23).
- A guard-constant slip: prefill payloads in the trace use 5,120 B/token
  (901,120/176 = 12,999,680/2,539), not decode's 10,240; corrected, and
  prefill is now forced to MCCL by phase.

Time: ~1.5 h CPU plus a ~2 min compile.

## 6. 2026-12-10, 23:05–23:32 — acceptance rule change and Gate 3 request

**Decision**: the user changed acceptance: roofline ≥70% is no longer a veto;
e2e ≥0.5% vs the deployed baseline (with QA) is the pass bar; 90-minute
no-operator-improvement rule; OFF-ON-OFF and A/A band.

Actions:
- `docs/gate3_request.md` written: baseline/candidate arms, single switch,
  ≥3 rounds, ablation matrix, exact `bench_e2e.py`/`qa_probe.py` commands,
  expectations via the fixed-skew formula
  `Δe2e = f × (1 − (K+8.1)/23.36)` (AR-only needs K ≤ 13.9 µs; C7 needs
  K_fused ≤ 76.2 µs), rollback, failure handling.
- `candidates.jsonl` updated (C7 design entry, C6 one-shot built-not-run).

Time: ~30 min.

## 7. 2026-12-10 23:32 → 2026-12-11 — Gate 3 windows, policy updates, outage

**Decision**: the Gate 3 windows belonged to other sessions; this task stayed
on standby (no GPU/service), doing CPU-side work and recording policy changes.

Timeline:
- 23:32: Gate 3 window opens, owned by kda-qknorm; this session records the
  window and continues CPU work.
- 2026-12-11 morning: second Gate 3 window (idxmask S2 re-test,
  A/A-1 → S2 → A/A-2, warm 8K GSP). This session stays on standby.
- Policy 12 (activation/coverage, m=8368): trigger was qknorm candidate_005's
  guard covering {4096, 8192, 16384} while the server chunk is 8368. This task
  added `GSP_CHUNK_TOKENS=8368`, phase-forced prefill MCCL, per-(bucket,payload)
  dispatch counters, `[comm-dispatch]` debug markers,
  `eval/shape_coverage.py`, and the §9 activation plan/coverage table. It also
  corrected the prefill payload ratio to the measured 5,120 B/token.
- e2e lessons: benchmark request length ≠ server token count (8192 → 8368,
  +176 ≈2.1%); token trajectories/speculative acceptance length can fake
  throughput. `bench_e2e.py` gained `Total generated tokens`,
  `token_count_match` and `--output-len 1`; `eval/gate3_compare.py` implements
  the A/A band + token check + verdict.
- Policy §5/§5.1a (PID/zombie hygiene): stale pidfile pointing at a `Z` defeated
  `kill -0`; 395 zombies with PID 1 = `sleep inf`; the coordinator patched the
  start entry (Z detection, zombie count, subreaper default
  `SGLANG_USE_SUBREAPER=1`; pidfile = supervisor, service child found by
  `pgrep -f 'python -m sglang.launch_server'`). This task recorded the
  rules, updated its pre-arm checks, and added `docs/gate3_result.md`.
- Policy §7 (evidence contract): freeze manifest, normalized result rows,
  per-request records, OFF-ON-OFF, post-timing execution proof.
  `scripts/freeze_manifest.sh`, `bench_e2e.py --save-requests`,
  `gate3_request.md` §10, `gate3_result.md` templates added.
- Policy §7.9/§7.10 (cold/warm, JIT) and §2.5 (applicability preconditions)
  recorded in the handover and Gate 3 docs.
- Policy §8 (NUMA/OOM): a sibling task's single-node `numactl --membind`
  exhausted node2 and the host OOM killed all processes at ~03:00. This task's
  workspace scan found no membind (taskset only); freeze manifest and pre-arm
  checks now record `numactl --hardware`, cgroup memory.max, `free -g`,
  pressure and `numastat -m`, with a <10% single-node headroom stop rule.
- ~12:18: the pre-restart container became unreachable. All sessions paused; no
  retries, no service/container actions. The old rootfs lost
  `/root/metax_sglang`, `/root/kda-tasks` and the start script; the host
  `evidence/` copy and `/tmp/dsv41-0522/` traces were lost with it.
- New container on **49152**: baseline restored and healthy 16:15; this session
  verified connectivity once, re-synced the task workspace from local (7.8 MB;
  key hashes equal), and confirmed the rebuilt start script has the
  subreaper/zombie logic and no actual membind. Port sweep: all functional
  references to the pre-restart port replaced with 49152 (`AGENT_TASK.md`, `task.yaml`,
  `STATUS.md`, `scripts/remote_kda.sh`); the only remaining match is a
  timestamp field in `analysis/tp0_decode_exposure.json`, not a port.
- Final action: this handover/process pair; no new experiments.

## 8. Reproducible essentials

Gate 0/1 analysis (local trace; CPU):
```bash
python3 -I eval/stage_steps.py runs/run_dev_mccl/prod_decode_rank0.trace.json.gz
python3 -I eval/trace_exposure.py runs/run_dev_mccl/prod_decode_rank0.trace.json.gz \
    --collective-regex 'mcclKernel_AllReduce' --max-nelems 500000 --steps 20
python3 -I eval/prod_trace_adjacency.py runs/run_dev_mccl/prod_decode_rank0.trace.json.gz
python3 -I eval/prod_trace_perstep.py runs/run_dev_mccl/prod_decode_rank0.trace.json.gz \
    --json-out analysis/prod_decode_perstep.json
python3 -I eval/prod_boundary_shapes.py runs/run_dev_mccl/prod_decode_rank0.trace.json.gz \
    --json-out analysis/prod_boundary_shapes.json
```
(The exact CLI of `stage_steps.py`/`trace_exposure.py` is in `--help`; both
were used with the trace path first.)

C6 build/probe:
```bash
# compile only (no GPU work; needs the MACA cu-bridge env)
CUDA_VISIBLE_DEVICES=6 MACA_PATH=/opt/maca-3.10.0 \
  CUDA_HOME=/opt/maca-3.10.0/tools/cu-bridge \
  PATH=/opt/conda/bin:$PATH \
  LD_LIBRARY_PATH=/opt/maca-3.10.0/ompi/lib:/opt/maca-3.10.0/lib:/opt/maca-3.10.0/tools/cu-bridge/lib:/opt/maca-3.10.0/mxgpu_llvm/lib \
  python3 scripts/c6_build_only.py
# 8-rank probes (TP8 slot only; mx-smi check first)
mpirun -np 8 --allow-run-as-root python3 scripts/c6_pcie_ar_probe.py \
  --mode 2stage --sizes 153600 --iters 50 --warmup 10 --graph-iters 10 --num-ctas 4
```
mcoplib probe: `bash scripts/mcoplib_ar_run.sh --i-have-slot` (runs the MCCL
control first, then `full_nvlink=0` and `full_nvlink=1`).

Gate 3: `docs/gate3_request.md` §5 (freeze, OFF/ON/OFF, decision) and §9.3
(pre-arm activation check).

## 9. Failures and corrections index

| # | failure | correction | where |
|---|---|---|---|
| 1 | DRAFT 6.4 ms/step "exposure" | profiler-attach/segmentation; steady DRAFT 0.20 ms | `docs/gate0.md`, KDA_ISSUES #3 |
| 2 | report Gate-1 formula negative for S>1 | use time-reduction form `f(1-1/S)` | KDA_ISSUES #4 |
| 3 | MCCL LL / 1 MiB LL buffer hangs | process-group kill; documented unusable | KDA_ISSUES #3/#16 |
| 4 | FC_MAX_BLOCKS=64 false fast | `-c 1` wrong; rejected | KDA_ISSUES #18 |
| 5 | C6 one-collective-per-graph inflated by ~45 µs | 10/graph; corrected record | KDA_ISSUES #19 |
| 6 | unfenced/system-atomic barriers deadlock or wrong | fence-per-poll + leader block; 23.5 µs | KDA_ISSUES #22 |
| 7 | torch_maca cpp_extension toolchain not found | PATH ninja + CUDA_HOME cu-bridge | KDA_ISSUES #6 |
| 8 | stale pidfile `Z` defeats `kill -0` | patched start, subreaper, zombie counts | KDA_ISSUES #26/#27 |
| 9 | GSP guard missed m=8368 | token-based coverage + phase-forced MCCL | KDA_ISSUES #24 |
| 10 | request length ≠ server tokens | server `#new-token` coverage | KDA_ISSUES #24 |
| 11 | token trajectory/acceptance faked throughput | paired seed + token_count_match + output-len 1 | KDA_ISSUES #25 |
| 12 | single-NUMA membind caused host OOM | no membind, memory snapshots, headroom stop | KDA_ISSUES #28 |
| 13 | old container/rootfs lost | local source of truth, re-sync, 49152 | `docs/handover.md` §2 |

## 10. Time accounting (approximate)

| phase | wall | GPU |
|---|---:|---:|
| bootstrap + Gate 0/1 | ~1.5 h | 0 |
| first GPU window (C3 + C6 v1) | ~1.2 h | ~1 h |
| window churn + leader block + profiling | ~2.5 h | ~45 min |
| quant-fusion + C7 Gate 0/1 | ~2 h | 0 |
| mcoplib source + C6 one-shot | ~1.5 h | 0 (2 min compile) |
| acceptance change + Gate 3 request | ~0.5 h | 0 |
| Gate 3 standby, policy updates, outage/recovery | ~10 h elapsed | 0 |

The dominant cost was not measurement but the shared-host window churn and the
container outage; the most expensive single mistake was the graph-capture
methodology (~45 µs phantom, ~30 min), and the most expensive environment
lesson was trusting a single-NUMA-bound deployment.

## 11. What not to repeat

- Do not time one collective per CUDA graph; use >=10 and report the depth.
- Do not accept a timing without `-c 1`/correctness.
- Do not write shape guards from benchmark request lengths; use server
  `#new-token` (GSP = 8368, prefill = 5,120 B/token).
- Do not mix cold/warm prefix-cache or JIT states in one A/A band; discard a
  full-workload warmup round and check for serving-time compiles.
- Do not run 8-rank work on a shared host without a slot; do not use a
  single-NUMA `membind`.
- Do not trust a pidfile whose PID is `Z`; do not kill zombies or restart the
  container.
- Do not inherit old-container numbers after a container restart.
