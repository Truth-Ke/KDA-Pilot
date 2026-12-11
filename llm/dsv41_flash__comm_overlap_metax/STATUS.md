# STATUS — comm-overlap-c550 (MCCL AllReduce exposure, decode)

Updated 2026-12-10 after the open GPU window (the 0.5.22 service was stopped
throughout; this task never started/stopped/signalled it). **State: Gate 0
PASS, Gate 1 PASS. The deployed MCCL kernel is 15.17–15.18 µs at the bs=15
payload (58.6–58.7% of the 8.9 µs launch floor), below the binding 70% floor.
The complete runtime candidate (C3; 22 variants: LL/LL128, Ring/Tree, LL
buffers, file tuning, TP8 ring mode, cacheable/P2P/link-sync/Simple) was
measured and rejected: every variant ties at 15.14–15.22 µs, and MCCL debug
shows the selector fixed on `153600 FC Simple 8` (MCCL_PROTO and the tuning
table are parsed but do not override the FC kernel). The C6 barrier-aware
prototype was built and measured (workspace port of the MACA SDK vLLM custom
allreduce with a leader-block barrier, patched for PCIe + system-scope fences,
10 collectives per CUDA graph to match the acceptance harness): correctness
passes, but 23.5 µs/call = 37.9% util and 0.646x vs MCCL. The two cross-PCIe
barriers cost ~21 µs alone (~10.5 µs each) while the data phase is ~2.5 µs;
that is the precise blocker. No candidate reaches 70%; the task remains open
per the binding rule.** **Acceptance updated 2026-12-10 23:05–23:15:** the
roofline ≥70% floor is relaxed to a reported metric; the pass bar is e2e
≥0.5% vs the deployed baseline with QA equivalence (Gate 3 request:
`docs/gate3_request.md`), under the 90-minute no-operator-improvement rule.
On 2026-12-10 the C6 line was extended with the
requested one-shot variant (`cross_device_reduce_oneshot`: one-sided readiness,
direct allgather+reduce, double-buffered inputs in place of the end barrier):
implemented and **compiled** (`BUILD_OK`, `meta_size` 3968 B, kernel
instantiated for `<__maca_bfloat16, 8>`) but **not run** — it is an 8-rank
collective and this session owns GPU6 only. Predicted band from measured
parameters: 15–21 µs depending on the one-way publication latency; the
measurement protocol and the vendor-integration option are in
`docs/results.md` §3d-3/§3d-4.

**GPU ownership rule (binding, updated 2026-12-10): this session owns GPU6
only (`CUDA_VISIBLE_DEVICES=6`, taskset 176-191). Before every run, `mx-smi`
must show GPU6 free (no process, 0% util); if busy, wait. Never use another
GPU; never stack processes on one GPU. The 0.5.22 service stays stopped and is
never started/stopped/signalled.** GPU6 was verified free at the time of this
update (0% util, 858 MiB baseline, no process); no run was launched.

Under this rule the remaining TP8 measurements — the full shape sweep, 8-rank
`-c 1` precision, and any re-measurement of the C6 prototype — **cannot run**:
they require all 8 GPUs. The earlier `NEED_TP8_SLOT: 90` request was satisfied
on 2026-12-10 for the runtime matrix; any further TP8 work needs a new
coordinator-announced 8-GPU slot. The task remains open below the 70% floor.

**2026-12-11 — container restored: new SSH 49152, baseline healthy; mhcplain
window active.** The pre-restart container port is deprecated (dead; use
49152). The
new container `root@10.140.158.130 -p 49152` (key unchanged) has the 0.5.22
baseline restored and healthy as of 16:15 (coordinator). The current window
belongs to **mhcplain** (A/A-1 → E → A/A-2) and the service occupies all 8
GPUs; this session stays **CPU-side only: no GPU jobs, no service
start/stop/signal, no probes**. Host check:
`kezengxiang-muxi-dsv41-flash-w4a8-8card5-copy-worker-0`, kernel 5.15, 256
CPUs, 755 GB RAM (298 GB available), `/root/metax_sglang` and `/root/kda-tasks`
restored, patched entry `/root/metax_sglang_start_0522.sh` present (15:49). The
remote task workspace was re-synced from local after the restart;
`scripts/freeze_manifest.sh` is deferred until the mhcplain window closes (no
extra Python/CPU load during their A/A).

**HANDOVER_DONE 2026-12-11** — `docs/handover.md` (326 lines) and
`docs/process.md` (311 lines) written; KDA work handed to KDA-Pilot; no new
experiments started; the service was not touched by this session.

**2026-12-11 — port sweep.** All references to the pre-restart container port
were replaced with `49152` (`AGENT_TASK.md`, `task.yaml`, `STATUS.md`,
`scripts/remote_kda.sh`); the functional SSH port defaults to 49152. The only
remaining match for the old port digits is a timestamp field in
`analysis/tp0_decode_exposure.json` (`ts_us`), not a port; the measured file is
left untouched.

Recovery checklist (execute only after go):

1. Recreate `/root/kda-tasks/comm-overlap-c550` from this local workspace (the
   host mirror was lost; local is the source of truth).
2. Run `scripts/freeze_manifest.sh` in the new container and verify
   torch/MACA/mcoplib versions (the image may differ).
3. Verify the rebuilt start script carries policy §5/§5.1a (zombie-state check,
   zombie count in status, subreaper default) and that the source-tree copy is
   not used.
4. Treat old-container evidence as old-container evidence: Gate 0/1
   (2.145 ms/step, f=9.29%) and every C3/C6/C7/mcoplib measurement must be
   re-validated on the new baseline (policy §7.1: a restart is a new
   experiment).
5. Re-request the TP8 slot (`NEED_TP8_SLOT: 45`) after the baseline is rebuilt.

Evidence lost with the rootfs: the host mirror
`/root/kda-tasks/comm-overlap-c550/` (docs/scripts/evidence) and
`/tmp/dsv41-0522/` traces. Local survivors: the full local workspace (docs,
candidates, STATUS, KDA_ISSUES, src, scripts, eval, analysis JSONs),
`runs/run_dev_mccl/prod_decode_rank0.trace.json.gz`, and the C6 probe profile
(`rank0_c6_trace.json`, `mxsmi_during_profile.txt`); the full 8-rank trace set
and the host `evidence/` copy are gone.

**Memory/NUMA hygiene (policy §8, 2026-12-11, immediate).** A host kernel OOM
at ~03:00 killed all processes; a sibling task
(`kezengxiang-muxi-dsv41-flash-w4a8-8card5-worker-0`) bound memory to a single
NUMA node and exhausted node2. Rules: no `numactl --membind=<single node>` in
the service or the bench. This workspace's scan is clean: no
`numactl`/`membind` anywhere; all GPU harnesses use `taskset -c 176-191` (CPU
affinity only). Before the service, record `numactl --hardware`,
`/sys/fs/cgroup/memory.max`, `free -g`, `/proc/pressure/memory`, `numastat -m`
in `docs/gate3_result.md`; during the run record `numastat -m` and
`numastat -p <server_pid>` and stop adding load when a single node's headroom
is <10%; host OOM signs (`dmesg` oom-kill) mean stop the arm, keep the logs and
report. After a host OOM, audit the container/0.5.21 (read-only; 49300
untouched)/zombies/GPU/ports/tree before any service restart. If single-node
binding cannot be relaxed, do not run the 8-GPU TP8 baseline in that
environment. The pre-restart port is dead; new SSH 49152. During the mhcplain
window this session does CPU-side work only (no GPU, no service actions); GPU
stages wait for a coordinator window.

**Gate 3 windows (2026-12-10 23:32 kda-qknorm; 2026-12-11 idxmask S2 re-test:
A/A-1 → S2 → A/A-2, warm 8K GSP).** Those sessions run the 0.5.22 start/stop
and the bench. This session is on **standby: no GPU jobs, no service control,
CPU-only docs/analysis** until the coordinator announces the window end.
Two e2e lessons recorded and implemented:
(1) the GSP actual chunk is **m=8368, not 8192** — `GSP_CHUNK_TOKENS` in
`src/comm_dispatch.py` (token count m=8368; prefill forced to MCCL by phase) with regression test;
(2) **token trajectories / speculative acceptance length can fake throughput**
— Gate 3 now requires paired same-seed arms, compares `Total generated
tokens` (`token_count_match`), and falls back to `--output-len 1` or
token-identical outputs (`docs/gate3_request.md` §0.1; `KDA_ISSUES.md`
#24–25). `NEED_TP8_SLOT: 45` remains queued for after the window.

**Service/PID hygiene (policy §5, 2026-12-11, immediate).** The deployment
entry `/root/metax_sglang_start_0522.sh` is patched (backup
`.bak-20261211-zombie`); the source-tree copy `/root/metax_sglang/start_0522.sh`
is unpatched and must not be used in windows. Rules for every Gate 3/TP8
window: `ACTION=status bash /root/metax_sglang_start_0522.sh` before each arm
(pidfile state, port owner, health, `== zombies ==`; currently **395**; PID 1 is
`sleep inf` and does not reap), `ACTION=stop` before every `ACTION=start`
(even if status says not running), never `kill -0`/`kill` a pidfile PID that is
`Z` (the patched start detects it and removes the stale pidfile), never kill
zombies or restart the container (coordinator only), and after a crash
`status` (record the zombie delta) → `stop` → `start`. Record zombie
start/end counts in `docs/gate3_result.md` per arm; escalate if the count
grows >5000. This session never runs the service; these rules bind any
request or arm it prepares.

**Subreaper supervisor (policy §5.1a, 2026-12-11 11:30, default ON).** Each
stop leaked ~19 zombies (one per TP rank), so the entry now defaults
`SGLANG_USE_SUBREAPER=1` and uses `/root/kda-tasks/tools/subreaper_exec.py`
(`PR_SET_CHILD_SUBREAPER`) to fork/exec the service and reap orphaned
`sglang::schedul`. The **pidfile now holds the supervisor PID**, not the
service; the real service is its child. Activation checks must read
`/proc/<pid>/environ` and `/proc/<pid>/maps` from the service child found by
`pgrep -f 'python -m sglang.launch_server'` (the supervisor cmdline does not
contain that string); `ACTION=status`'s pidfile line is the supervisor, and
`ps --ppid <pidfile-pid>` shows the service. If start fails and the log points
at the supervisor, fall back with
`SGLANG_USE_SUBREAPER=0 ACTION=start /root/metax_sglang_start_0522.sh` and
record the fallback in `docs/gate3_result.md`. Unit test (2026-12-11): without
supervisor +1 zombie, with supervisor +0, whole-group TERM +0. The coordinator
is running a start/stop verification now; this session does not touch the
service.

**Test evidence contract (policy §7, 2026-12-11, immediate).** Gate 3/e2e must
record: a freeze manifest (`scripts/freeze_manifest.sh`: sglang HEAD/status,
start-script sha256, candidate patch sha256, image/torch/MACA/mcoplib versions,
model and client configs); a normalized result row per arm
(hardware/workload/SLA p50/metrics/spec-decode real acceptance and source/cache/
server+benchmark commands/artifacts); per-request records including failures and
truncations (`scripts/bench_e2e.py --save-requests`); OFF-ON-OFF order with
>=3 fresh rounds per arm and the A/A band from the two OFF arms; and a
post-timing candidate execution proof (dispatch count or short trace).
Missing fields mean incomplete evidence, not a pass; the pass rule remains e2e
>=0.5% above the paired band.

**Scope rule (binding): single-instance only.** No PD disaggregation, no
context parallelism, no DCP. The deployed arguments are `dcp_size: 1`,
`attn_cp_size: 1`, `moe_a2a_backend: 'none'`; no code path in this task is
gated by `is_cp_active`/PD/DCP/disaggregation/mooncake, and
`MX_ENABLE_PREFILL_COMPRESSED_KV_REUSE` is withdrawn and unused here.

**NEED_TP8_SLOT: 45** — coordinator request. All 8 GPUs; the 0.5.22 service
stays stopped (never start/stop/signal it); every mpirun is process-group
timeout-guarded. Ready measurements, in priority order:
1. **C6 one-shot** (gates the C7 boundary decision):
   ```bash
   mpirun -np 8 --allow-run-as-root python3 scripts/c6_pcie_ar_probe.py \
     --mode oneshot --sizes 128,153600,1228800 --iters 50 --warmup 10 \
     --graph-iters 10 --num-ctas 4 2>&1 | tee runs/run_dev_mccl/c6_probe/oneshot_ctas4.log
   ```
   Expect: exact sum 36; 128 B isolates the one-way publication latency;
   153,600 B predicted 15–21 µs (0.74–0.99x vs 15.15); 1,228,800 B checks the
   ~10 µs per 1.07 MB data slope.
2. **C6 two-stage control (same day):**
   ```bash
   mpirun -np 8 --allow-run-as-root python3 scripts/c6_pcie_ar_probe.py \
     --mode 2stage --sizes 153600 --iters 50 --warmup 10 --graph-iters 10 \
     --num-ctas 4 2>&1 | tee runs/run_dev_mccl/c6_probe/twostage_control.log
   ```
   Expect 23.5–23.8 µs.
3. **mcoplib custom allreduce** (installed `sgl_kernel.allreduce`):
   ```bash
   bash scripts/mcoplib_ar_run.sh --i-have-slot
   ```
   Expect: `full_nvlink=0` → no kernel launched (output stays zero);
   `full_nvlink=1` → stock 1stage, predicted ~31 µs if correct, deadlock
   possible (unfenced vendor barrier).
4. **MCCL control** at 153,600 B (inside the runner): expect 15.15–15.18 µs.

Fallback: a hung variant is killed by the runner's process-group timeout and
recorded as a deadlock (no in-slot retry, no service action). If (1) deadlocks,
record it and keep (2) for the record; if (3) hangs, record the vendor-barrier
deadlock and continue. Priorities stop at the time budget. Exit artifacts:
`runs/run_dev_mccl/c6_probe/*.log`, `runs/run_dev_mccl/mcoplib_ar/*.log`;
update `docs/results.md` and this file before leaving the slot. C7 decision:
proceed only if (1) is ≤15 µs at 153,600 B; otherwise record the negative and
close the line (`docs/c7_gate01.md` §2.3).

## Gate 0 / Gate 1 (production trace; CPU analysis)

- Trace: `/tmp/dsv41-0522/profile-stage-cand/` (8 ranks, profile_by_stage,
  14:20–14:21), durable copy + `SHA256SUMS` in
  `/root/kda-tasks/comm-overlap-c550/evidence/` (analyzed TP-0 hash verified).
- Decode: **90 MCCL AllReduce calls/step** = 7 DRAFT (3 attn + 3 MoE + 1
  embedding) + 83 VERIFY (40 attn + 40 MoE + 2 engram + 1 embedding).
- Steady exposed (8-rank median): **2.145 ms/step at bs=15**, **0.878 ms/step
  at bs=1**; hidden **0.000 ms** on all ranks/steps. Multi-stream switch is
  engaged (5–6 alt streams, ~0.16 ms busy/step) but covers no collective.
- **f = 9.29%** of the same-state 23.09 ms TPOT (7.06% of the 30.37 ms profiled
  step). Gate 0 **PASS**, Gate 1 **PASS**.
- Raw sums are dominated by the first-step profiler-attach stall
  (DRAFT portion 0.06–125 ms, rank-dependent; group total 0.7–127 ms) and by
  404.3 ms of prefill inside the DECODE file. The coordinator's
  "DRAFT 6.4 ms/step / 81.3%" is that attach stall averaged over 20 steps;
  steady DRAFT = 0.20 ms/step, VERIFY 1.94 ms/step.

## GPU rounds (15:00–16:08 extended window; service down; GPU work stopped 15:51)

Harness: MACA `all_reduce_perf`, 8 ranks (one per C550-PL), bf16 sum,
taskset 176-191, CUDA-graph replay (`-G 10`), exact serving payload
**153,600 B** = bs 15 × 5120 × 2 B; deployed MCCL env
(`MCCL_IB_DISABLE=1`, `MCCL_PCIE_BUFFER_MODE=0`). Logs:
`runs/run_dev_mccl/` (local and remote), parsed JSON/CSV in
`runs/run_dev_mccl/parsed/`.

| run | env | time µs | util % (8.9 µs floor) | operator speedup | decision |
|---|---|---:|---:|---:|---|
| base_graph_154k | deployed | **15.18** | **58.6** | 1.000 | baseline intrinsic (production trace: 23.3 µs incl. ~8.1 µs model-graph skew) |
| base_eager_154k | deployed, eager | 17.62 | 50.5 | 0.862 | control (graph replay is faster) |
| ll128_graph_154k | `MCCL_PROTO=LL128` | 15.21 | 58.5 | **0.998x** | **no gain** |
| pciech8_graph_154k | `MCCL_PCIE_NCHANNELS=8` | 15.20 | 58.5 | 0.999x | no gain |
| maxctas64_graph_154k | `MCCL_MAX_CTAS=64` | 15.21 | 58.5 | 0.998x | no gain |
| fc0_graph_154k | `MCCL_ENABLE_FC=0` | 57.94 | 15.4 | 0.262x | **3.8× worse** |
| ll sweep | `MCCL_PROTO=LL` | — | — | — | **unusable**: `mxkwCreateQueueBlock` ioctl timeouts, killed |
| extend_graph_154k | `MCCL_ALL_REDUCE_EXTEND=1` | — | — | — | **segfault** |
| sendrecv_graph_154k | `MCCL_ALL_REDUCE_SEND_RECV=1` | — | — | — | **segfault** (legacy stream vs graph capture) |

Graph size sweep: 8 KiB 6.64 µs, 16 KiB 6.66, 32 KiB 7.12, 64 KiB 8.36,
128 KiB 18.92, 256 KiB 15.27 (non-monotonic protocol selection).
Eager sweep: 8 KiB 15.31 → 1 MiB 25.95 µs.

**Extended-window exploration (all no better than 15.14 µs):** fine sweep
64→256 KiB: 8.63, 9.10, 9.62, 10.33, 19.06 (128 KiB), 15.13, 15.17, 15.21,
15.23, 15.26, 15.26, 15.26, 15.29 µs — the fast path ends between 112 and
144 KiB and cannot be shifted (`LL_BUFFSIZE` 15.21–15.22, `FC_BYTE_LIMIT`
15.14, `P2P_LL_THRESHOLD` 15.23, `PCIE_NCHANNELS=8` 15.20, `MAX_CTAS=64`
15.21 µs). Forcing LL only at 153.6 KiB is slower (18.90 eager vs 17.62).
Split-collective probe (two concurrent 76.8 KiB halves on two process
groups/streams) is **not viable**: eager `dist.all_reduce` is CPU-blocking
(~142 µs/call), the two-stream pattern measured 545 µs with failed
correctness, and CUDA-graph capture of the two-group pattern hung (>3.5 min,
killed). GPU work stopped at 15:51, before the 16:08 deadline.

**Interpretation.** The deployed MCCL kernel is already at its best measured
intrinsic time (15.18 µs) at the serving payload; no runtime knob improves it.
15.18 µs = **58.6% < 70% floor** (needs ≤12.71 µs; 85% target ≤10.47 µs), and
the operator speedup is 0.998x < 1.05x → **C3 REJECTED**. Production per-call
is 23.3 µs vs 15.18 µs standalone: ~8.1 µs is model-graph/arrival skew the
collective kernel cannot remove, so e2e value must be measured in Gate 3.

## Open-window GPU rounds (2026-12-10, service stopped)

Runtime matrix at exactly 153,600 B, graph depth 10, taskset 176-191; today's
control 15.17 µs. Full logs and parsed JSON in
`runs/run_dev_mccl/knob_matrix/`:

| variant | µs | util % | operator speedup |
|---|---:|---:|---:|
| base (deployed) | **15.17** | **58.7** | 1.000 |
| `MCCL_PROTO=LL` | 15.14 | 58.8 | 1.002 |
| LL + `MCCL_LL_BUFFSIZE=262144` | 15.17 | 58.7 | 1.000 |
| + `MCCL_P2P_LL_THRESHOLD=262144` | 15.19 | 58.6 | 0.999 |
| `MCCL_RING_TP8_MODE=1` / `2` | 15.21 / 15.19 | 58.5 / 58.6 | 0.997 / 0.999 |
| `MCCL_THRESHOLD_TO_USE_CACHEABLE_BUFFER_P2P=262144` | 15.21 | 58.5 | 0.997 |
| `MCCL_P2P_NCHANNELS=8` | 15.18 | 58.6 | 0.999 |
| `MCCL_USE_LINK_SYNC=1` | 15.17 | 58.7 | 1.000 |
| `MCCL_PROTO=Simple` | 15.18 | 58.6 | 0.999 |
| file tuning (custom 8-rank rows) | debug only | — | selection unchanged |
| `MCCL_LL_BUFFSIZE=1 MiB` | hang | — | unusable |

**Debug proof.** `MCCL_DEBUG=INFO` prints `153600 FC Simple 8` in every case,
including with `MCCL_PROTO=LL` (the env is logged as set) and with
`MCCL_USE_FILE_TUNING=1` (parsed; the prepared rows match nodeType 0 / 1 node /
8 ranks). The selector cannot be moved off the FC kernel at this size.

**Correctness false positive caught.** `MCCL_FC_MAX_BLOCKS=64` timed at
**8.63 µs** (apparent 1.76x, 103% of the launch floor), but the `-c 1` check
reports **72 wrong out-of-place / 59 in-place** (repeat: 80/62), while the
deployed-base control under the same check reports **0 wrong**. The fast timing
is an artifact of an incorrect reduction; the variant is rejected.
`FC_MAX_BLOCKS=16` ties at 15.17 µs and `=32` ties at 15.22 µs (timing-only).

**C6 barrier-aware prototype** (`runs/run_dev_mccl/c6_probe/`, 8 ranks):
leader-block barrier (only block 0's 8 threads do the cross-rank exchange;
other blocks wait on a device-local sense flag), two-stage RS+AG, 10
collectives per CUDA graph (matching `all_reduce_perf -G 10`). Correctness
passes (exact sum 36). Fair graph time **23.5–23.8 µs at 4 CTAs = 37.9% util,
0.646x**; eager 26.2–32.6 µs. The earlier 52–75 µs graph numbers used one
collective per graph and are inflated by MACA graph-launch overhead; they are
superseded. Cost decomposition: barrier-only 128 B = **21.1–21.2 µs**,
153,600 B = 23.5–23.8 µs, so the two cross-rank barriers cost ~21 µs
(~10.5 µs each) and the data only ~2.5 µs (~107 GB/s fabric). Fence variants
(A `__stwt/__ldcv` wrong; B system atomics deadlock; A3 wrong; A5 correct
24.5 µs) and CTA counts (1/4/8) do not move the barrier floor. The one-shot
allgather+reduce (mode 1, built + compiled, not run) removes the two-sided
barrier and moves 4× the data (~10 µs); its floor is one **one-way**
publication latency plus ~10 µs — 20.5 µs if that latency equals the measured
10.5 µs per two-sided exchange, 15.3 µs at half, 12.7 µs only at an
MCCL-class ~2.7 µs. **Precise blocker:**
MCCL's 15.17 µs FC kernel uses hardware queue blocks
(`mxkwCreateQueueBlock`, ioctl type 21) that a user kernel cannot program.
Target not met; prototype delivered.

## kda-comm: mcoplib official allreduce (source-only; slot requested)

Coordinator line from `mcoplib_deep_opt.md` §kda-comm. Installed package
confirmed: `mcoplib-0.4.15+g28d5782.maca3.9.0.31.torch2.10` (dist-info;
`__version__` is None; the package warns build MACA 3.9 vs runtime 3.10).
Source findings (details and file/function references in `docs/results.md`
§3e):

- **custom_all_reduce**: vLLM v0.8.2 port. Stock dispatch has no non-NVLink
  branch, so ws>2 on PCIe launches nothing; SGLang's
  `can_use_custom_all_reduce_with_nvlink` refuses PCIe ws>2, so the deployed
  service never uses it. The installed extension `sgl_kernel.allreduce` does
  exist (`meta_size` 3456). Forcing `full_nvlink=1` would run
  `cross_device_reduce_1stage` (two barriers + 1,075,200 B peer reads at
  153,600 B). **Pending slot measurement**; predicted ~31 µs (worse than MCCL
  15.15) and deadlock-risky because the stock barrier has no system fences.
- **quick_all_reduce**: the whole file is `#ifdef USE_ROCM` (HIP); no installed
  module or `qr_*` symbols → **N/A on MACA**, cannot be measured.
- **mscclpp_allreduce**: needs MSCCL++ + IB/NVLS; no installed module; deployed
  args `enable_mscclpp: False` → **N/A on this build**.
- **McFlashInfer does not cover allreduce** (`mcflashinfer_hw_brief.md`
  §kda-comm); nothing to reuse on this line.

Measurement ready: `scripts/mcoplib_ar_probe.py` (installed
`sgl_kernel.allreduce` + SGLang's own `CudaRTLibrary`/IPC recipe, no build
step) and `scripts/mcoplib_ar_run.sh` (slot-gated, process-group timeout).
`NEED_TP8_SLOT: 45` recorded above.

## 部署激活与 shape 覆盖（policy 12，2026-12-11 立即生效）

- **启用方式**: `SGLANG_OPT_COMM_OVERLAP_C550=1`（默认 OFF）；候选专属 env
  （C3: `C3_MCCL_PROTO`；C6/C7: 精确 payload allowlist +
  `SGLANG_OPT_COMM_KERNEL`，集成后）。回滚=unset；allowlist 为空、prefill 按
  phase 强制 MCCL，所以默认就是部署行为。
- **激活证明**: `src/comm_dispatch.py` 的逐 (bucket, payload) 计数器
  `get_dispatch_stats()`；`SGLANG_OPT_COMM_DEBUG=1` 时每次调用打印
  `[comm-dispatch] impl=... payload=... phase=... bucket=... hits=N`；C6/C7 还需
  `/proc/<pid>/maps` 出现候选模块（`c550_custom_ar*.so`）以及带 marker 的
  trace（`cross_device_reduce_oneshot` / fused boundary kernel 名）。
- **实测 serving shape 来源**: 服务端 `#new-token` 分布
  （`/root/metax_sglang/launch.0522-*.log`，工具 `eval/shape_coverage.py`）；
  生产 trace 的 decode bs=1/bs=15 行数；prefill 176/2,539 token（实测 prefill
  比例为 **5,120 B/token**，与 decode 的 10,240 不同）；GSP chunk
  **m=8368**（服务端实测；benchmark 请求 8192 ≠ 服务端 8368，+176 ≈2.1%）。
- **覆盖表**: `docs/gate3_request.md` §9 与 `docs/dispatch_table.md`，可用
  `eval/shape_coverage.py --log ...` 从 launch log 生成。
- **未覆盖回退与计数**: 非 allowlist payload → MCCL（`mccl_unmeasured` 逐
  payload 计数）；prefill phase → MCCL（`mccl_prefill` 计数），包括 GSP
  m=8368，不依赖其字节 payload。
- **Gate 3 每臂前置检查**: `docs/gate3_request.md` §9 的命令（environ、
  maps、`#new-token`、`[comm-dispatch]` 命中、mx-smi）。baseline 臂 env OFF
  且候选命中为 0；candidate 臂 env ON 且期望 shape 命中 ≥1。未激活的臂判
  **无效**：立即 stop、修 guard，不得用该臂指标做任何判定（记录到
  `docs/gate3_result.md`）。

## Gate 3 request under the 2026-12-10 23:05–23:15 rules

Prepared: `docs/gate3_request.md`. The roofline >=70% floor is **relaxed to a
reported metric**; the pass bar is **e2e >=0.5%** vs the deployed baseline with
QA equivalence, under the **90-minute no-operator-improvement** rule. Baseline
= `start_0522.sh` exactly as deployed with all candidate env OFF; candidate =
the same script with exactly one switch ON; >=3 rounds per arm; multi-switch
candidates ablated one at a time; A/A noise band; rollback is env-only.

Queue and thresholds (AR-only formula uses the measured ~8.1 µs model-graph
skew: Δe2e = 9.29% × (1 − (K+8.1)/23.36); C7 uses f=21.2%):

| direction | operator need for 0.5% e2e | state |
|---|---|---|
| C3 MCCL knobs | impossible (measured 1.002x, skew-absorbed ⇒ ≤0.05%) | **closed negative** |
| C6 two-stage | negative (0.646x) | **closed negative** |
| C6 one-shot | K ≤ 13.9 µs at 153,600 B | TP8 slot pending; integration patch still required |
| mcoplib custom AR | same K ≤ 13.9 µs (predicted ~31 µs) | TP8 slot pending |
| C7 boundary fusion | K_fused ≤ 76.2 µs vs the 78.08 µs chain | most realistic path; build order/stop conditions in `docs/c7_gate01.md` |

## Quant-fusion lens (2026-12-10, trace + source; no GPU run)

Full analysis: `docs/quant_fusion_analysis.md`. Measured from the production
decode trace (`runs/run_dev_mccl/prod_decode_rank0.trace.json.gz`, sha256
`cb7c45a9…`; tool `eval/prod_trace_adjacency.py`, output
`analysis/prod_decode_adjacency.json`): at VERIFY bs=15 the exposed
AllReduce is followed by an immediately dependent chain —

| kernel | ms/step |
|---|---:|
| `mcclKernel_AllReduce_FC8_Sum` | **1.507** |
| `mhc_post_tilelang_split_hidden_kernel` | 0.403 |
| `_stats_kernel` | 0.842 |
| `_fuse_kernel` (HC-pre/norm, DeepGEMM `tf32_hc_prenorm_gemm` route) | 1.900 |
| `_per_token_quant_int8` | 0.811 (204 calls; 63 attributable) |
| **attributable dependent chain** | **3.396** (2.25× the collective) |

The 204 quant calls per step include non-adjacent ones (before GEMMs); the
attributable share uses the measured successor relation — 1,659/1,659
`_fuse_kernel` calls are followed by `_per_token_quant_int8` (median 4.85 µs),
63 of the 204 quant calls in the window belong to this chain. Tool:
`eval/prod_trace_perstep.py` → `analysis/prod_decode_perstep.json`.

The shipping source already fuses exactly this chain on Blackwell TP4
(`all_reduce_mhc_norm` / `all_reduce_mhc_combine`, `deepseek_v4.py:2544-2578`,
JIT `all_reduce_fusion.cuh` behind cluster-launch + PDL), but the Python gate
requires `get_platform().is_blackwell` and `tp_size == attn_tp_size == 4`
(`deepseek_v4.py:3680-3696`), so it is dead on C550 TP8. Per-lens verdicts:
per-token int8 quant and norm+quant are legal fusions (contract: `absmax/127`,
fp32 scale, eps 1e-10; `int8_kernel.py:41-43,81-83`); SiLU-mul+quant is
**already deployed** (`silu_and_mul_nomask_quant_nopack`); MoE align+quant is
legal but not adjacent to the collective; **KV dequant is N/A**
(`kv_cache_dtype: bfloat16`). No candidate is claimed: the collective-level 70%
floor (≤12.71 µs) remains unreachable for any user-space kernel because the
measured barrier floor is 21.1 µs. The recordable direction is a **boundary
operator** fusion (AR + mHC post + pre/norm + quant, deployed chain 78.08 µs
per call) judged against that chain, not the collective — it needs a TP8 slot.
First experiment if a slot is granted: measure the fused AR+`mhc_post` piece
against the deployed 29.6 µs; abandon if ≥29.6 µs.

## Candidate decisions

| candidate | util / operator speedup | decision |
|---|---|---|
| C1 engram shared table | 0.19% e2e bound | REJECT (<1% Gate 1) |
| C2 merge engram lookups | 0.09% e2e bound | REJECT (<1% Gate 1) |
| C3 MCCL LL/threshold | 58.8%, 1.002x (best of 22 measured variants) | **REJECT** (complete runtime sweep; selector fixed on FC Simple) |
| C4 multi-stream overlap | hidden 0, ≤0.7% | REJECT |
| C5 TBO/SBO | unsupported / backend mismatch | REJECT |
| **C6 barrier-aware prototype (leader-block barrier)** | **37.9%, 0.646x best (measured; correctness PASS)** | **REJECT** (23.5 µs vs 12.71 µs target; barrier floor ~21 µs) |
| C6 one-shot (mode 1, one-sided readiness) | not measured (8-rank; GPU6-only) | **BUILT + COMPILED**; predicted 15–21 µs (0.74–0.99x); protocol/blocker in `docs/results.md` §3d-3 |
| doc C7: mcoplib custom allreduce (installed) | not measured (TP8 slot requested) | measurement ready (`mcoplib_ar_run.sh`); predicted ~31 µs if forced 1stage is correct; quick/mscclpp N/A on MACA |
| C7 boundary epilogue fusion | Gate 0 **PASS** (baseline 78.08 µs/call; 4.903 ms/step); Gate 1 **PASS**, f=21.2%; e2e bar K_fused ≤76.2 µs (util reported, not a veto) | not built; build order and stop conditions in `docs/c7_gate01.md`; only candidate with a realistic 0.5% path |

C6 target: standalone graph replay at 153,600 B **≤12.71 µs (70%)** /
**≤10.47 µs (85%)**, full shape sweep (decode bs 1..15, verify/draft M ≈4–75,
prefill chunks), dispatch guard, QA equivalence, Gate 2/3. Language:
mcTlass/C++ (MACA) or a CUDA-compatible JIT kernel under the workspace; if it
must ship in `sgl_kernel`/`mcoplib`, an integration proposal with build steps
instead of editing the wheel. Wiki refs: `api-mctlass-epilogue`,
`api-mctlass-authoring-guide`, `kernel-mctlass-integration`,
`api-mctlass-ex-fused-moe`.

**Failing-shape plan (user guidance).** Per-shape evidence:
`docs/dispatch_table.md`. Nine of twelve decode buckets (bs ≤10, payload
≤102,400 B) already clear the 70% floor on the deployed MCCL, most above 85%;
the failing shapes are bs 12 (122,880 B, unmeasured/fail-risk), bs 14
(143,360 B, ≈59%) and bs 15 (153,600 B, 15.18 µs = 58.6%), plus the bs=15
DRAFT (~614 KB, bandwidth-roofed; not a proven failure) and engram calls
(inferred 153,600 B at bs=15). Measured outcome: **(c) file tuning failed**
(selector unchanged) and **(b) the C6 kernel port failed** (0.20x); only
**(a)** remains, with 9/12 decode buckets already above 70% on the deployed
MCCL and bs 12/14/15 below. Guard safety net delivered:
`src/comm_dispatch.py` (env `SGLANG_OPT_COMM_OVERLAP_C550`, default off,
exact-payload allowlist, no range fallback, prefill always MCCL, allowlist
intentionally empty until C6 per-shape evidence), tests
`eval/test_comm_dispatch.py` (6 passing).

## Deliverables / evidence

- `docs/gate0.md`, `docs/gate1.md`, `docs/results.md`, `docs/roofline.csv`,
  `docs/plan.md`, `docs/draft.md`.
- `candidates.jsonl` (9 records: baseline + C1–C6, plus the C7 boundary-fusion
  design entry and the C8 one-shot entry, both with `status: design_only` /
  `built_not_run`, null `util_pct`/speedup and the measured or predicted
  fields labelled as such).
- `benchmark.csv` — header only (**no formal KDA benchmark run**; the GPU
  rounds are `run_dev*` development evidence, not formal stages).
- `src/candidates/c1..c6*.md`; `scripts/c3_env_template.sh` (default off).
- Failing-shape plan: `docs/dispatch_table.md`, `src/comm_dispatch.py`,
  `eval/test_comm_dispatch.py` (guard default off, empty allowlist until C6
  per-shape evidence).
- Tools: `eval/stage_steps.py`, `eval/trace_exposure.py` (+ self-tests),
  `eval/parse_mccl_bench.py`, `eval/gate3_compare.py` (Gate 3 decision: A/A
  band + paired token check), `scripts/mccl_microbench.sh`,
  `scripts/capture_exposure_profile.py`, `scripts/bench_e2e.py`,
  `scripts/qa_probe.py`.
- GPU evidence: `runs/run_dev_mccl/` (earlier rounds), `knob_matrix/`
  (11 timing + 6 debug runs, parsed JSON), `c6_probe/` (4 probe outputs).
- C6 artifacts: `src/c6/vllm_custom_all_reduce_c550.cuh` (patched header with
  the leader-block barrier and `cross_device_reduce_oneshot` mode 1),
  `src/c6/c550_custom_ar.cu` (extension, `mode` argument),
  `scripts/c6_pcie_ar_probe.py` (10 collectives/graph, `--mode
  oneshot|2stage`, optional profiler), `scripts/c6_build_only.py`
  (compile-only build; log
  `runs/run_dev_mccl/c6_probe/build_oneshot.log`).
- kda-comm (mcoplib): `scripts/mcoplib_ar_probe.py` (8-rank probe of the
  installed `sgl_kernel.allreduce`), `scripts/mcoplib_ar_run.sh` (slot-gated
  runner with the same-day MCCL control); source findings and measurement plan
  in `docs/results.md` §3e; `NEED_TP8_SLOT: 45`.
- C7 Gate 0/1: `docs/c7_gate01.md` (deployed baseline per call/step,
  addressability, f=21.2%, the util-floor constraint that gates acceptance,
  and the A5 predicated-b128-store design note).
- C3b artifacts: `scripts/mccl_knob_matrix.sh` (22 variants, slot-gated),
  `src/tuning/*.cfg`, `eval/shape_acceptance.py`, `docs/slot_plan.md`.
- **Mandatory deliverables:** `docs/hw_utilization.md` (profiled C6 kernel:
  4×512, 76 regs, 0 B SMEM, 1% est. occupancy, 21.5 µs kernel median; Wiki
  citations; §7 production-trace addendum) and `docs/kda_experience.md`
  (honest KDA/Wiki review). Profile evidence:
  `runs/run_dev_mccl/c6_probe/profile/rank0_c6_trace.json` and
  `mxsmi_during_profile.txt`.
- **2026-12-11: `docs/kda_experience.md` updated (379 lines)** — KDA usage
  experience, 18 concrete cases (m=8368 activation failure, benchmark
  request length ≠ server token count, missing activation proof, token
  trajectory/acceptance faking, context compaction, cross-session windows),
  MetaX-KernelWiki review with new query cases, mcoplib-0.4.15 and
  McFlashInfer source notes, 15 improvement suggestions.
- **Quant-fusion analysis:** `docs/quant_fusion_analysis.md`; production
  trace copy `runs/run_dev_mccl/prod_decode_rank0.trace.json.gz`; tools
  `eval/prod_trace_adjacency.py`, `eval/prod_trace_perstep.py`; outputs
  `analysis/prod_decode_adjacency.json`, `analysis/prod_decode_perstep.json`.
- Trace evidence: `evidence/` on the host (26 files, `SHA256SUMS`), analysis
  JSON in `analysis/` (local + host).

## Exact commands (GPU window)

```bash
bash scripts/mccl_microbench.sh runs/run_dev_mccl/base --tag base \
    --taskset 176-191 --env MACA_EXT_CPU_THREAD_POLICY=2
bash scripts/mccl_microbench.sh runs/run_dev_mccl/base_graph_154k \
    --tag base_graph_154k --taskset 176-191 --env MACA_EXT_CPU_THREAD_POLICY=2 \
    --min-bytes 153600 --max-bytes 153600 --graph 10
bash scripts/mccl_microbench.sh runs/run_dev_mccl/ll128_graph_154k \
    --tag ll128_graph_154k --taskset 176-191 --env MACA_EXT_CPU_THREAD_POLICY=2 \
    --env MCCL_PROTO=LL128 --min-bytes 153600 --max-bytes 153600 --graph 10
# plus FC=0, LL, EXTEND=1, SEND_RECV=1 variants (see runs/)
python3 eval/parse_mccl_bench.py --log runs/run_dev_mccl/base_graph_154k/base_graph_154k.log \
    --tag base_graph_154k --json runs/run_dev_mccl/parsed/base_graph_154k.json
# 2026-12-10 open-window matrix (slot-gated; refuses without the flag)
bash scripts/mccl_knob_matrix.sh --i-have-slot
# C6 probe (8 ranks; extension builds on first run with the MACA cu-bridge env)
mpirun -np 8 --allow-run-as-root python3 scripts/c6_pcie_ar_probe.py \
    --sizes 153600 --iters 50 --warmup 10 --num-ctas 36
```

## Blockers / next steps

1. **No candidate reaches the 70% floor.** Best measured is 15.14 µs
   (`MCCL_PROTO=LL`, 58.8% util, 1.002x) vs the deployed 15.17–15.18 µs. The
   complete documented runtime set is exhausted, and MCCL debug proves the FC
   kernel selection is fixed at 153,600 B (`FC Simple`) regardless of
   `MCCL_PROTO`, LL buffers, or the tuning table. The task remains open under
   the binding rule.
2. **C6 prototype delivered; target not met; precise blocker recorded.**
   The leader-block barrier version is correct and runs 23.5 µs/call
   (37.9%, 0.646x). Decomposition: the two cross-rank barriers cost ~21 µs
   (~10.5 µs each) while the 153,600 B data phase is ~2.5 µs. Fence and CTAs
   experiments do not move the barrier floor. MCCL's 15.17 µs kernel uses
   hardware queue blocks (`mxkwCreateQueueBlock`) unavailable to user kernels;
   reaching ≤12.71 µs needs a hardware-queue integration (inside MCCL) or a
   coordinator decision on the roofline floor. The one-shot variant (§3d-3) is
   built and compiled but unmeasured under the GPU6-only rule; the vendor asks
   (LL-path extension to 153,600 B, collective epilogue hook, user-programmable
   hardware queues) are written out in §3d-4.
3. **Shape guard delivered, default off, empty allowlist.** 9/12 decode
   buckets clear 70% on the deployed MCCL; bs 12/14/15 remain below. The guard
   is a no-op today and refuses unmeasured sizes.
4. **Gate 2/3 and model QA are not reached** — no candidate passes the
   operator gate. No service run was performed; the service was never
   started/stopped/signalled by this task.
5. **Production vs standalone:** 23.3 µs vs 15.17 µs at bs=15; ~8.1 µs is
   model-graph/arrival skew that a collective kernel cannot remove.
6. **If work continues:** the barrier-aware prototype is delivered and the
   blocker is the cross-PCIe barrier floor (~10.5 µs per barrier) versus
   MCCL's hardware queue blocks. Options: a hardware-queue integration inside
   MCCL (vendor side), or a coordinator decision on the roofline floor at this
   shape. No further MCCL runtime knob remains in the documented set.
7. **GPU ownership narrowed to GPU6 only (binding).** This session may use
   only GPU6 (`CUDA_VISIBLE_DEVICES=6`, taskset 176-191), checked free with
   `mx-smi` before every run; never another GPU, never stacked processes. The
   remaining TP8 collective measurements (full shape sweep, 8-rank `-c 1`
   precision, any future candidate) need all 8 GPUs and are therefore blocked
   until a new 8-GPU slot is announced. No GPU run was launched after this
   rule; GPU6 was free when recorded.
8. **Quant-fusion analysis complete; fused candidate blocked by the same
   barrier floor.** The AllReduce is the head of a measured 78.08 µs boundary
   chain (attributable dependent mHC post/pre/norm/quant 3.396 ms/step vs AR
   1.507 ms/step
   at bs=15). The only legal fusion touching the operator is a new boundary
   kernel; a user-space collective pays the measured 21.1 µs barrier floor, so
   the 70% collective floor stays unreachable. The shipping Blackwell-TP4
   fused epilogue is gated off on C550 TP8. Next step requires a TP8 slot:
   measure the fused AR+`mhc_post` piece against the deployed 29.6 µs and
   abandon if it does not beat it. No candidate claimed.
