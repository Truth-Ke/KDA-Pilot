# Process — mhc-pre-plain-c550 Gate 3 window, 2026-12-11

This is the process record for the Claude-side window (kda-mhcplain) on the
new 49152 container, from the 16:15 handover to the ~17:46 handover to
KDA-Pilot. It lists the decisions, the exact commands, the measured results,
the failures and their corrections, the durations, and the reproducible
steps. Conclusions live in `docs/gate3_result.md` and `docs/handover.md`;
this file records **how** the window ran.

## 1. Scope and environment

- Container **49152** (`root@10.140.158.130 -p 49152`, key
  `id_rsa_metax`), fresh rootfs, 0.5.22 redeployed by the coordinator;
  container 49459 lost earlier (data invalid); 49300/0.5.21 untouched.
- 0.5.22 entry `/root/metax_sglang_start_0522.sh` (sha
  `03bb85b3…`); subreaper supervisor default; pidfile = supervisor.
- Baseline service: supervisor **5986** / child **5988**, log
  `launch.0522-20261211-154938.log`, healthy 16:15.
- Local task tree synced to `/root/kda-tasks/mhc-pre-plain-c550`; GPU work
  for operator dev is GPU1 only, but the e2e service is TP8 on GPUs 0-7.
- All e2e commands ran over SSH heredocs/one-liners; bench clients are
  CPU-only; the service stayed up during A/A-1.

## 2. Timeline (times CST, approximate; evidence file mtimes on the host)

### 16:15 — new baseline handed over; pre-check
- Verified health 200, pidfile 5986 -> child 5988, greedy
  "The capital of France is" -> " Paris.", no MHC env, `mhc_pre_epilogue.so`
  maps 0, log hit count 0, zombies 2, cgroup
  `452 463 579 136 / 687 194 767 360` B, Mems_allowed 0-7.
- Froze `runs/gate3/config_baseline.json` (new start sha, PIDs, memory/NUMA,
  `.so` `b5e0de11…`, wrapper `f083b6ce…`, patch `852adb20…`, later updated).
- Recorded host node free: node0 2.06 %, node2 13.95 %, node4 14.5 %,
  node6 14.25 %.

### 16:28 — A/A-1 round 1, first attempt: silent no-op (`GROUPS` bug)
- Command:
  `CACHE_FLUSH=1 SEED=0 GROUPS="8k bs1" bash scripts/gate3_bench_mhc.sh runs/gate3/aa1 r1`
- It exited 0 in ~30 s with **no files**. Root cause: `GROUPS` is a bash
  **special** variable (group-ID array); the assignment was ignored and the
  script saw `GROUPS=0`, so both group conditions failed. The server log had
  no GSP traffic; the attempt was invalid and discarded.
- Fix: renamed the knob to `GSP_GROUPS` (comment added in the script);
  bench sha `f3727d23…` -> `f21d23a8…`; frozen config updated
  (`bench_sha256`, previous kept, note added).

### 16:31–16:35 — A/A-1 r1 (real)
- Command (detached + done marker):
  `CACHE_FLUSH=1 SEED=0 GSP_GROUPS="8k bs1" bash scripts/gate3_bench_mhc.sh runs/gate3/aa1 r1`
- 8k: 64/64, out 130.32 tok/s, p50 TPOT 41.905 ms, mean 67.763 ms,
  TTFT p50 919.8 ms, cache 72.01 % (386 048/536 128), accept 2.571.
  bs1: 8/8, out 147.81, p50 4.657, mean 4.968, cache 0 %, accept 3.439.
- Note: each bench invocation spends ~30–60 s on failed HuggingFace retries
  (`check_chat_template`), then uses the server-reported local tokenizer;
  noisy but harmless.

### 16:35–16:51 — A/A-1 r2/r3; record-tool fixes
- Queued r2+r3 sequentially (`for t in r2 r3; do ...; done`).
- `gate3_record.py` fixes while normalizing:
  - 0.5.22 returns `itls` as a **list of per-request lists**, not flat;
    segmentation updated to handle nested;
  - `itls` values are **seconds** while aggregate metrics are ms; converted
    to ms for `tpot_ms`/`e2e_ms`.
- r2: 8k out 148.37, p50 43.505, mean 59.170, cache 71.53 %, accept 2.496;
  bs1 out 149.44, p50 4.568, mean 4.901, accept 3.486.
- r3: 8k out 126.80, p50 27.512, mean 74.459, cache 70.43 %, accept 2.648;
  bs1 out 149.95, p50 4.366, mean 4.870, accept 3.504.
- Token identity across rounds: 8k 12/64, 12/64, 8/64; bs1 3/8, 2/8, 3/8.
- A/A-1 spread (mean of 3): 8k out 15.96 %, mean TPOT 22.77 %, p50 42.49 %;
  bs1 out 1.43 %, mean TPOT 1.99 %, p50 6.42 %.
- Transient `ssh: Network is unreachable` at 16:39 (TCP 49152 open on the
  retry); host/service verified intact; no service action.

### 16:50 — coordinator judging rule (bs1 primary)
- bs1 p50 TPOT is the primary metric; 8k cold is record-only; E r_i pairs
  with the baseline r_i; report the A/A-2 band; if the bs1 band stays ~±6 %
  a 2.45 % effect cannot exceed it -> **unresolved/negative**, not a forced
  pass; a 16-group bs1 auxiliary series would be separate and never mixed.

### 16:52–16:54 — stop + apply
- `ACTION=status` (supervisor 5986/child 5988, health 200, zombies 4);
  `ACTION=stop` ("stopping subreaper supervisor pid 5986; stopped
  port=30000 pid=5986"; pidfile removed, no server child; zombies 5,
  the stopped supervisor became a Z under PID 1).
- First `e2e_patch.py --apply` returned **rc=2**: its broad
  `pgrep -f "python -m sglang.launch_server"` matched the **invoking SSH
  shell's own command text**, so it believed the service was running.
  Re-running the same apply from a command line without that literal
  returned **READY** (manifest `manifest-20261211-165318.json`,
  py_compile OK, wrapper `f083b6ce…`, `.so` present).
- Patch hardening before apply: the hook had no range guard; added
  `0 < M <= 16384` and `MHC_EXT_FALLBACK reason=range m=<n>`; patch sha
  `852adb20…` -> `f64bec16…`; pre-validated the insertion + py_compile on
  the real model file (anchor count 1).

### 16:53:46–17:22:41 — E service start
- Env: `SGLANG_USE_SUBREAPER=1 SGLANG_OPT_MHC_PRE_BITWISE_EXT=1
  _DEBUG=1 _LIB=.../mhc_pre_epilogue.so _DUMP=/tmp/mhc_ext_dump
  STARTUP_TIMEOUT=2400 ACTION=start`.
- Main model 46 shards in **1:13**; then a **second 46-shard pass** (DSpark
  draft, "DSpark markov_w2 vocab gather") starting 17:00:13, CPU-bound
  ~10.9 s/shard; workers 360–380 % CPU, RSS ~38 GB each; cgroup
  481/640 GiB during load. Health **17:22:41** (within the 1800 s window).
- Verified env via `/proc/101013/environ`, hook grep 3, wrapper present,
  `.so` LIB_OK, maps 0 before the first request.

### 17:24–17:28 — activation attempt and E applicability failure
- Pre-check: health 200, env ON, hook/wrapper/LIB OK, **maps 0, hits 0**;
  only `#new-token: 1` warm probes so far.
- Ran the discarded round `w0` (8k+bs1) to warm/check. By 17:26 the log had
  **2 × `#new-token: 8395` prefills and 79 `POST /generate 200`**, but
  **MHC_EXT_HIT=0, MHC_EXT_FALLBACK=0, maps=0**. Policy 12: arm invalid;
  coordinator ordered stop of E measurement rounds; bench killed
  (exit 143); failed log copied to
  `runs/gate3/e/e_launch_failed_activation.log`.
- Source tracing:
  - `deepseek_v2.py:2683-2684`: `fused_quant =
    envs.MX_ENABLE_FUSE_RMSNORM_QUANT.get()`;
  - `environ.py:750`: `MX_ENABLE_FUSE_RMSNORM_QUANT = EnvBool(False)`;
    absent from the serving env (request requires 0 for the mcoplib
    4-vs-5/6 contract);
  - `deepseek_v4_mhc.py:436-440`: `quant_mode = "none"` unless
    `norm.fused_quant`, then `int8`/`pack_int8`;
  - the patched hook gate `quant_mode != "none"` is therefore **always
    false**; the deployed path is `mhc_pre(... quant_mode="none")` -> BF16.
- Coordinator confirmed: **E is not activatable in this deployment;
  applicability negative, not an e2e negative.** No E metric exists.

### 17:00–17:28 — JIT-cold discovery and correction (coordinator)
- A/A-1's baseline log showed 8-rank serving-time Triton compiles at
  16:14:53, 16:31:29, 16:44:09-10 (~2–3 s wall each, ~9 % of a 31 s 8k
  round) and 434 new `/root/.cache` files in 16:30–16:50. A/A-1 was
  JIT-cold; E/A/A-2 reuse the hot cache, biasing E.
- Correction: after every service start, one full 8k+bs1 round is
  **discarded, not warmup**; then 3 measured rounds; any measured round
  with a new `to compile after serving started` line is invalid. The
  primary OFF baseline becomes **A/A-2 (hook present, env OFF, JIT hot)**;
  A/A-1 is JIT-cold auxiliary. Per-round record loadavg, NUMA, GPU
  clock/power, cache hit.
- The earlier "new container 2x slower" comparison (new cold 130–148 vs
  old warm 172–192 tok/s) is unfair; host load 42–63 vs old 34–38 and JIT
  cold explain most; decode TPOT is similar.

### 17:28–17:43 — warm-JIT baseline on the inert-E service
- Per the coordinator: the current service has E env ON but the hook is
  inert (functionally baseline); run 3 warm-JIT rounds labeled inert-E /
  A/A-2-equivalent, never as E.
- `iw0` (discard): 8k out 175.32, p50 29.822, mean 47.708, cache 68.47 %,
  accept 2.594; bs1 out 154.09, p50 4.360, mean 4.694, accept 3.641.
- `inert1`: 8k 189.92, p50 29.889, mean 43.562, cache 72.53 %, accept
  2.441; bs1 155.68, p50 4.380, mean 4.629, accept 3.690.
- `inert2`: 8k 155.66, p50 27.302, mean 56.838, cache 70.29 %, accept
  2.562; bs1 157.42, p50 4.357, mean 4.560, accept 3.744.
- `inert3`: interrupted at 17:43:55 by the handover instruction; bench
  killed (exit 143); no metrics, not used.
- Compile count stayed **0** and hit/fallback count **0** through every
  round; per-round `runs/gate3/meta/*.txt` record loadavg, cgroup, node
  free, `numastat -p 101013`, `mx-smi` power/clocks, compile count.
- Warm vs cold: bs1 mean TPOT 4.629/4.560 warm vs 4.968/4.901/4.870 cold
  (~5–8 % lower); 8k out 155.7–189.9 warm vs 126.8–148.4 cold.

### 17:44–17:46 — stop + revert for handover
- Killed the inert3 bench, `ACTION=status` (supervisor 101011/child
  101013, health 200, zombies 5), `ACTION=stop` (stopped port=30000
  pid=101011; pidfile absent; zombies 6, the E supervisor became a Z).
- `python3 scripts/e2e_patch.py --revert` rc 0 (manifest action `revert`,
  py_compile OK). Verified: model sha `f360f778…`, environ sha
  `1b92f25f…` (pre-patch values), hook grep 0, EnvBool grep 0, wrapper
  absent, no MHC env in the tree; `mx-smi --show-process`: no process;
  cgroup current ~7.4 GB/640 GiB.

### 17:46–17:50 — handover documents
- Wrote `docs/handover.md` and `docs/process.md`; STATUS
  `HANDOVER_DONE`. No new experiments.

## 3. Failures / corrections (summary)

| # | Failure | Effect | Fix / correction |
|---|---|---|---|
| 1 | `GROUPS` is a bash **special variable**; the script saw `0` | A/A-1 r1 first attempt silently ran nothing (exit 0, no files, no server traffic) | renamed knob to `GSP_GROUPS`; bench sha `f21d23…`; attempt marked invalid |
| 2 | `itls` is a list-of-lists in 0.5.22 | per-request TPOT would be dropped | `gate3_record.py` handles nested; `segmented` check per request |
| 3 | `itls` in **seconds**, aggregate metrics in ms | per-request TPOT 1000× too small | multiply segmented ITLs by 1000 |
| 4 | HuggingFace offline | ~30–60 s retries per bench call, warning only | benign; server `/model_info` supplies the local tokenizer |
| 5 | `e2e_patch` broad pgrep matched the invoking SSH shell's text | first `--apply` rc=2 with the service already stopped | re-run from a command line without the literal launch pattern |
| 6 | Transient `ssh: Network is unreachable` (16:39) | one status check failed | single retry succeeded; TCP/host/service verified; no service action |
| 7 | **JIT-cold A/A-1** (serving-time Triton compiles, 434 cache files) | A/A-1 throughput/TPOT biased vs warm E/A/A-2 | A/A-1 demoted to auxiliary; discard round + compile checks for all warm arms; A/A-2 primary |
| 8 | **E hook unreachable**: serving `quant_mode` always `"none"` (`MX_ENABLE_FUSE_RMSNORM_QUANT` off) | E never activated: 0 hits/fallbacks/maps | arm stopped; **applicability negative** (not e2e); no E metrics |
| 9 | Subreaper supervisor becomes a Z under PID 1 on stop; detached launcher orphans | zombies 2 -> 6 | never kill; record; use SSH foreground children for starts/bench |
| 10 | Host load high/shared (42–63) | cross-round noise | record loadavg per round; warm/cold never mixed |

## 4. Durations

- Window: 16:15–17:46 (~91 min).
- A/A-1 (3 cold rounds incl. r1 no-op and retries): ~35 min.
- Stop + apply + check: ~2 min (after fixing the pgrep self-match).
- E service start (both weight-load passes + engine init): **28m55s**
  (16:53:46–17:22:41).
- Activation attempt + diagnosis: ~5 min.
- Warm baseline: iw0 + inert1 + inert2 ~15 min; inert3 interrupted.
- Stop + revert + verification: ~2 min.
- Docs: ~5 min.

## 5. Reproducible steps

1. **Pre-check baseline:** `ACTION=status`; health via urllib; env grep;
   `grep -c mhc_pre_epilogue.so /proc/<child>/maps`; `#new-token`
   distribution; hit count; `mx-smi --show-process`; cgroup/free/numastat.
2. **A/A round (cold):**
   `CACHE_FLUSH=1 SEED=0 GSP_GROUPS="8k bs1" bash scripts/gate3_bench_mhc.sh <outdir> <tag>`
   (8k: 8 groups × 8 prompts, 7782+410, output 64, c=15, warmup 15; bs1:
   8 prompts, output 512, c=1, warmup 2; `--flush-cache`).
3. **Normalize:** `scripts/gate3_record.py --run-dir <outdir> --tag <tag>
   --scenario 8k|bs1 --config <frozen config> --candidate <name>`
   (nested `itls`, seconds→ms).
4. **Per-round meta:** `bash scripts/arm_round_meta.sh <tag> <log>`.
5. **Patch:** `python3 scripts/e2e_patch.py --apply|--check|--revert` from
   a shell without the launch-pattern literal.
6. **Activation:** `bash scripts/arm_activation_check.sh <log>`
   (supervisor-child resolution, env, maps, `#new-token`, hits/fallbacks,
   memory, GPU).
7. **JIT discipline:** after start, one full discarded round; then measured
   rounds; record `grep -c "to compile after serving started" <log>` before
   and after each; a measured round with a new compile is invalid.
8. **Stop/revert:** `ACTION=stop /root/metax_sglang_start_0522.sh`;
   `python3 scripts/e2e_patch.py --revert`; verify hashes
   `f360f778…`/`1b92f25f…`, hook/envbool 0, wrapper absent, no GPU process.

## 6. Lessons carried to `docs/kda_experience.md`

- Activation must be proven on the **actual serving call path**, not just
  by deploying a hook: check the `quant_mode`/branch the deployed config
  reaches (here `fused_quant` was off).
- Cold/warm JIT is a first-class confound: one discarded full round after
  every start; per-round compile-line counts; never compare cold with warm.
- Bash special variables (`GROUPS`) can silently no-op a benchmark; always
  verify the bench produced files and server traffic.
- `pgrep -f` on a command pattern can match the invoking shell; resolve
  service PIDs via the supervisor's children and keep launcher command
  text free of the pattern.
- Token trajectories in the cold GSP workload are not reproducible across
  rounds (8k 12/64 identical at best); use bs1 p50 TPOT as the primary
  metric and report the A/A band honestly.
- The container is ephemeral and PID 1 never reaps; copy evidence out and
  never kill zombies/restart the container.
