# Handover — mhc-pre-plain-c550 → KDA-Pilot

**Date:** 2026-12-11 ~17:50 CST. **From:** Claude (kda-mhcplain window).
**To:** KDA-Pilot. This is the final action of the Claude-side KDA session;
no new experiments were started for the handover. The in-flight third warm
round (`inert3`) was interrupted by the handover (bench killed, exit 143;
no metrics).

## 0. Identity and environment

- **Task:** DeepSeek-V4.1-Flash-W4A8 delayed-pre mHC `mhc_pre`/`mhc_post`
  on MetaX C550 / MACA 3.10, single instance (no PD/CP/DCP/disaggregation).
- **Local workspace:** `/home/tk/work_new/data/kda-tasks/mhc-pre-plain-c550`.
- **Remote:** `root@10.140.158.130 -p 49152` (key
  `/home/tk/.ssh/id_rsa_metax`), tree `/root/kda-tasks/mhc-pre-plain-c550`.
  **Container 49152** is the current one; **49459 is deprecated** (old
  container lost, its data invalid). 49300 (0.5.21) is another task —
  read-only, never operate it.
- **GPU:** task operator development/benchmarks use **GPU1 only**
  (`CUDA_VISIBLE_DEVICES=1`, `taskset 96-111`); the e2e serving window used
  the TP8 service on **GPUs 0-7**. At handover the service is stopped and
  all 8 GPUs are free (`mx-smi --show-process`: no process).
- **Session/resume id:** `e1ac1fd1-1943-4168-841d-3f6a6c83f53e`.
  Transcript: `/home/tk/.claude/projects/-home-tk-work-new-data-kda-tasks-mhc-pre-plain-c550/e1ac1fd1-1943-4168-841d-3f6a6c83f53e.jsonl`.
- **Model:** `/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel`.
- **Serving:** 0.5.22; entry **only** `/root/metax_sglang_start_0522.sh`
  (sha256 `03bb85b3a059597201f65c0ce6f27ff592914c1a6b056a5d3babf4d5ec29229f`);
  `SGLANG_USE_SUBREAPER=1` by default; the pidfile
  `/root/metax_sglang/sglang_0522.30000.pid` holds the **supervisor** PID,
  the service is its child (find with `pgrep -P <pidfile-pid> -f
  sglang.launch_server`).

## 1. Current state at handover (verified 2026-12-11 ~17:45)

- **Service STOPPED.** `ACTION=stop` output: "stopping subreaper supervisor
  pid 101011; stopped port=30000 pid=101011". Pidfile absent, no
  `sglang.launch_server` process, `mx-smi --show-process` says "no process".
- **E patch REVERTED.** `python3 scripts/e2e_patch.py --revert` (rc 0,
  manifest `runs/e2e_patch/manifest-20261211-165318.json`, now action
  `revert`, py_compile OK) restored the pre-patch files:
  - `deepseek_v4_mhc.py` sha256
    `f360f77867157edb0d1bab7bad0435a9bb384e3c551993d2ce7bfe6ee54f6fde`
  - `environ.py` sha256
    `1b92f25f7fe67b378d42fb6e80821545f944163314deca3e32b47e64e4ba1c80`
  - `.../kernels/ops/layernorm/mhc_pre_ext.py` **absent**;
    `grep SGLANG_OPT_MHC_PRE_BITWISE_EXT` in model+environ = **0**.
- **Workspace retains:** `src/mhc_pre_ext.py` (`f083b6ce…`),
  `build/mhc_ext/mhc_pre_epilogue.so` (`b5e0de11…`), all scripts, and the
  `runs/gate3/*` evidence (remote). The deployed serving tree is back to the
  baseline state.
- **Zombies: 6** (PID 1 is `sleep inf` and never reaps): 166, 630
  pre-existing; 5986 the stopped baseline supervisor; 74102, 95395 launcher
  orphans from a detached bench queue; 101011 the stopped E supervisor.
  **Never kill a zombie; never restart the container** — coordinator only.
- **Memory:** cgroup `memory.current` ~7.4 GB / 640 GiB max after the stop;
  host `free -g` ~686 GB free. During the E service load the cgroup peaked
  ~482/640 GiB (75 %), no dmesg OOM.

**Verification commands:**
```bash
ssh -i /home/tk/.ssh/id_rsa_metax -p 49152 root@10.140.158.130 \
  'ACTION=status /root/metax_sglang_start_0522.sh; mx-smi --show-process'
# expected: "not running (pid=none)", port 30000 no listener, no process
grep -c SGLANG_OPT_MHC_PRE_BITWISE_EXT \
  /root/metax_sglang/python/sglang/srt/models/deepseek_v4_mhc.py   # 0
grep -c 'SGLANG_OPT_MHC_PRE_BITWISE_EXT = EnvBool' \
  /root/metax_sglang/python/sglang/srt/environ.py                  # 0
ls /root/metax_sglang/python/sglang/kernels/ops/layernorm/mhc_pre_ext.py  # absent
sha256sum /root/metax_sglang/python/sglang/srt/models/deepseek_v4_mhc.py \
          /root/metax_sglang/python/sglang/srt/environ.py
# f360f778… / 1b92f25f…
```

## 2. Completed work and conclusions

### 2.1 Operator-level (workspace; prior windows, still valid)

- **Candidate E — bitwise INT8/pack mHC pre epilogue**
  (`src/mhc_pre_epilogue.cu` + `src/mhc_pre_ext.py`): replaces the
  two-step `mcoplib.mhc.mhc_pre(none)` + `per_token_quant_int8(_pack)`
  with one epilogue that keeps the vendor `tf32_hc_prenorm_gemm` and
  reproduces the deployed big-fuse arithmetic/rounding bitwise.
  **35/35 shapes `torch.equal`** on every verifiable output; graph replay =
  eager at M=4/60/2539/4096. Same-run replaced-family speedup **1.33–1.46×**
  (17.15/17.66 µs vs 24.32/25.09 at M=4/60; 219.39 vs 292.74 at M=2539).
  Gate 1 e2e estimate **+2.45 % (bs1) / +2.54 % (bs15)** — but see §2.2:
  this replaced family is **not on the deployed serving path**.
- **Candidate F — fused post + next-layer pre** (prototype,
  `docs/gate0_post_next_pre_fusion.md`): kernel 1 writes the bitwise post
  output plus the pre-collapsed row; vendor projection unchanged; kernel 2
  runs the same epilogue reading the collapse row. **35/35 bitwise** on
  every verifiable output. Same-run family 17.66/23.30 µs at M=4/60 vs
  20.10/26.11 for E and 27.39/32.77 deployed → **3.30–3.55× vs deployed,
  1.07–1.19× vs ext**; Gate 1 estimate +3.33 %/+3.24 % TPOT
  (+0.83 %/+0.96 % over E). **Not integrated** (needs a cross-layer
  call-site patch, only M≤60, fallback for M>60).
- **Installed mcoplib contract skew:** mcoplib 0.4.15 (g28d5782) returns
  **4** values for the quantized `mhc_pre`, the model expects **5/6**.
  `MX_ENABLE_FUSE_RMSNORM_QUANT` / `_PREFILL` must stay **OFF** in every
  arm; the workspace wrapper provides the 5/6 contract but only on the
  int8/pack path.

### 2.2 Gate 3 candidate E — **APPLICABILITY NEGATIVE, not an e2e negative**

- E service start 16:53:46 (supervisor 101011 / child 101013, log
  `launch.0522-20261211-165346.log`), healthy **17:22:41**; env
  `SGLANG_OPT_MHC_PRE_BITWISE_EXT=1`, `_DEBUG=1`, `_LIB=.../mhc_pre_epilogue.so`,
  `_DUMP=/tmp/mhc_ext_dump`; hook grep 3; wrapper deployed; `.so` `LIB_OK`.
  After **2 × `#new-token: 8395` prefills and 79 `POST /generate 200`**:
  **MHC_EXT_HIT = 0, MHC_EXT_FALLBACK = 0, `/proc/101013/maps` = 0**,
  launch log 0 serving-time compiles.
- **Root cause (source-verified):**
  `deepseek_v2.py:2683-2684` sets
  `fused_quant = envs.MX_ENABLE_FUSE_RMSNORM_QUANT.get()`; that EnvBool is
  `False` by default (`environ.py:750`) and is absent from the serving env
  (the request requires it 0 because of the 4-vs-5/6 contract). Therefore
  `deepseek_v4_mhc.py::_maca_fused_pre` keeps `quant_mode = "none"`
  (lines 436-440) and never takes the `int8`/`pack_int8` branch. The patched
  hook condition `envs.SGLANG_OPT_MHC_PRE_BITWISE_EXT.get() and
  quant_mode != "none"` is **always false**. The deployed path is
  `mhc_pre(... quant_mode="none")` → BF16, with the downstream quant
  performed elsewhere; the family E replaces (mhc_pre int8 + separate
  per-token quant) is **not on the deployed serving path**.
- **No E metric exists or may be used.** Enabling
  `MX_ENABLE_FUSE_RMSNORM_QUANT=1` would activate the fused int8/pack path
  but is a *different operator/env*, currently blocked by the mcoplib
  4-vs-5/6 contract. Putting the hook at the downstream quant site would be
  a new candidate with its own activation proof and e2e estimate.
- Evidence: `runs/gate3/e/activation_pre.txt`,
  `runs/gate3/e/e_launch_failed_activation.log` (copy of the E launch log),
  `runs/gate3/e/8k_w0.jsonl` (invalid partial round), `docs/gate3_result.md`.

### 2.3 A/A-1 baseline — **JIT-COLD AUXILIARY ONLY**

Baseline service supervisor 5986 / child 5988, log
`launch.0522-20261211-154938.log`, healthy 16:15. Three cold rounds
(`CACHE_FLUSH=1`, seed 0, GSP 8k + bs1), **but** the log shows 8-rank
serving-time Triton compiles at **16:14:53, 16:31:29, 16:44:09-10**
(~2–3 s each, ~9 % of a 31 s 8k round) and 434 new `/root/.cache` files in
16:30–16:50. A/A-1 measured a **JIT-cold** service; E/A/A-2 reuse the hot
cache. A/A-1 is **auxiliary only** and was not used for any pass decision.
Round data (also `runs/gate3/aa1/normalized_*.json`):

| round | 8k out tok/s | 8k p50 TPOT | 8k mean TPOT | 8k cache hit | 8k accept | bs1 out tok/s | bs1 p50 TPOT | bs1 mean TPOT | bs1 cache | bs1 accept |
|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 130.32 | 41.905 | 67.763 | 72.01 % | 2.571 | 147.81 | 4.657 | 4.968 | 0 % | 3.439 |
| r2 | 148.37 | 43.505 | 59.170 | 71.53 % | 2.496 | 149.44 | 4.568 | 4.901 | 0 % | 3.486 |
| r3 | 126.80 | 27.512 | 74.459 | 70.43 % | 2.648 | 149.95 | 4.366 | 4.870 | 0 % | 3.504 |

Token identity across the three cold rounds is poor (8k 12/64, 12/64, 8/64;
bs1 3/8, 2/8, 3/8). Spread: 8k out 15.96 %, mean TPOT 22.77 %, p50 42.49 %;
bs1 out 1.43 %, mean TPOT 1.99 %, p50 6.42 %.

### 2.4 Warm-JIT baseline (inert-E / A/A-2-equivalent) — for future windows

Same service, E env ON but hook inert (functionally baseline). One full
**discarded** round `iw0`, then measured `inert1`, `inert2`; `inert3` was
interrupted by the handover (exit 143, no metrics). **0 serving-time
compiles and 0 hits throughout** (checked before/after each round).

| round | 8k out tok/s | 8k p50 TPOT | 8k mean TPOT | 8k cache hit | 8k accept | bs1 out tok/s | bs1 p50 TPOT | bs1 mean TPOT | bs1 cache | bs1 accept |
|---|---|---|---|---|---|---|---|---|---|---|
| iw0 (discard) | 175.32 | 29.822 | 47.708 | 68.47 % | 2.594 | 154.09 | 4.360 | 4.694 | 0 % | 3.641 |
| inert1 | 189.92 | 29.889 | 43.562 | 72.53 % | 2.441 | 155.68 | 4.380 | 4.629 | 0 % | 3.690 |
| inert2 | 155.66 | 27.302 | 56.838 | 70.29 % | 2.562 | 157.42 | 4.357 | 4.560 | 0 % | 3.744 |

Warm vs cold (same workload, host load recorded per round in
`runs/gate3/meta/*.txt`): bs1 mean TPOT 4.629/4.560 warm vs
4.968/4.901/4.870 cold (~5–8 % lower), 8k out 155.7–189.9 warm vs
126.8–148.4 cold. This **validates the JIT-cold (+ host-load) correction**;
cold and warm series must never be mixed.

## 3. Unfinished work / next steps (exact entry points)

1. **Any future E-like candidate must first prove activation.** The serving
   `quant_mode` is `"none"`; either (a) enable the fused RMSNorm-quant path
   (`MX_ENABLE_FUSE_RMSNORM_QUANT=1`) — a different operator/env currently
   blocked by the 4-vs-5/6 contract — or (b) place a new hook at the
   downstream quant site, with a new activation plan, shape coverage, and
   e2e estimate. Do **not** rerun the current E arm as-is.
2. **Warm-JIT baseline protocol for any e2e:** after every service start,
   run one full 8k+bs1 round (same `CACHE_FLUSH=1`, 8k warmup 15, bs1
   warmup 2, seed 0) that is **discarded, not a warmup**; then 3 measured
   rounds; a measured round with a **new** `to compile after serving
   started` line is invalid. The primary OFF baseline is the warm-JIT
   A/A-2-equivalent; A/A-1 (cold) is auxiliary.
3. **F integration (post + next-pre)** remains CPU-side: write the
   cross-layer call-site patch, then its own activation plan and a warm-JIT
   A/A (GPU work only when GPU1 is free per the task rule, or in an
   authorized service window).
4. **Normalize the warm rounds** (`inert1`, `inert2`) with
   `scripts/gate3_record.py --candidate inert_e_baseline` if a normalized
   form is needed; `inert3` must be rerun for a full 3-round warm baseline.
5. **16-group bs1 auxiliary series** (if wanted): separate workload, never
   mixed with the 8-group series.
6. **Copy evidence off the container** (`runs/gate3`, `runs/e2e_patch`):
   the container is ephemeral.

**Exact commands (from a command line that does not contain the literal
launch pattern, to avoid the `e2e_patch` pgrep self-match):**
```bash
# status / stop / start (no candidate env)
ACTION=status /root/metax_sglang_start_0522.sh
ACTION=stop   /root/metax_sglang_start_0522.sh
STARTUP_TIMEOUT=2400 ACTION=start /root/metax_sglang_start_0522.sh
# activation check (self-match-safe; resolves the service via the supervisor)
bash /root/kda-tasks/mhc-pre-plain-c550/scripts/arm_activation_check.sh \
  "$(ls -t /root/metax_sglang/launch.0522-*.log | head -1)"
# one cold round (discard or measure); GSP_GROUPS is the knob (GROUPS is a
# bash special variable and is silently ignored)
cd /root/kda-tasks/mhc-pre-plain-c550
CACHE_FLUSH=1 SEED=0 GSP_GROUPS="8k bs1" \
  bash scripts/gate3_bench_mhc.sh runs/gate3/<arm> <tag>
# per-round load/NUMA/GPU/JIT record
bash scripts/arm_round_meta.sh <tag> /root/metax_sglang/launch.0522-*.log
# patch tool
python3 scripts/e2e_patch.py --apply|--check|--revert
```

## 4. Key files, evidence and hashes

- **Local docs:** `docs/gate3_result.md` (full Gate 3 record),
  `docs/gate3_request.md`, `docs/gate3_window_checklist.md`,
  `docs/gate0_post_next_pre_fusion.md`, `docs/kda_experience.md`,
  `docs/handover.md` (this), `docs/process.md`.
- **Remote evidence (container 49152):**
  - `runs/gate3/aa1/` — A/A-1 raw JSONL + hashes, per-request, normalized
    rows, logs;
  - `runs/gate3/e/` — `8k_iw0/bs1_iw0`, `8k_inert1/bs1_inert1`,
    `8k_inert2/bs1_inert2` raw + hashes; `activation_pre.txt`, `apply.txt`,
    `check.txt`, `config_e.json`, `e_launch_failed_activation.log` (copy of
    the E launch log), `8k_w0.jsonl` (invalid partial);
  - `runs/gate3/meta/` — per-round loadavg, cgroup, node free, numastat,
    `mx-smi` power/clocks, JIT compile count;
  - `runs/gate3/handover/` — `status_before_stop.txt`, `stop.txt`,
    `revert.txt`;
  - `runs/gate3/config_baseline.json`;
  - `runs/e2e_patch/manifest-20261211-165318.json` (apply→revert);
  - baseline log `launch.0522-20261211-154938.log` (A/A-1, 0 hits);
    E log `launch.0522-20261211-165346.log` (copy saved).
- **Hashes:** start `03bb85b3a059…`; bench `f21d23a8d048…`;
  e2e_patch `f64bec165fba…`; wrapper `f083b6ce6fc2…`;
  `.so` `b5e0de1150c9…`; gate3_record `131983eb1551…`;
  arm_activation_check `9083aed51ba0…`; arm_round_meta `6b381b16e988…`;
  config_baseline `9893d3461fa8…`; config_e `3e58ea8060af…`.
- **Old-container data is invalid** (49459 lost 2026-12-11 ~12:18). Do not
  mix any old JSON/logs into new rows.

## 5. Risks and forbidden actions (binding)

- **Policy 12 (activation):** no e2e without proving activation —
  candidate env in `/proc/<service-child>/environ`, hook/wrapper deployed,
  `.so` maps ≥1 after a request, `MHC_EXT_HIT` shapes matching the server's
  actual `#new-token` distribution (new container: 8395 = 8192+203, merged
  chunks up to 16331; old 8368 is historical), and fallback counts. An
  unactivated arm is invalid; stop and fix, never judge on it.
- **§7.9 cold/warm:** never mix cold (`CACHE_FLUSH=1`) and warm series; a
  cold series must be a complete A/A-1→E→A/A-2 with its own baseline; a
  warm series discards its first warm round; compare only within a series.
- **§7.10 JIT:** after each service start, one full discarded round; a
  measured round with a new `to compile after serving started` line is
  invalid. A/A-1 is JIT-cold auxiliary; warm baselines are primary.
- **§8 NUMA/OOM:** no `numactl --membind=<single node>` (service or bench;
  `taskset` only). Record `numactl --hardware`, cgroup `memory.max`,
  `free -g`, `/proc/pressure/memory` before; `numastat -p <child>` and
  per-node free during; stop adding load if the cgroup approaches ~90 % or
  an OOM appears. Never restart the container; coordinator only.
- **Zombies:** PID 1 is `sleep inf` and never reaps. Never kill a zombie;
  each service stop leaves its supervisor as a Z (+1); detached launcher
  orphans add more. Prefer running starts/bench as SSH foreground children
  so their shells reap them.
- **Service control:** only `/root/metax_sglang_start_0522.sh`; pidfile is
  the supervisor; the service child is found with
  `pgrep -P <pidfile-pid> -f sglang.launch_server`; never use 49459; never
  operate 49300 (0.5.21); container 49152 is temporary/ephemeral.
- **Tooling traps:** `GROUPS` is a bash special variable — use
  `GSP_GROUPS`. `e2e_patch.py` refuses if its broad `pgrep -f "python -m
  sglang.launch_server"` matches the invoking shell's own command text;
  run apply/check/revert from a command line without that literal.
  The benchmark attempts a HuggingFace lookup (offline retries ~30–60 s
  per invocation) but proceeds with the server-provided local tokenizer;
  this is noise, not a failure.
- **Host load is high and shared** (~40–63 during this window); record
  `/proc/loadavg` per round and treat cross-window comparisons cautiously.

## 6. Resume / acceptance advice to KDA-Pilot

- Resume from `e1ac1fd1-1943-4168-841d-3f6a6c83f53e`; first verify the
  container/state with §1's commands. The deployed tree must be baseline
  (hashes above), service stopped, GPUs free.
- Treat the E candidate as **applicability-negative**: the operator is
  correct and fast, but its replaced family is not on the deployed serving
  path. Do not rerun E as-is and do not reuse its Gate 1 estimate as an e2e
  expectation.
- For any new candidate: activation plan + shape coverage first; zero
  baseline hits; candidate hits/fallbacks/maps; then one discarded warm
  round and 3 measured warm-JIT rounds with per-round compile checks.
  Primary metric: **bs1 p50 TPOT**; 8k is record-only. If the bs1 A/A band
  is ~±6 %, a ~2.45 % effect cannot "exceed the band": record
  **unresolved/negative**, never a forced pass.
- F (post+next-pre) is the stronger device-side result; integrating it at
  the correct call site (and verifying the serving path actually uses the
  post/non-collapsed pre calls) is the natural next direction, with its own
  activation proof.
- Copy `runs/gate3` and `runs/e2e_patch` off the ephemeral container before
  any container change.
