# Process record — indexer-mask-topk-c550

This is the operator-side process log: decisions, commands, results, failures
and corrections in time order. The conclusions are in `docs/handover.md`,
`STATUS.md` and `docs/results.md`; this file records **how** the work was
done and what went wrong, so it can be reproduced or audited.

Environment: MXC550-PL, MACA 3.10.0.10, mcPyTorch 2.10, Triton 3.6.0,
mcoplib 0.4.15+g28d5782; GPU4 (`MACA_VISIBLE_DEVICES=4`, logical 0),
`taskset -c 144-159`; remote host `root@10.140.158.130` over SSH (port 49459
until the 2026-12-11 container restart, then 49152); service 0.5.22 on
`127.0.0.1:30000`, owned by the coordinator and startable only by the window
executor.

## 1. 2026-12-10 — Gate 0 and Gate 1 (trace first)

1. Read the task, the DSV4.1 report (`/home/tk/work_new/data/dsv41_flash_metax_v0522_report.md`)
   and the local deployed tree. Decision: do not write kernels before
   measuring the in-scope chain from a production trace.
2. Parsed the coordinator's QA trace
   (`/tmp/dsv41-0522/profile-stage-cand/1796883584.064799-TP-0-DECODE.trace.json.gz`,
   copied to `runs/run_dev_gate0/trace/`) with `scripts/analyze_trace.py`:
   launch-correlation attribution (the indexer runs on side streams under
   `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=1`, so timestamp containment
   misassigns DRAFT/VERIFY bins).
   - Command: `python3 scripts/analyze_trace.py <trace> --out runs/run_dev_gate0/gate0_chain.json`.
   - Result: 0.554 ms/step in-scope; **4 mask calls/step**, not the 2 the
     task text claimed (80 launches / 20 VERIFY steps). Gate 0 PASS.
3. Gate 1: the report's §11.1 formula `Δ = 1 − 1/((1−f)+f/S)` gives a
   negative Δ; corrected to `Δ = f·(1−1/S)` in `docs/gate1.md`. The chain
   share 2.3–3.1% passed the 1% gate marginally.
4. Decision: target the mask and the torch block top-k, keep the selected
   score multiset exact.

## 2. 2026-12-10 15:00–16:10 — stop-window operator development (GPU4)

Runner: `scripts/stopwindow.sh` / `scripts/run_remote.sh` (tar+ssh, env
merge, `taskset -c 144-159`, `flock /tmp/kda_gpu4.lock`). All measurements
were in-process ABBA or graph-captured, not service e2e.

- **Coverage-guard Triton mask**: 166.1 -> 28.3 µs, 5.87x, 80.9% of the
  22.9 µs launch floor.
- **Exact native C++ mask** (`src/cuda_mask.cu`, cu-bridge): 21.8 µs,
  96.5% of floor, 7.7x; selected values identical.
- **Two-pass block selection**: 913.9 -> 410.1 µs, 2.23x, 103.5% of floor.
- **Long-lens mask**: 131072 stayed at 11.3% util; eight store-path probes
  (unconditional / run-structured / one-hole / random / native predicated
  b128 / read-kept) localized it to C550 partial-line write RMW, not a
  kernel bug (`runs/run_dev_stopwindow/bench_rows60_lens131072_diag*.json`).
- Failures and fixes this window:
  - `nvcc --version` -> `gomxccbin: No such file or directory`: export
    `CUCC_PATH`/`MACA_PATH`.
  - `__macro_mxcc.h` not found: add `-I$CUCC_PATH/include -I$MACA_PATH/include`.
  - In-tree JIT `amax_topk_blocks` failed the same way: root cause
    `kernels/jit/utils/compile/toolchain.py::base_include_paths()` omitted the
    MACA paths; fixed in `docs/patches/0001-dsv4-jit-candidate-topk.patch`
    (~45 min).
  - Triton `other cannot be provided without mask`, `Mask must have boolean
    scalar type` (uint8 `~keep`): cast/argument fixes.
  - mcoplib `Dtype value [int64] not in the allowed options: [int32]`;
    `page_indices must be 2D contiguous` (cached buffer sliced per call).
  - A failed import surfaced only as `MxcException: DestroyQueue failed`;
    the real traceback needed `grep -A25 Traceback`.

## 3. 2026-12-10 evening — rounds 3–6 (kernelization, v1→v2, fused, mcoplib)

1. **Consume kernelization + counters**: `SGLANG_OPT_DSV4_CAND_TOPK_JIT`
   consume 3.37–4.92x; per-step eager counters 1.3301 -> 0.4227 ms;
   16376 mask re-check 77.6% (the report's 41.8% was not reproduced and was
   withdrawn).
2. **Token top-k v1→v2** (the in-tree opt-in was already present):
   - Full-shape checker `src/check_token_topk_v2.py` -> `check_token_topk_v2.json`
     (`all_pass=true`; 4/16/60 rows, lens 8192/16376/65536/131072, captured
     width 1M, mixed, quant ties, NaN, consume-masked, underfill, zero-len;
     guard predicate 7/7).
   - `src/debug_v2_ties.py` -> `debug_v2_ties.json`: at quant 131072 the v1
     AOT picks 126.0 while the reference picks 127.0 (not a valid top-k); v2
     matches 60/60; v2 duplicates on all-NaN rows (6/8, out of contract).
   - Eager timing was host-bound/noisy (35–50 µs/launch), so all final
     numbers use CUDA-graph capture: `src/measure_token_topk_graph.py` ->
     `token_topk_graph.json` (v1->v2 22.8->16.9, 28.4->21.4, 67.8->46.2,
     98.1->73.8 µs; floor 8.42 µs).
3. **Fused block-select prototype** (`src/fused_block_select.py`, 2 kernels,
   nv radix template): correctness `check_fused_select.json`
   (all_pass_values=true; deployed torch reference; ties/NaN/zero-len/mixed
   covered); graph 80.8/82.2/108.5/182.3/292.2 µs at 8K–128K vs deployed
   756/759/714/753/836; 17.8x at 131072 but 27.2% util there; not integrated.
4. **mcoplib 0.4.15 deep dive** (`/home/tk/work_new/mcoplib-0.4.15`):
   - `topk_transform_v1` branch A `histogram_4096` (seq<=16384; 4096-bin
     12-bit FP16 histogram + SMEM scan) vs branch B two-pass 8-bit radix;
     v2 uses 256-bin radix levels. Measured v1 18.7 µs vs v2 11.0 µs per
     call; explanation in `docs/hardware_utilization.md` §5.
   - `topk_decode.cu` counter-evidence: prefill sampling window +41% but
     decode 191 vs 275 GB/s and set-equality failure at 107520; clean-rebuild
     warning (stale .o; half2 lane order LOW/HIGH). Recorded; do not repeat.
   - `fast_topk` contract (k=2048, fp32 unit column stride, int32 [B,2048],
     lengths, naive <=2048, 1024-bin + 4 radix rounds, all slots written,
     `import sgl_kernel`); chain H2/H3 12.2x/12.1x/7.9x/7.1x/5.2x at 8K–128K
     (`fast_topk_select.json`, `fast_topk_skipshort.json`, `probe_*.json`);
     not integrated.
   - McFlashInfer review (`cp_async.cuh`, `permuted_smem.cuh`) and special
     patterns A1–A3/B1–B2/D.1–D.2 written into
     `docs/hardware_utilization.md` §5–§6.
5. **Gate 3 request** (`docs/gate3_request.md`, 23:25): switches S1
   (`CAND_TOPK_JIT`) and S2 (`TOKEN_TOPK_V2`), ablation matrix, 8K + long GSP,
   expected bounds, rollback; tree defaults OFF verified by hash; patch
   `docs/patches/0001-dsv4-jit-candidate-topk.patch` + `0001-hashes.txt`
   reproduces the four file hashes.

## 4. 2026-12-10 23:32 window 1 — standby

Window 1 was executed by `kda-qknorm`; this session stayed off the GPUs and
off the service (CPU-only). No artifacts were produced here.

## 5. 2026-12-11 01:45–04:15 — Gate 3 window 2 (executor: this session)

Protocol: A/A-1 -> S1 -> S2 (S1+S2 skipped after the crash); each arm one
start/stop, warm 8K GSP (64 prompts, c15, warmup 15) plus cold rounds with
`--flush-cache`; env proof via `/proc/<pid>/environ`; 8-GPU check after each
arm. Bench: `scripts/gate3_bench.sh`; analysis `scripts/gate3_analyze.py`.

- A/A-1: cold 180.3/188.3/181.2 tok/s, warm 461.6/431.1/456.8.
- **S1 (`CAND_TOPK_JIT=1`) crashed the service**: cold r1 131.1 tok/s
  (−27.3% paired), then `failed to create memory handle, size 20971520`,
  `[vmm_map_nodes_to_gpu] ioctl map mem failed` (freeMem_ ~23 MB), prefill MoE
  `torch.empty` -> `RuntimeError: CUDA driver error: invalid argument`;
  the watchdog killed the process tree. S1+S2 skipped. Verdict: FAIL, flag
  stays OFF (`runs/gate3/analysis/crash_trace.txt`, candidate_031).
- S2 (`TOKEN_TOPK_V2=1`): warm 474.6/468.4/478.6 = +4.77% paired
  throughput, +8.39% TPOT (cold −0.46%). Recorded as KEEP at the time
  (candidate_030).
- Failures and fixes:
  - **No `curl` on the host**: health loops printed nothing and spun; switched
    to `/opt/conda/bin/python3 -c "import urllib.request; ..."` or `/dev/tcp`.
  - **Zombie pidfile**: after the S1 crash the pidfile PID was a zombie
    (`Z`, PPID=1); `kill -0` succeeds for zombies, so `start` refused
    ("already running"). Fix: `ACTION=stop` detects and removes the stale
    pidfile; stop-before-start became binding.
  - **RAS socket crash on restart**: S2's first start after the stale pidfile
    died in `rasSocketTerminate` (MCCL connect abort); a clean stop+start
    fixed it.
  - **Prefix-cache learning**: successive un-flushed rounds of one config rose
    196.9 -> 399.7 -> 386.6 -> 502.2 tok/s; introduced `--flush-cache` cold
    rounds and then the warm-primary/cold-auxiliary protocol.
  - **Bench shell bugs**: `GROUPS` is a bash special variable (group IDs `0`
    for root) so the script silently ran nothing — renamed to `BENCH_GROUPS`;
    missing MACA `LD_LIBRARY_PATH` -> `libmpi.so.40`, fixed in
    `gate3_bench.sh`.
  - **Benchmark request length != served tokens**: a GSP request built from
    7782+410 reports `#new-token: 8398` server-side; the bench JSON's
    `total_input_tokens/64 = 8376.5`. The coverage/activation table must use
    the served shape (policy 12).

## 6. 2026-12-11 10:10–11:10 — S2 recheck (OFF-ON-OFF + A/A-2)

The coordinator ordered a recheck with an explicit A/A-2 band and "discard
the first warm round". Activation proof per policy 12:

- S2 env `CAND_TOPK_JIT=0 / TOKEN_TOPK_V2=1`; `/start_profile` + a 5-token
  `/generate` + `/stop_profile` produced 8 TP traces; the v2 JIT kernel
  `sglang::topk_mode_1::topk_main_kernel<false,2,(TopKMode)1>`
  (`topk_v2.cuh:574`) appears 9 times on TP-0/TP-7, and the v1 AOT
  `topk_transform_kernel<512u,false,4096u>` 15 times from the remaining call
  sites.
- A/A-2 env both 0; `launch.gate3b-aa2.log` has 0 v2 JIT build/load lines
  (baseline zero hits).
- Rounds: A/A-1 186.4/469.3/471.4; S2 201.2/403.4/464.6; A/A-2
  186.4/477.5/428.6 tok/s. Primary (w1 discarded): S2 vs A/A-1 median
  **−7.75%**; A/A band **[−9.09%, +1.75%]** -> **S2 NOT confirmed**;
  candidate_030 superseded by candidate_032 (`reject`). The A/A-2 arm itself
  swung −9.09%, so 3-round warm noise exceeds the operator bound.
- The service was stopped, port 30000 free, no GPU process; 111 defunct
  `sglang::schedul` zombies remained (harmless) — process checks must filter
  `Z`, not rely on pgrep/`kill -0`.

## 7. 2026-12-11 ~10:40–12:00 — evidence contract, lifecycle, new direction

- Wrote/updated `docs/kda_experience.md` (216 -> 551 lines) with this round's
  cases, the Wiki review, mcoplib/McFlashInfer experience and suggestions.
- Evidence contract v2 (policy §7): `scripts/gate3_freeze.py` (pre/post
  freeze; git unavailable on the host -> version string + per-file sha256),
  `scripts/gate3_record.py` (normalized per-arm rows), `gate3_bench.sh`
  now runs `--output-details --cache-report` and tees the full log.
- Lifecycle (policy §5.1a): subreaper supervisor default
  (`SGLANG_USE_SUBREAPER=1`); pidfile = supervisor, service child via
  `pgrep -f 'python -m sglang.launch_server'`; zombie rules.
- Host OOM rule (policy §8): no single-node `numactl --membind`; pre-service
  memory/NUMA snapshot; `scripts/gate3_numastat.py` monitor (stop at <10%
  node headroom). Script audit: no memory binding in this task, only
  `taskset -c 144-159`.
- New direction Gate 0/1 (`docs/fusion_gate01.md`): the 5 roles are 12
  launches/step (553.9 µs); only F1 (source-side maxima + block top-k + keep)
  legally fuses to one kernel; e2e ceiling 2.52%, F1 upper bound 1.20%,
  realistic 0.84%. Implemented `src/fused_select_1k.py` (streaming 1-kernel,
  no scratch) + `src/check_fused_select_1k.py`; `py_compile` only, no GPU
  run (container restart + mhcplain window).

## 8. 2026-12-11 12:18 — container outage and recovery

- 12:18: `49459` unreachable (ping/TCP fail); 49300 (0.5.21) unaffected and
  out of bounds. This session halted all remote operations; stale background
  ssh sessions from the closed A/A-1/S2/A/A-2 arms exited 255 (connection
  drops, no retries).
- 12:35: old container restarted; new SSH port **49152**; rootfs temporary:
  `/root/metax_sglang`, `/root/kda-tasks`, `start_0522.sh` lost; 8 GPUs and
  `/mx-data` models present. Remote-only evidence (profiler traces, remote
  `runs/gate3b/`) lost; local copies remain.
- 16:15: coordinator restored the 0.5.22 baseline on 49152 and made it
  healthy; the mhcplain window (A/A-1 -> E -> A/A-2) owns the 8 GPUs; this
  session went CPU-only. Port audit: all operational references switched
  from 49459 to 49152 (6 ssh scripts, `AGENT_TASK.md`, `task.yaml`,
  `docs/kda_experience.md`).
- Handover to KDA-Pilot: `docs/handover.md` + this file; no new experiments
  were started.

## 9. Reusable commands

```bash
# Gate 0 trace attribution (CPU)
python3 scripts/analyze_trace.py <trace.json.gz> --out runs/run_dev_gate0/gate0_chain.json

# GPU4 operator bench (service stopped, GPU4 free)
MACA_VISIBLE_DEVICES=4 taskset -c 144-159 /opt/conda/bin/python3 -m src.bench_chain ...

# Token top-k v1/v2 full-shape check + graph timing
python3 src/check_token_topk_v2.py
python3 src/measure_token_topk_graph.py

# Fused select (2-kernel prototype) correctness + graph
python3 src/check_fused_select.py
python3 src/bench_fused_graph.py

# Fused select 1-kernel (not yet GPU-tested)
MACA_VISIBLE_DEVICES=4 taskset -c 144-159 /opt/conda/bin/python3 -m src.check_fused_select_1k

# Gate 3 e2e (run on the service host; never starts/stops the service)
CACHE_FLUSH=0 BENCH_GROUPS=8k bash scripts/gate3_bench.sh runs/<win> <arm>_w1
python3 scripts/gate3_analyze.py runs/<win> --round-mark w

# Evidence contract v2 (host)
python3 scripts/gate3_freeze.py runs/<win> --phase pre --log <launch.log>
python3 scripts/gate3_record.py runs/<win> --freeze runs/<win>/freeze.json
python3 scripts/gate3_numastat.py --pid auto --rounds 3 --interval 60 --out runs/<win>/numastat.jsonl
```

## 10. Corrections ledger (wrong -> right)

| wrong | right | where |
|---|---|---|
| report's Δ formula negative | `Δ = f·(1−1/S)` | `docs/gate1.md` |
| "mask 2 calls/step" | 4 calls/step (trace) | `docs/gate0.md` §6 |
| long-lens util 41.8% / 4.7% | 16376: 77.6%; 131072: 11.3%; select 78.4% | `docs/results.md` |
| S2 window-2 +4.77% = gain | recheck −7.75% paired, inside A/A band -> negative | `docs/results.md` §13 |
| 49459 endpoint | 49152 (old container restarted) | `STATUS.md` §17-§19 |
| "5→1" means one kernel for all 5 roles | only F1 (3 launches) is legal | `docs/fusion_gate01.md` |
| pidfile = service | pidfile = subreaper supervisor; child via pgrep | `STATUS.md` §14 |
| `kill -0` / pgrep as liveness | filter `Z` states; zombies are unreaped | `STATUS.md` §13 |
