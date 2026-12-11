# Gate 3 result — candidate_005 e2e window (2026-12-10 23:34 → 2026-12-11 01:35)

Executor: this session (user authorization 23:15; coordinator window
announcement 23:32). Service lifecycle via
`/root/metax_sglang_start_0522.sh` (`ACTION=start|stop|status`), one arm per
start, stop + `mx-smi` check between arms. The service was stopped and the
patch reverted at the end; the window was handed back to the coordinator.
No service was touched outside the window.

## 1. What ran

| arm | start | env | rounds |
|---|---|---|---|
| S0 baseline | 23:34, ready 23:51 | none (`start_0522.sh` as-is; patch installed but OFF) | GSP ×3 |
| A/A baseline | 00:03, ready 00:26 | same as S0 | GSP ×7 + prefill seeds 2–5 |
| S5 full ON | 00:54, ready 01:18 | `QK_NORM_ROPE_CANDIDATE=1 QK_CAND_KV_IMPL=auto QK_CAND_ALLOWED_M_KV=4096,8192,16384 QK_CAND_ALLOWED_M_QLORA=none` | GSP ×4 + prefill seeds 2–5 |

S1 (guard-off) and S2–S4/S6 (per-switch inert) were skipped per the
coordinator's time control; S2–S4 are inert by construction (the patched
branch's first condition is the master env). Long-context group deferred.

Scripts: GSP `generated-shared-prefix`, 60 prompts, max-concurrency 15,
system 7782 + question 410, output 64, warmup 15, seed 0. Prefill `random`,
input 8192, output 64, 20 prompts, max-concurrency 1, warmup 5, seeds 2–5
(same seeds in both arms; seed 1 failed in the tokenizer-load step on the
baseline service and was replaced by seed 4/5).

Evidence: `runs/gate3_20261211/gate3-*.log` (23 logs), `analysis.txt`
(paired analysis), service logs
`/root/metax_sglang/launch.0522-20261211-000344.log` (A/A) and
`launch.0522-20261211-005421.log` (S5).

## 2. Per-round metrics

### GSP (out tok/s, median TTFT ms, median TPOT ms)

| arm | r1 | r2 | r3 | r4 | r5 | r6 | r7 |
|---|---|---|---|---|---|---|---|
| S0 | 345.66 / 625.71 / 27.94 | 459.30 / 450.06 / 25.48 | 461.78 / 519.79 / 22.66 | | | | |
| A/A | 395.31 / 495.44 / 25.30 | 444.39 / 468.12 / 25.15 | 469.02 / 448.02 / 23.84 | 455.87 / 437.54 / 23.60 | 482.65 / 459.21 / 23.64 | 469.75 / 383.89 / 23.32 | 480.32 / 378.84 / 22.56 |
| S5 | 410.22 / 403.67 / 25.43 | 464.50 / 481.93 / 23.49 | 456.45 / 446.42 / 22.44 | 436.82 / 532.86 / 22.47 | | | |

r1 is a startup/prefix-cache transient in every arm (S0 and A/A both
confirm it); the paired judgment uses r2+.

### Prefill (out tok/s, median TTFT ms, mean E2E ms)

| seed | baseline (A/A service) | S5 |
|---|---|---|
| 2 | 16.42 / 730.89 / 2294.14 | 44.84 / 720.70 / 840.02 |
| 3 | 22.05 / 662.34 / 1409.88 | 40.91 / 614.26 / 759.10 |
| 4 | 18.10 / 566.20 / 2046.53 | 41.78 / 566.12 / 885.98 |
| 5 | 28.94 / 353.67 / 1163.73 | 47.18 / 356.17 / 713.38 |

Raw generated token counts are identical per seed across arms (622/741/674
for seeds 3/4/5); the retokenized counts differ slightly (617 vs 619, 692 vs
692, 649 vs 646), i.e. the greedy trajectories diverged slightly (≤2 bf16
ulp prefill rows), but the workload size is the same.

## 3. Paired analysis (same round / same seed; positive = S5 better)

- GSP S5 vs A/A: TPOT +6.60 / +5.87 / +4.79 % (median **+5.87 %**); out
  +4.53 / −2.68 / −4.18 % (median −2.68 %); TTFT −2.95 / +0.36 / −21.79 %
  (median −2.95 %).
- GSP S5 vs S0: TPOT median **+4.39 %**; out median −0.01 %; TTFT median
  +3.52 %.
- GSP paired noise, A/A vs S0 (same positions): TPOT median −1.96 %;
  adjacent A/A rounds: TPOT median +1.35 % (max 5.21 %), out max 5.87 %,
  TTFT max 16.4 %.
- Prefill S5 vs baseline: TTFT +1.39 / +7.26 / +0.01 / −0.71 % (median
  **+0.70 %**); E2E +63.4 / +46.2 / +56.7 / +38.7 % (median +51.4 %);
  throughput +173 / +85.5 / +130.8 / +63.0 % (median +108.2 %).

## 4. Findings (why the e2e numbers cannot be attributed to the operator)

1. **The GSP arm never activates the candidate.** The first GSP prefill
   chunk is **8368 tokens** (`#new-token: 8368, #cached-token: 0` in the
   service log), not 8192; later chunks are ~400–500 tokens. None is in the
   guarded set {4096, 8192, 16384}, so `kv_allowed(m)` returns False and the
   deployed chain runs. Consequently `/proc/<pid>/maps` has no
   `qk_kv_cxx.so` and the GSP arm is a plumbing/null control. The GSP TPOT
   deltas (median +4.4…+5.9 %) are therefore **service-level drift**, not
   the operator — a fresh service runs a few percent faster than a service
   that has been loaded for a while. That drift is 5–10× the 0.5 % bar.
2. **The native path is not reachable from the deployed call site.**
   `get_swa_out_cache_loc` returns `swa_loc` as **int32**
   (`deepseek_v4_backend.py:4140`, HIP-radix variant `:2799`), while the
   native dispatch requires `swa_loc.dtype == torch.int64`. When the guard
   does pass (m=8192), the candidate runs the **Triton** implementation, not
   the native w8 kernel of `run_004`. Integration fix for a future window:
   cast `swa_loc` to int64 in the patch (or add an int32 native variant).
3. **The prefill E2E/throughput deltas are a baseline-service artifact.**
   The operator's measured cost is 55.32 → 18.92 µs per layer per rank at
   m=8192, i.e. **≈1.46 ms over 40 layers per 8K chunk** (Triton impl
   slightly less). The observed E2E difference is 0.7–1.5 s per request with
   identical token counts, similar TTFT (within ~7 %) and similar decode
   TPOT (6.3–7.5 ms both arms); the baseline runs carry ~1 s/request of
   extra queue/wait time. That is service/client state, not the operator.
4. **The only clean e2e metric (prefill TTFT) is inside the noise.** Its
   paired median is +0.70 % with per-seed spread −0.71…+7.26 %; the
   expected true effect is ~0.2–0.35 % (1.46 ms over a ~400–700 ms TTFT).
   The paired band is far above 0.5 %, so a 0.5 % judgment is not
   resolvable with this environment; adding pairs within the same services
   would not remove the between-service drift.

## 5. Verdict

**Gate 3 e2e: NOT DEMONSTRATED (negative).** No operator-attributable e2e
improvement ≥ 0.5 % above the paired noise band was measured:

- GSP: guard-inactive by construction → null/plumbing control.
- Prefill: TTFT +0.70 % median, paired band −0.71…+7.26 %, below/inside
  the noise; E2E/throughput deltas are not operator-attributable.
- The service-level drift on the same metric (GSP TPOT, candidate inactive)
  is 2–6 %, which makes a 0.5 % e2e criterion unmeasurable in this setup.

Per the acceptance policy (e2e ≥ 0.5 % is required to keep the candidate
for e2e), candidate_005 is **not e2e-adopted**: record the negative result
and change direction. The operator-level result of `run_004` (2.94x/2.92x/
3.18x; 70.57/73.72/82.37 % util; decode bit-identical, prefill ≤2 bf16 ulp)
stands as operator evidence but does not translate into a resolvable
serving-level gain at this granularity.

## 6. Rollback and final state

- Service stopped (`ACTION=stop`, pid 412121); `mx-smi` shows no process on
  any GPU.
- Patch reverted: marker absent, `deepseek_v4_memory_pool.py` restored
  byte-identical to its backup, `qk_norm_rope_candidate.py` and `csrc/`
  removed, backup and pyc cleaned; `start_0522.sh` unchanged (no `QK_*`).
- The window was handed back to the coordinator. Per-arm zombie counts were
  not recorded in this window (the policy §5 rule was added afterwards);
  `ps` showed defunct `[sglang::schedul]` processes with PPID 1 after the
  stops. The next window must record `== zombies ==` before/after every arm.
  The deployment entry later gained a subreaper supervisor (policy §5.1a),
  so the pidfile PID becomes the supervisor and activation checks must use
  the service child.

## 7. Next directions (per the 90-minute rule, change direction)

1. Fix the `swa_loc` dtype in the integration (int32 → int64 cast or an
   int32 native kernel) so the native path is reachable before any future
   e2e attempt.
2. Re-examine the guard set against the real serving chunk sizes: the GSP
   workload produces 8368/≈450-token chunks, not 4096/8192/16384. Either
   widen the guard with measured shapes/range evidence or define a serving
   probe that actually exercises the guarded shapes on every request.
3. Design the next e2e to control between-service drift (bracketed
   OFF-ON-OFF with more rounds, or a within-one-process A/B if the
   integration allows), and use prefill TTFT (not E2E) as the metric.
4. Operator-level follow-ups remain: Q RoPE + KV chain in one launch, the
   Q-lora serving hook, PDL for launch-bound decode shapes.
