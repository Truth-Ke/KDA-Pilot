# run_005 preparation (CPU-only, 2026-12-11 11:25)

Prepared while the idxmask window is still open; no service start/stop, no
GPU job. This is the exact plan for the first GPU2 action after the
coordinator announces the window closed.

## 1. What was pre-built / verified on CPU

- **Native extension pre-built** in the host cache with
  `CUDA_VISIBLE_DEVICES=` (no CUDA runtime):
  `TORCH_EXTENSIONS_DIR=/root/.cache/qk_torch_ext python -c "from csrc.kv_cxx import load; load()"`
  → `PREBUILD_OK True`, `.so` at
  `/root/.cache/qk_torch_ext/qk_kv_cxx/qk_kv_cxx.so` (mtime 2026-12-11
  11:24). The copied `cuda.cu` contains `0xffffffffffffffffull` and
  `int32_t` (the new int32/int64 loc template and 64-bit shuffle mask). The
  KDA build stage should reuse this cache (same source/source hash).
- **Python guard check** (host, no GPU):
  `QK_CAND_ALLOWED_M_KV=2464,3336,4096,6505,7337,8192,8368,16384
  QK_CAND_ALLOWED_M_QLORA=none` →
  `_CXX_SHAPES={4096:2, 8192:8, 8368:8}`, `_KV_IMPL=auto`,
  `kv_allowed` True for all eight shapes, False for 15/1024/20000,
  `qlora_allowed(8192)=False`.
- **`eval/cases.py` sweep**: `PREFILL_M=(1024, 2464, 3336, 4096, 6505,
  7337, 8192, 8368, 16384)` plus decode buckets and DSpark verify shapes.

## 2. Hash list (build stage recomputes and pins these)

```
27edb68d71a730e8cfb32b46737102480b02742af1fe653031a3b17ec841a12f  src/candidate.py
1b478290f7d17793d1dc5fca020650070f6871030b76714abb9eb2b04c196c7b  eval/cases.py
b26d146d4496e12b09832b14e329ee839ec29e4004d4a1160623542d51ceea8e  eval/reference.py
7f30999cc201f7ab3af96136e70224493db6b3b9cb007e80547eb35e969ac895  eval/deployed.py
7a5c5b7631ba5be27ec3d1a0ad4106f074c743f03dc0b406e2d7be306a86d0bd  eval/validate.py
3e9afc5e9cce386cb926ca169e57c15a5f0047642bd5fdf9777c1363ed6d8aab  eval/benchmark.py
7d4c98e665694f80ce6ba297b42fb4bf631f2ffeef405957cb2d2fc07eb63527  scripts/runner.py
b59a43b1ecfaab6af518719813f348b86a2411661c3695c0bf6032fd48f28f81  scripts/trace_report.py
8f3fcc8d10f8666ad57e55bc36b44fd59a8486d2af5ccb2f45589c676e952da3  csrc/kv_norm_rope_store.cu
f69803b96681f7b07c4563585598550c72b933b2f0330b0893e0fa4a5365b779  csrc/kv_cxx.py
```
combined source hash (expected; the build recomputes):
`e8529c512cb9a583a85b380d06ed00c209c9083d1da21f329950848e870c31e2`.
The `run_004` hash `d625c3d9…` is superseded; the new binary hash will be
the build's `scripts/runner.py` copy hash (unchanged runner
`7d4c98e6…`).

## 3. Exact run_005 commands (GPU2 only; after the coordinator's window-closed notice)

```bash
cd /root/kda-tasks/qk-norm-rope-c550   # local workspace; remote_kda syncs it

ENV="TASKSET=112-127 DEVICE=2 CANDIDATE_ID=candidate_006 \
QK_CAND_KV_IMPL=auto \
QK_CAND_ALLOWED_M_KV=2464,3336,4096,6505,7337,8192,8368,16384 \
QK_CAND_ALLOWED_M_QLORA=none"

env $ENV bash scripts/remote_kda.sh build run_005
env $ENV bash scripts/remote_kda.sh validate run_005
env $ENV bash scripts/remote_kda.sh benchmark run_005
```

- `remote_kda.sh` runs `scripts/gpu_guard.sh` before every stage (GPU2 must
  show 0 % and no process; no stacking), refuses any other `DEVICE`, and
  syncs the tree to `/root/kda-tasks/qk-norm-rope-c550` (excluding `runs`).
- `runs/run_005/candidate.txt` is pre-seeded on the host as
  `candidate_006 kvchain_int32_8368_range`; the build stage also creates it
  from `CANDIDATE_ID` if missing.
- The benchmark stage uses `taskset -c 112-127`; validate does not need the
  taskset but runs on GPU2 via `CUDA_VISIBLE_DEVICES=2`.

## 4. What run_005 must establish (for the next Gate 3 request)

1. **Correctness of the changed kernel**: int32 and int64 `loc` (the
   deployed caller passes int32), the 64-bit shuffle mask, and the
   representative service shapes 2464/3336/4096/6505/7337/8192/8368/16384
   vs the deployed chain (decode bit-exact; prefill ≤2 bf16 ulp).
2. **Per-shape speedup/util** on the guarded shapes. The new shapes
   (2464/3336/6505/7337/8368) decide whether the `[2048,16384]` range guard
   is justified; 1024 and decode/verify stay on the deployed kernels.
3. **No unguarded regression** (1 % band) and the A/A gate.
4. After the run: update `docs/dispatch_table.md`, `candidates.jsonl`,
   `benchmark.csv`, STATUS, and pin the new source/binary hashes. Then apply
   for the Gate 3 retry window with the token-identical prefill TTFT
   (`--random-input-len 8192 --random-output-len 1`, seeds 2–5, paired) and
   the GSP short retry with the 8368 guard, including the policy §12
   activation preflight and the §5 zombie hygiene.

## 4b. Freeze manifest to capture for the later e2e (policy §7)

At the e2e window, record in `docs/gate3_result.md`: `git -C
/root/metax_sglang rev-parse HEAD` and `git status --porcelain`; `sha256sum
/root/metax_sglang_start_0522.sh`; the patch manifest (anchor→patch diff
sha256 and the installed `qk_norm_rope_candidate.py` / `csrc/
kv_norm_rope_store.cu` hashes); `uname -a` / OS; MACA, torch, mcoplib,
flashinfer, sglang versions from the launch log; model path/revision and
W4A8 per-channel; TP8/DP1/EP1; hicache/radix/CUDA-graph/DSpark settings;
bench client path/version, prompt sets/IDs/lengths/seeds, warmup. Use
`--output-details --output-file` for per-request records and keep failures.

## 4c. Memory/NUMA hygiene (policy §8)

- No `numactl --membind` anywhere; only `taskset -c 112-127` (CPU affinity).
- Before every stage `scripts/remote_kda.sh` now runs
  `scripts/mem_snapshot.sh`: `numactl --hardware`,
  `/sys/fs/cgroup/memory.max`, `free -g`, `/proc/pressure/memory`,
  `numastat -m`. For the later e2e window, the same snapshot is recorded in
  `gate3_result.md` before start, and `numastat -m` + `numastat -p
  <server_pid>` are checked during the run (stop if a node's headroom is
  <10%; stop the arm on dmesg oom-kill).
- 8× scheduler ranks are ~100+ GB host RSS per rank; do not run the 8-GPU
  TP8 baseline if the cgroup/numa binding cannot be relaxed.

## 4d. After the coordinator's `go` (new container on port 49152)

1. Verify the new SSH port (`scripts/remote_kda.sh` defaults to
   `SSH_PORT=49152`) and that `/root/kda/scripts/kda.py` exists (the
   coordinator synced `/root/kda-tasks/qk-norm-rope-c550`; `/root/kda` may
   still be missing). If KDA is missing, report to the coordinator — do not
   self-deploy.
2. Run `scripts/mem_snapshot.sh` and `scripts/gpu_guard.sh`; record the
   snapshot.
3. The prebuilt extension cache `/root/.cache/qk_torch_ext` was lost with
   the container; the build stage recompiles from source (CPU compile, no
   GPU allocation), so the build may take a few minutes.
4. Then build/validate/benchmark run_005 as in §3.
5. After run_005: re-pin the source/binary hashes for the new container and
   regenerate `docs/dispatch_table.md` (the old `d625c3d9…`/dispatch table
   belong to the previous container); update candidates/benchmark/STATUS.

## 5. Constraints

- No service start/stop in this phase; the 0.5.22 service stays under the
  coordinator/idxmask.
- GPU2 only, one process at a time; never touch other GPUs.
- Do not use the source-tree start script copy; the next window's service
  lifecycle follows policy §5 (stop before start, no zombie kills, record
  the `== zombies ==` count) and §5.1a (subreaper supervisor: the pidfile
  PID is the supervisor; use the service child from
  `pgrep -f 'python -m sglang.launch_server'` for /proc env/maps; fall back
  to `SGLANG_USE_SUBREAPER=0` only if the supervisor start fails).
