# Run log — GAP-IDX-01

## 2026-12-14 05:15–05:2x CST — resume on container 49477 (W1 window closed)

Coordinator: W1 Gate 3 window ended (~05:2x), service stopped, container
stable. This task resumed for **single-GPU Gate 1 work only**; the service is
never started/stopped/signalled by this task.

### Container / platform probe (read-only)

| item | probed value | source |
|---|---|---|
| SSH | `ssh -p 49477 root@10.140.158.130` | coordinator |
| hostname | `kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0` | `hostname` |
| MACA / KMD / BIOS | `3.10.0.10` / `3.4.24` / `1.30.0.0` | `mx-smi -i 7` (2.3.4) |
| PyTorch | `2.10.0+metax3.10.0.4.dsv41` | `python -c` |
| mcTriton | `3.6.0` (`/opt/conda/lib/python3.10/site-packages/triton`) | `python -c` |
| DeepGEMM | `0.6.0+maca3.10.0.4.dsv41torch2.10` | dist-info |
| mcoplib | `0.4.15+g28d5782.maca3.9.0.31.torch2.10` | dist-info |
| model | `/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel` | `ls` |
| service | **stopped** (`pgrep -af '^/opt/conda/bin/python -m sglang.launch_server'` → none) | SSH |
| `mx-smi --show-process` | no process found (all 8 cards idle) | SSH |
| other sessions | CPU-only builds/probes by other KDA tasks (no GPU process at probe time) | `ps` |

### GPU selection (rules §6)

| item | value |
|---|---|
| physical id | **GPU#7** (`KDA_GPU_ID=7`) |
| PCI bus id | `0000:e4:00.0` |
| UUID | `GPU-47586373-e8d8-6161-b128-fd4d78a86b6b` |
| memory / util / state at probe | 859/65536 MiB, 0 %, Available |
| NUMA node | 6 |
| local CPU list | `96-111,224-239` → `taskset -c 96-111,224-239` |
| reason | idle; the other active session's probe referenced GPU6, so GPU7 was chosen to avoid overlap |

GPU work is executed only with `CUDA_VISIBLE_DEVICES=7
MACA_VISIBLE_DEVICES=7` and `taskset -c 96-111,224-239`, after a fresh
`mx-smi --show-process` check.

### Live tree (`/root/metax_sglang`, P0c integrated default OFF)

| file | sha256 | note |
|---|---|---|
| `v41_indexer/scoring.py` | `ec4928496d77418465551b1fec9d8a6bf566847f6d1c0b3cb68ec4fddedfc684` | identical to the local staged tree |
| `v41_indexer/dense_blocks.py` | `1cb202094fd5a4e9d1829d0684ae83d6b347b3a2fad305d6deafa74f6bb04898` | P0c-patched; `_consume_prefill_blocks` at `:448` (+3 lines vs the local `fa932837…` tree), `_consume_tile_blocks` `:471`, `topk_among_blocks` `:485` |
| `v41_indexer/publish_fast_topk.py` | `80f6bf13bd5aaff9265e4b58466b402aea4c83767e80398bb95576b02970f202` | P0c module present |
| `kernels/ops/attention/dsv4/index_logits.py` | `480a4039e41cfcb287df52eaea18074cfb3953ec24185b67c9fb5d37eb529339` | identical to local; has the `_max_seqlen_k_kwargs` shim |
| `kernels/ops/attention/dsv4/candidate_blocks.py` | `774a9b1d48ca7218f520d8c741f7013a839e23fa70422c793fb64060d2c55d4d` | deployed variant differs from local `d96e5cda…` (selection is P1-owned) |
| `environ.py` | `fa1d4273e968ab2e7d422a3924704f8365dfb5d384fa14b554af450488735c0d` | `SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK = EnvBool(False)` at `:787` |

The consume score path itself (`_consume_prefill_blocks` → `score_tiles` →
`int8_mqa_logits`) is unchanged by P0c; only the publish path is patched.

### Wheel API / headers (read-only; the queued CPU check)

DeepGEMM installed signature (live):

```
int8_mqa_logits(q, kv: tuple[Tensor, Tensor], weights,
                cu_seq_len_k_start, cu_seq_len_k_end,
                clean_logits=False, backend='maca_c', schedule_meta=None)
```

**No `max_seqlen_k`** — confirms the deployed `_max_seqlen_k_kwargs` shim takes
the no-compact-output path. Header SHA256 (read-only):

| header | sha256 |
|---|---|
| `include/kernels/mqa/mqa_epilogue.hpp` | `59d72dc02d0d234ed454326247b4978aaeffe575a71cc707c081c17ffdfa5d70` |
| `include/kernels/mqa/mqa_reduce.hpp` | `aecfb15e114e3dc8fc1e83833e2901843e973b64d848313c3d5bfc18d43a90c5` |
| `include/kernels/mqa/mqa_dtype_policy.hpp` | `ffe7dc3e5368099297ed48e438c9da2771a315a0cf1408d2a705abb0ad43ba6d` |
| `include/kernels/mqa/nonpaged/dense_kv128.hpp` | `5adf95cdb727220a7be9dcb90af678766f35986bd655d5c4e98e60e86752b032` |

The epilogue semantics are now confirmed from the headers (see
`docs/gap0.md` §2.3): `Int8MqaPolicy::Accum = INT4` (int32), int8 MMA
`16x16x16` on xcore1004, exact integer ReLU widened to fp32, weighted pair FMA
in fp32, **TF32 MMA cross-head-quad reduce**, and the **kv scale applied after
the cross-head reduction**.

### Actions / non-actions

- No service start/stop/signal; no write to `/root/metax_sglang`.
- Task dir `/root/kda-tasks/dsv41_flash__indexer_consume_candidate_scan_metax`
  did not exist → staged with `scripts/resync_after_container.sh
  --container-up` and hash-verified (manifest in `docs/resync_manifest.txt`).
- GPU7 `mx-smi --show-process` precheck repeated immediately before the Gate 1
  Step-0 probe.

## 2026-12-14 05:2x — Gate 1 Step 0: mcTriton int8 route PASS on GPU7

The container tree `/root/kda-tasks/dsv41_flash__indexer_consume_candidate_scan_metax`
was staged fresh (132 KB, 10 files, all `sha256sum -c` OK). GPU7 was idle; a
second `mx-smi --show-process` just before the probe showed an unrelated
session's `python` process on **GPU0** (140 MiB), so GPU7 stayed isolated.

Probe: `scripts/gate1_step0_probe.py` via `scripts/run_gpu7.sh`
(`CUDA_VISIBLE_DEVICES=7`, `taskset -c 96-111,224-239`), evidence
`runs/gate1_step0/probe.json` (copied back from the container).

| case | shapes | result |
|---|---|---|
| `int8_kn_M64_N64_K128` | A [64,128] int8 × B [128,64] int8 | **exact 4096/4096**, max abs 0, out int32 |
| `int8_nk_trans_M64_N64_K128` | A [64,128] × `tl.trans(B [64,128])` | **exact 4096/4096**, max abs 0 |
| `int8_heads32_N64_K128` | M=32 (heads) × N=64 × K=128 | **exact 2048/2048**, max abs 0 |

Lowering (from the compiled `warmup` artifact):

| stage | has int8 MMA | has `mxc_mma` | has `lds_trans` |
|---|---|---|---|
| `ttgir` | yes | (not yet at this stage) | **no** |
| `llir` | yes | **yes** | **no** |

Device: `MetaX C550-PL`, capability `(8, 0)`, 104 APs, 68.28 GB. This confirms
the Gate 1 Route-A legality on xcore1004: mcTriton int8 `tl.dot` is exact and
does not require `LDS_TRANS`, including the `tl.trans` spelling.

Remaining Gate 1 Step-0 items: MCTlassEx/Base inventory on the deployment SDK
(3.10.0.10) and the coordinator's operator-category confirmation
(Dense GEMM vs Reduction). The candidate kernel + correctness + standalone A/B
are next.

## 2026-12-14 W2b / W2a — parked (CPU-only)

- W2b (comm C6/C7 boundary) opened after the Step-0 probe; this task parked.
  No task GPU process remained (the probe exited 0); GPU7 was subsequently
  used by the `prefill_sparse_attn` P1 A/B (PID 195362, not this task).
- W2a (P0c model QA, OFF/ON service window, ~1.5–2 h): the coordinator owns
  the service; all 8 cards are service-occupied. This task stays parked and
  runs **no GPU work** until "W2a closed".
- CPU-side artifacts written while parked:
  - `solution/candidate_scores.py` — first mcTriton candidate-only int8
    kernel (WIP; the quad-TF32 epilogue path is optional; not yet GPU-tested).
  - `bench/workloads.json` — frozen 13 rows generated from `docs/gap0.md` §7.
  - `docs/baseline_source.md` — binary/API baseline provenance.
- No service start/stop/signal; no write to `/root/metax_sglang`.

## 2026-12-14 ~05:57 — container GPU queue-subsystem incident (recorded, untouched)

On resume the W2a service start failed and all 8 cards went `Not Available`:

- `mx-smi -L` (05:57): every GPU `Not Available(Metaxlink AER UE on port :
  4–7)`; earlier at 05:2x all were `Available`.
- `/root/metax_sglang/launch.0522-20261214-055520.log`:
  - `[05:56:24.038] Mxc copy from host to device failed with code 4104`
  - repeated `mxc_queue_acquire failed!` / `mxkwCreateQueueBlock ... -1`
  - `Rank 0 scheduler died during initialization (exit code: -11)`, then a
    segfault in `mcModuleUnload`
  - `NO_SERVICE` from 05:56:41 (`kill_process_tree parent_pid=199827`).
- Coordinator (05:5x): the MACA queue subsystem is stuck; any new GPU process
  reports `mxc_queue_acquire failed`; a GPU warm reset or container recovery
  is being requested. **No service start.**

This task runs **no GPU work** until the coordinator confirms recovery. All
evidence is preserved and must not be cleaned or re-run:
`runs/gate1_step0/probe.json` (local + remote), this log, and the remote task
dir. The failing service log is left untouched at the path above.

## 2026-12-14 17:30 onward — C500 test host (NON-DEPLOY)

The coordinator opened `10.201.6.8` / container `kezengxiang_sglang` (8x MetaX
C500, MACA 3.10.1.11, driver 2.15.9). Rounds 5-11 staged the task to
`/mnt2/kezengxiang/kda-tasks/dsv41_flash__indexer_consume_candidate_scan_metax`
and ran on idle GPU 5 with the six-key identity contract. **This log is not
updated per measurement after 05:57; `docs/process.md` is the authoritative
round log and carries the exact commands, ids, and artifact hashes.** C500
evidence is `non_deploy` only; it is not a C550 Gate 1 result.



