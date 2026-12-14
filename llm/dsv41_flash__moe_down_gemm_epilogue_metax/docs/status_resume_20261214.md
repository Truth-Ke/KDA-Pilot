# Resume status — 2026-12-14 (after W1 Gate 3 window)

> **Historical context, not Gate 1A evidence.** This file records the W1/W2a
> windows that preceded the Gate 1A CPU-only package. The `mx-smi` pre-check
> below was part of that earlier coordinator-authorized window, not a Gate 1A
> action; its raw output was not packaged, so the line is reported, not
> verified. Gate 1A itself issued no GPU command. See
> `docs/evidence/no_gpu_audit_20261214.json`, which counts this file as
> historical context rather than as a quotation.

- Container: `ssh -p 49477 root@10.140.158.130` (host
  `kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0`); service stopped by
  the coordinator; 8×C550 idle.
- `mx-smi --show-process` pre-check (historical, W1): **no process found** on
  any GPU. No GPU workload was run. Raw output is not packaged.
- Task directory was **absent** on 49477. No task-local
  `resync_after_container.sh` exists in this task (`tools/`/`scripts/` are
  absent), so the local task folder was pushed with `tar | ssh` and rebuilt
  at `/root/kda-tasks/dsv41_flash__moe_down_gemm_epilogue_metax`.
- Hash verification (historical, W1): local vs remote `sha256sum` over all
  task files — **HASH_MATCH** (11 files before this status file; 12 after
  adding it). The raw `sha256sum` output is not packaged.
- P0c integration check: the shared tree has
  `SGLANG_OPT_DSV4_PUBLISH_FAST_TOPK` in the indexer path
  (`v41_indexer/publish_fast_topk.py`). The four MoE source files cited by
  Gate 0 are unchanged:
  - `fused_moe.py` `09cbd666...`
  - `fused_moe_triton_kernels.py` `528dd238...`
  - `deepseek_v2.py` `8d8cac25...`
  - `exec_.py` `85bb4156...`
  P0c does not touch the down-GEMM/reduce path, so the Gate 0 citations
  remain valid.

## State and blocker

- Gate 0 is complete (`docs/gap0.md`): deployment 49477 surface audited; the
  new `MaskedGroupedGEMMCombine` / `mctlassExMaskedGroupGemmCombine` surface
  re-opens the in-tree route, but it is C600U/blockwise and not deployable for
  the C550 per-channel model.
- Gate 1A is **CPU/vendor only**: ask the mctlassEx owner whether a
  C500/C550 `xcore1000` per-channel int8×int4 combine can be supplied; if yes,
  Gate 2; if no, the task stays `BLOCKED-VENDOR`.
- **No GPU-scoped work is available in this window.** Gate 1B is not runnable
  (no int8×int4-W4A8 Triton path), and Gate 2 requires the vendor wheel.
  The GPUs are left idle; no service action was taken.
- Coordinator action: forward the narrowed request in
  `docs/vendor_request_moe_down_gemm_epilogue.md` to the mctlassEx owner and
  copy the `moe-gemm-c550` escalation owner.

## W2a parking (2026-12-14)

- The coordinator opened W2a (P0c model QA OFF/ON service window, ~1.5-2 h);
  the service occupies all 8 GPUs and is coordinator-managed.
- This task stays **parked**: CPU-side work only. No GPU job, no `mx-smi` /
  driver query, no service start/stop. File inspection and doc work only.
- The intended GPU work (Gate 2) still requires a vendor C550/per-channel
  combine wheel; nothing is runnable in this window.
- Resume on "W2a closed".

## GPU queue incident (2026-12-14)

- The coordinator reports the container's MACA queue subsystem is stuck:
  all 8 GPUs return `mxc_queue_acquire failed` for any new process, after a
  comm TP8 probe crash + rebuild. Any GPU job would fail and may produce core
  dumps. This is a reported incident, not a Gate 1A observation; no raw log is
  packaged.
- This task has **no GPU attempt running** and will run none. It is CPU-only
  and blocked-vendor. No `mx-smi`/driver query, no single-card script, no
  service action.
- No `runs/` cleanup and no probe rerun was performed by this task; its
  evidence is preserved locally (`docs/`) and in the remote task directory
  `/root/kda-tasks/dsv41_flash__moe_down_gemm_epilogue_metax`.
- Wait for the coordinator's GPU warm-reset/container-recovery decision.
