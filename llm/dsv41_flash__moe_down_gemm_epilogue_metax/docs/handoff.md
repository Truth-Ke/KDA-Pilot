# Handoff — GAP-MOE-01 W4A8 down-GEMM weighted-sum epilogue

Date: 2026-12-14
Task: `dsv41_flash__moe_down_gemm_epilogue_metax`
Mode: `cpu_only_gate0_first`. **Gate 1A issued no GPU command, no service
start/stop/signal, no docker exec into other containers, no code integration,
and no vendor-binary modification.** (The earlier W1 `mx-smi` pre-check in
`docs/status_resume_20261214.md` is prior historical context, not a Gate 1A
action.)

**Provenance correction.** The deployment is `ssh -p 49477
root@10.140.158.130` (host `kezengxiang-muxi-dsv41-flash-w4a8-8card6-worker-0`,
SGLang 0.5.22, sgl_kernel 0.4.9, MACA 3.10.0.10.dsv41, mcoplib 0.4.15). The
earlier 10.201.6.8 probe (SGLang 0.5.19, MACA 3.10.1.11) is **non-deployment**
and is used only as a surface contrast; it is not used for any verdict.

**Shared-tree drift (2026-12-14, Gate 1A).** The local
`/home/tk/work_new/metax_sglang` checkout is not task-owned and moved from
`a5817cbe` to `15ec9fce` (clean) during Gate 1A. The deployment source is
reproduced from the pinned `a5817cbe` plus the recorded two-line `kernel_key`
patch: the seven non-kernel files hash to the recorded deployment values at
that commit, and the patched kernel file reconstructs to `528dd238...`. Do not
use the current shared worktree for Gate 2 without re-pinning the deployment
source. The machine-checkable record is
`docs/evidence/verify_gate0_local_20261214.json`.

## 0.1 Gate 1A completion (2026-12-14): BLOCKED-VENDOR

Gate 1A is complete as a CPU-only package. The task is **BLOCKED-VENDOR**:
**no usable C500/C550 (`xcore1000`) per-channel int8xint4 combine surface is
currently available.** A C600U/blockwise combine API exists, but the
deployable per-channel surface for this target does not.

| axis | result | evidence |
|---|---|---|
| API/header presence | PASS (the API exists) | `docs/evidence/verify_gate0_local_20261214.json` |
| arch instantiation | FAIL — only arch3/c600u combine kernels | recorded `libmctlassEx.so` `35bb2c97...` |
| xcore1000 combine kernel | FAIL — only `Mck_int8_masked_group_gemm_*` | recorded xcore1000 fatbin inventory |
| per-channel scale | FAIL — the wrapper is blockwise-only | recorded `MaskedGroupedGEMMCombine.py` `772bb7e5...` |
| routing contract | FAIL — EP `packed_recv_*` only | recorded wrapper and header |
| Python reachability | FAIL — zero deployed SGLang references | Gate 0 grep |

Completed artifacts:

- `tools/verify_gate0_evidence.py` + `tools/gate0_citations.json` + tests:
  the citation-recheck manifest (9 source rows, 12 recorded artifacts, 7
  provenance facts), including the pinned-commit reconstruction, the shared
  tree drift, and the mcoplib skew exception.
- `tools/golden_oracle.py` + `tools/golden_vectors.json` + tests:
  stdlib-only bf16 RNE, exact/fast combine modes, contract A/B, sentinel,
  zero-init, strided buffers.
- `bench/workloads.json` + `tools/validate_workloads.py`: 39 declared rows,
  36 unique M values, the 35-row grid, the four production rows.
- `tools/classify_vendor_surface.py` + fixtures + `docs/reentry_checklist.md`:
  six-axis, fail-closed vendor-surface classification.
- `docs/gate2_harness_spec.md`: Arm A/B, correctness, dispatch/fallback,
  performance model (corrected `M*topk*N*4` staging), operator-chain and e2e
  gates.
- `docs/evidence/artifact_manifest_20261214.json`: SHA-256 of every tracked
  Gate 1A deliverable under `tools/`, `bench/`, and `docs/`, plus
  `prompt.md`, `task.yaml`, and `config.toml`, plus the raw Codex logs
  retained for provenance (including the cited audit logs). It excludes
  itself (it cannot hash its own bytes), the local loop round state, and
  ephemeral caches.
- `docs/evidence/verify_gate0_local_20261214.json`,
  `docs/evidence/wiki_queries_20261214.md`,
  `docs/evidence/workloads_validation_20261214.json`.

No GPU command, service action, vendor contact, kernel candidate, benchmark,
or fabricated evidence was used in Gate 1A. No GPU slot is requested. The
coordinator action is unchanged: forward
`docs/vendor_request_moe_down_gemm_epilogue.md` to the mctlassEx owner and copy
the `moe-gemm-c550` escalation owner. Gate 2 starts only after a C550/per-channel
combine with a standalone repro lands.

## 1. Status

| item | state |
|---|---|
| Gate 0 (re-run on 49477) | **complete** — `docs/gap0.md` |
| Hook verdict | **RE-OPENED.** The deployment's MACA 3.10.0.10 adds `MaskedGroupedGEMMCombine` / `mctlassExMaskedGroupGemmCombine`, a masked-GEMM+top-k-combine API absent from 3.10.1.11. |
| Deployable today? | **NO — conditional NO-GO.** Only `GemmMaskedGroupedCombine<mctlassExArch3>` (C600U) FP4/FP8-blockwise kernels are instantiated; no xcore1000/C550 combine kernel, no per-channel int8×int4 combine, and the deployed SGLang 0.5.22 does not import the module. |
| Task verdict | **BLOCKED-VENDOR** (Gate 1A); the Gate 0 route is re-opened as a vendor-extension feasibility, and the request is narrowed to extending the existing combine to C500/C550 + per-channel (or a `FusedMoeGEMM` combine output mode). |
| Deliverable | `docs/vendor_request_moe_down_gemm_epilogue.md` |
| Gate 1A (2026-12-14) | **complete — BLOCKED-VENDOR**; the CPU-only package checks pass (unit tests, citation verifier, workload validator, no-GPU scope audit, consistency checker); GPU benchmark, NCU, and model QA are not run or verified; no usable C550/xcore1000 per-channel int8xint4 combine surface is currently available; no GPU slot requested |
| Next gate | Gate 2 — only after the vendor supplies a C500/C550 (`xcore1000`) per-channel int8×int4 combine or a `FusedMoeGEMM` combine output mode with a standalone repro, and the coordinator assigns a deployment-class GPU slot — `docs/plan_gate1_gate3.md` |
| Deployed path | unchanged; fusion flag OFF; `--enable-fused-moe-sum-all-reduce` must stay OFF on C550 |

The measured prize is unchanged and is **reported external provenance
(kda-router2 Gate 0), not re-measured or re-verified in Gate 1A**; no raw
trace is packaged here: `moe_sum_reduce_kernel<1,6>` is
**5,042.9 µs/step = 1.17 %** of the 432.1 ms production EXTEND step at
M=2,539 (38 calls × 132.7 µs, 1,372 GB/s = 101 % of the copy roofline). The
deployed model is the per-channel W4A8 checkpoint
`/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel` (hidden 5120,
moe_intermediate 2304, 384 experts, topk 6, 1.5 routed scale), TP8/EP1.

## 2. Ownership and boundary

This task owns **only** the output-side weighted top-k sum in the W4A8 down
GEMM.

- **Not** `mhc_pre` F (mHC combine epilogue).
- **Not** `rmsnorm_quant_prefill` / MoE activation+quant.
- **Not** `comm_overlap` C7. NV's `FUSE_SUM_ALL_REDUCE` also fuses the TP
  all-reduce; that part is **comm C7, separate**. Do not bundle it into the
  vendor request or the candidate.
- **Not** a standalone `moe_sum_reduce` rewrite: the AOT reduce is reported
  external at 101 % of the copy roofline (not re-verified in Gate 1A); a
  faster reduce that still materializes `C` cannot close the gap.

## 3. Coordination

### 3.1 `kda-tasks/moe-gemm-c550` escalation owner

This request is **additive** to their Option B (input-side silu+quant fusion)
and Option D (vendor W4A8 grouped GEMM surface). It is not a duplicate:

| their ask | this ask |
|---|---|
| int8×int4 MMA, per-channel B scales, independent per-M tile config for the down shape (K=288), split/serial-K, align-block routing | a **combine/weighted-sum** output or a C500/C550 per-channel extension of `mctlassExMaskedGroupGemmCombine`: token-major `(M, hidden)` output, scale after the sum, one bf16 cast |
| input-side | output-side |

Recommended action: file both in one vendor thread. The deployment already
ships a C600U blockwise combine kernel family; the ask is the C500/C550
per-channel instantiation and a routing contract compatible with the deployed
`FusedMoeGEMM`.

### 3.2 `comm_overlap` (C7)

The fused TP all-reduce remains a separate C7 ablation: the deployed output
is allocated in NCCL symmetric memory, and the all-reduce fusion changes the
communication contract. Do not gate GAP-MOE-01 on it, and do not let C7 take
over the weighted-sum scope. (A C7 boundary note was sent; it is held by that
session, not confirmed delivered. The durable boundary is this handoff and
`docs/vendor_request_moe_down_gemm_epilogue.md` §10.)

### 3.3 Audit session correction

The gap-audit session previously linked the old "no hook" verdict based on
the 10.201.6.8 probe. It was sent the corrected provenance and status
(49477; 3.10.0.10 adds the combine API; **RE-OPENED / conditional**) on
2026-12-14, and it confirmed the update: its `docs/handoff.md` §0, the
GAP-MOE-01 row in `docs/gap_matrix.md`, and the dossier header now carry the
corrected provenance, the 49477 hashes, the four conditional-NO-GO reasons,
the narrowed C500/C550 per-channel ask, and the C7 boundary. No further
coordination action is needed on this point.

### 3.4 Non-deployment C500 host (10.201.6.8)

The coordinator opened the shared C500 host `10.201.6.8` /
`kezengxiang_sglang` on 2026-12-14 17:30 (8×C500, MACA 3.10.1.11, SGLang
0.5.19; see `/home/tk/work_new/data/kda-pilot-launch/gpu_access_10.201.6.8.md`
§5, read read-only). This host does **not** change the verdict: Gate 0
recorded that MACA 3.10.1.11 has no `MaskedGroupedGEMMCombine` surface at all,
so there is no candidate to smoke-test, and any measurement there is
C500/NON-DEPLOY contrast that cannot support the C550 deployment go/no-go.
Gate 1A took no GPU action and staged no task copy. Gate 2 still requires the
vendor C550/xcore1000 per-channel combine wheel and a coordinator-assigned
slot on deployment-class hardware.

## 4. Coordinator actions requested

1. **Forward the narrowed vendor request** to the mctlassEx owner and copy the
   `moe-gemm-c550` escalation owner. Ask specifically: *does an
   xcore1000/C550 per-channel int8×int4 combine instantiation exist or can it
   be built?*
2. **Do not schedule a GPU slot** for Gate 1. Gate 1A is a CPU/API
   confirmation. There is no representative Triton W4A8 upper bound (the
   Triton kernel has no int8×int4-W4A8 B path; the W4A8 branch is
   mctlassEx-only). A GPU slot is needed only after the vendor confirms a
   C550/per-channel instantiation (Gate 2).
3. **Keep the deployed flags unchanged**: `enable_fused_moe_sum_all_reduce`
   default `False` (`srt/arg_groups/fields/exec_.py:774-777`), and do not
   enable `--enable-fused-moe-sum-all-reduce` on C550 — the flag does not
   exclude `use_int4_w4a8`; the W4A8 branch then passes a 3-D `C`
   (`out_slice`) instead of the per-expert `intermediate_cache3`, does not
   consult the unconsumed `mctlass_output_supported` guard, and does not
   flatten `C` the way the FP8 branch does. This is a correctness hazard.
4. **Decide the holding state**: keep the task open as `RE-OPENED /
   BLOCKED-VENDOR` (vendor feasibility pending), or close and re-open when a
   C550/per-channel combine wheel appears.
5. **No service action** is requested. The 49477 container is in a Gate 3
   window; only read-only file inspection was performed.

## 5. Re-entry checklist (when the vendor responds)

- [ ] Vendor wheel version and `libmctlassEx.so` sha256 recorded.
- [ ] Confirm a **C500/C550 (xcore1000)** combine instantiation exists (not
      just C600U/arch3); check the xcore1000 fatbin/kernel names.
- [ ] Confirm **per-channel int8×int4** support (not only blockwise FP4/FP8).
- [ ] Confirm the routing contract: `token_ids`/`expert_ids` +
      `moe_align_block_size` (preferred) or an EP `packed_recv_*` adapter
      that the deployed TP8/EP1 dispatcher can produce.
- [ ] Re-run the Gate 0 hook check on the new wheel (Python signature, C API,
      kernel-key table, pybind exports) — do not trust the summary.
- [ ] Confirm the per-expert arithmetic and bf16 RNE point; the combine scale
      after the sum, before the cast.
- [ ] Request a single-GPU operator slot for Gate 2
      (`docs/plan_gate1_gate3.md` §3).
- [ ] If the vendor proposes a launch-fused reduce that still writes/reads
      `C`, reject it: it does not remove the materialization.

## 6. What was deliberately not done

- No GPU command (`mx-smi`, torch/CUDA, profiling) during the Gate 3 window.
- No service start/stop/signal, no docker exec into other containers.
- No code changes, no patches, no mcoplib rebuild, no vendor-binary
  modification, no hand-written CUDA/mcTriton candidate.
- No use of the 10.201.6.8 evidence for the go/no-go; it is contrast only.

## 7. Artifact map

| file | content |
|---|---|
| `docs/gap0.md` | Gate 0 on 49477: provenance + per-surface hash comparison, deployment call chain, surface audit (new combine API), golden formula, M grid, re-opened verdict |
| `docs/vendor_request_moe_down_gemm_epilogue.md` | narrowed integration request (C550/per-channel combine extension or FusedMoeGEMM output mode) |
| `docs/plan_gate1_gate3.md` | gate plan and stop conditions |
| `docs/handoff.md` | this file |
| `docs/evidence/probe_summary_49477_20261214.md` | deployment probe outputs and hashes |
| `docs/evidence/probe_summary_20261213.md` | non-deployment (10.201.6.8) contrast only |
