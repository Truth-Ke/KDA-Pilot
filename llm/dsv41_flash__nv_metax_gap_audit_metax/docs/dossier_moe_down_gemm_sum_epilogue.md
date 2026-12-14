# Gate 0 dossier — GAP-MOE-01: fuse the weighted top-k sum into the W4A8 down-GEMM epilogue

Status: **CPU-only Gate 0, source + trace evidence only. No GPU, no service
action, no code integration.** Ranked #1 of the unowned gaps in
`docs/gap_matrix.md` (measured prefill share 1.17 %, priority 0.53).

**Update 2026-12-14 (supersedes the API-absence statement below).** The
follow-up Gate 0 was re-run on the actual deployment (`ssh -p 49477
root@10.140.158.130`, SGLang 0.5.22, MACA 3.10.0.10.dsv41) and found a new
`MaskedGroupedGEMMCombine` / `mctlassExMaskedGroupGemmCombine` API absent from
the earlier non-deployment 10.201.6.8 probe (0.5.19, MACA 3.10.1.11). The
route is **RE-OPENED / vendor feasibility pending; conditional NO-GO for
immediate deployment**: only `GemmMaskedGroupedCombine<mctlassExArch3>` /
c600u FP4-FP8-blockwise kernels are instantiated (no xcore1000/C550 combine),
the wrapper is blockwise-gated while the deployed model is per-channel
int4/int8, it needs EP-style `packed_recv_*` routing, and SGLang 0.5.22 does
not import it. Narrowed ask: extend to C500/C550 per-channel int8×int4 (or a
`FusedMoeGEMM` per-channel combine output mode). See `docs/handoff.md` §0 and
the follow-up `vendor_request_moe_down_gemm_epilogue.md`. The
traffic/roofline analysis and correctness envelope below are unchanged; the
fused all-reduce remains comm C7.

## 0.1 Prior mctlassEx surface evidence (not re-probed in this audit run)

Deployment provenance from the follow-up Gate 0: `ssh -p 49477
root@10.140.158.130` — SGLang 0.5.22, `sgl_kernel` 0.4.9, MACA
3.10.0.10.dsv41, mcoplib 0.4.15. Artifacts hashed on that deployment:

| artifact | sha256 (recorded prefix) | size / lines | prior-evidence source |
|---|---|---|---|
| `libmctlassEx.so` | `35bb2c9725...` | 554,477,760 B | `dsv41_flash__moe_down_gemm_epilogue_metax/docs/gap0.md@b4fceaa:60,197,377` |
| `mctlassEx.h` | `6809b894...` | 473 lines | same `gap0.md@b4fceaa:61,155,379` |
| `mctlassEx/FusedMoeGEMM.py` | `55043afb...` | 8,652 B / 175 lines | same `gap0.md@b4fceaa:64,142,379` |
| `mctlassEx/MaskedGroupedGEMMCombine.py` | `772bb7e5...` | 8,847 B / 199 lines | same `gap0.md@b4fceaa:65,173,380` |

Only 8–10-hex-character prefixes were recorded in the prior evidence; full
sha256 values are not available in this audit. **This audit run did not
re-probe the deployment or the mctlassEx surface; these hashes are prior
evidence from the 49477 follow-up, recorded for provenance only.**

The line citations are pinned to commit
`b4fceaa89a35e19cff97491ad607ebbf8e4cecfb` of the sibling task; the live
worktree tip has moved, so the bare line numbers do not resolve there. To
reproduce a cited line, run
`git -C <sibling-worktree> show b4fceaa89a35e19cff97491ad607ebbf8e4cecfb:llm/dsv41_flash__moe_down_gemm_epilogue_metax/docs/gap0.md`
and read the cited line (the sibling worktree path is in `docs/handoff.md`
§0). The inline hash prefixes and sizes above remain the primary provenance;
the pinned commit is the navigation baseline.

Tree / evidence tags follow `docs/gap_matrix.md` §0. `NV` =
`/home/tk/work_new/data/nv_sglang` @`03f956ea`; `MX` =
`/home/tk/work_new/metax_sglang` @`a5817cbe` + staged KDA patches; mcoplib
source = `/home/tk/work_new/mcoplib-0.4.15`.

## 1. Gap statement

The deployed C550 W4A8 MoE writes every expert's down-GEMM output to
`intermediate_cache3` and then runs a separate AOT `moe_sum_reduce` kernel to
form `out[t] = sum_k w[t,k] * down_out[t,k]`. NV's Triton MoE can fold exactly
that reduction into the down-GEMM epilogue (`FUSE_SUM_ALL_REDUCE`: one
`tl.atomic_add` of the accumulator into the token-major row), and can fuse the
following TP all-reduce. Metax's deployed mctlassEx W4A8 branch has no such
epilogue: the support predicate `mctlass_output_supported` excludes
`fuse_sum_all_reduce`, and the `use_int4_w4a8` branch calls `gemm(...)`
unconditionally. Turning the existing flag on is not a workaround — it routes
a token-major output through a per-expert sorted layout and is silently
unsupported by the mctlass branch.

This is not a standalone `moe_sum_reduce` kernel gap: router2 Gate 0 measured
that kernel at **1,372 GB/s, 101 % of the conservative 1,358 GB/s copy
roofline** (`kda-tasks/kda-router2/docs/gate0.md` §4). The only way to remove
its cost is to eliminate the materialization — i.e. a GEMM-epilogue change.

## 2. Call chain

### 2.1 Deployed path (baseline)

```
srt/layers/moe/topk.py router (moe_fused_gate)          # separate direction; see matrix §1 near-miss
  -> moe_runner/triton_utils/fused_moe.py:697-706       # use_fused_moe_sum_all_reduce = get_exec().moe.enable_fused_moe_sum_all_reduce (default False)
  -> fused_moe.py:743-900                               # mctlassEx FusedMoeGEMM.get_kernel_m(...) picks kernel_m for both stages
  -> kernels/ops/moe/fused_moe_triton_kernels.py:980    # if enable_mctlass_fused_moe_python_api
       :1022-1052                                       # elif use_int4_w4a8: gemm(A,B,C,...,sorted_token_ids,topk_ids,...) writes C
                                                         #   (C = intermediate_cache3 or out; no epilogue hook, no sum)
  -> fused_moe.py:1217                                  # moe_sum_reduce(intermediate_cache3.view(...), out_hidden_states, routed_scaling_factor)
```

Citations:

- `MX: srt/layers/moe/moe_runner/triton_utils/fused_moe.py:165-172` —
  `enable_mctlass_fused_moe_python_api = is_maca() and ENABLE_MCTLASS_FUSED_MOE_PYTHON_API`
  (default `"1"`); `from mctlassEx import FusedMoeGEMM`.
- `MX: ...fused_moe.py:697-706` — the fusion flag is read but only passes
  `topk > 2`, `not use_int8_w8a16`, `not use_int4_w4a16`, `not is_fp4_experts`,
  `not use_fp4_w4a8`; it does **not** exclude the mctlass/int4-w4a8 path.
- `MX: ...fused_moe.py:1217` — the deployed fallback launches
  `sgl_kernel.moe_sum_reduce` for M > 32 (`_use_moe_sum_reduce_torch_compile`
  returns `num_tokens <= 32`, `:175-176`).
- `MX: kernels/ops/moe/fused_moe_triton_kernels.py:857-866` —
  `mctlass_output_supported` is computed as
  `bias is None and C.is_contiguous() and C.dtype == bf16 and not (c_sorted or
  fuse_add_to_output or mask_output or lora_preserve_base or
  fuse_sum_all_reduce or fuse_swiglu)`. The variable is **not consumed anywhere
  in the file** (`grep -n mctlass_output_supported` returns only the
  definition), and the `use_int4_w4a8` branch at `:1022-1052` calls `gemm(...)`
  regardless. Enabling `enable_fused_moe_sum_all_reduce` on C550 W4A8 would
  therefore pass `C=out_hidden_states` (token-major) to an expert-sorted GEMM
  without the reduction epilogue — a correctness/contract hazard, not a
  supported switch.
- `MX: srt/arg_groups/fields/exec_.py:774-777` — `enable_fused_moe_sum_all_reduce`
  default `False`. NV has the same default (`NV: srt/arg_groups/fields/exec_.py:981-983`),
  so the delta is a **capability** delta, not a default-behavior delta.
- `MX: kernels/ops/moe/fused_moe_triton_kernels.py:720` — metax's own Triton
  kernel *does* implement `FUSE_SUM_ALL_REDUCE` (same shape as NV), and
  `:1279` passes it from the launcher. It is unreachable on the deployed W4A8
  path because the mctlass branch takes precedence; this is the "equivalent
  under another name" for the audit.

### 2.2 Baseline identity

- GEMM: `MacaGemmMoe` / mctlassEx `FusedMoeGEMM` W4A8 — int8 activation
  (per-token / per-group), int4 B per-channel; two stages; trace kernel
  `MacaGemmMoe` (report §10.4.1 line 975: `2×1,284` calls, 129.3 + 119.1 ms
  in the 0.5.22 8K profile).
- Reduction: AOT `sgl_kernel.moe_sum_reduce` →
  `op/sglang/csrc/moe/moe_sum_reduce.cu:72` `moe_sum_reduce_kernel<WARPS_PER_BLOCK, TOPK>`;
  trace signature `moe_sum_reduce_kernel<1, 6>` (WPB=1, 64-lane warp,
  `BF16Vec8` 128-bit loads, `grid=(10, 2539)`, 38 calls/step, 132.7 µs/call at
  M=2539) — identity verified in `kda-tasks/kda-router2/docs/gate0.md` §3.
- Router top-k: 6 (`TOPK=6` in the trace name), `routed_scaling_factor`
  applied by the reducer; shared expert added by the same finalize in the
  non-candidate path (the deployed run uses `moe_sum_reduce`, not
  `moe_finalize_fuse_shared`; the latter is only reached from the trtllm-gen
  runner, `MX/NV: srt/layers/moe/moe_runner/flashinfer_trtllm.py`).

## 3. NV reference

| what | NV file:line |
|---|---|
| `FUSE_SUM_ALL_REDUCE` compile-time switch in the Triton GEMM | `NV: kernels/ops/moe/fused_moe_triton_kernels.py:372` |
| epilogue: token-major atomic add of the per-expert accumulator | `NV: kernels/ops/moe/fused_moe_triton_kernels.py:715-728` (`offs_token_out = offs_token // ROUTER_TOPK`, `tl.atomic_add(c_ptrs, accumulator, mask=c_mask)`) |
| launcher pass-through | `NV: kernels/ops/moe/fused_moe_triton_kernels.py:1127` |
| standalone reduce fallback (bitwise reference form) | `NV: kernels/ops/moe/fused_moe_triton_kernels.py:1263-1345` (`moe_sum_reduce_triton`) |
| fused finalize + shared expert (separate kernel form) | `NV: kernels/ops/moe/moe_finalize_fuse_shared.py:33-83` |
| flag default (must be disclosed: NV default is also off) | `NV: srt/arg_groups/fields/exec_.py:981-983` |

The NV epilogue keeps the down-GEMM `accumulator` in fp32 registers, but its
`tl.atomic_add` targets `C`: `NV: srt/layers/moe/moe_runner/triton_utils/fused_moe.py:660`
allocates `out_hidden_states = torch.empty_like(hidden_states)`, i.e. bf16 for
this model, so each per-expert contribution is rounded to bf16 before being
added and the output row is written once per expert contribution. It is the
only in-tree proof that the weighted sum can live inside the down-GEMM
epilogue; it is not a byte-for-byte numerical template for MACA. §6
deliberately diverges from it: the required C550 design keeps an fp32
per-token accumulator and casts to bf16 once at the end.

## 4. Expected share and speedup

Measured (T4, production EXTEND `bs=14 toks=2539`, 432.1 ms GPU-busy/step):

| item | µs/step | share | calls/step | µs/call | traffic | achieved BW |
|---|---:|---:|---:|---:|---:|---:|
| `moe_sum_reduce_kernel<1,6>` | 5,042.9 | **1.17 %** | 38 | 132.7 | `M·(topk+1)·hidden·2 = 182.0 MB` | 1,372 GB/s (101 % of the 1,358 GB/s conservative copy roofline) |

Decode control (T4): `moe_sum_reduce` is 0.84 % of the overlapped VERIFY busy
time at bs=15; none of the decode non-GEMM items crosses 1 % of TPOT.

Amdahl: if the down-GEMM epilogue absorbs the reduction, the whole 1.17 %
prefill share is addressable; an epilogue atomic add costs a small fraction of
the removed 7-pass traffic (the GEMM already holds the accumulator in
registers). Estimate `Δ_prefill ≈ 0.9–1.1 %`, i.e. `priority = 1.17·0.9·0.5
= 0.53` under the matrix formula (MCTlass portability 0.5, measured grade
1.0). Decode delta is below the measured 0.84 % overlapped share and cannot be
claimed without a step-segmented trace.

## 5. Candidate route

Two routes; pick after the CPU-side API check in §7.

1. **Preferred — MCTlassEx `FusedMoeGEMM` epilogue extension (route:
   MCTlass).** Add an optional output mode to the W4A8 grouped GEMM:
   `C` is token-major bf16; the epilogue computes `acc_fp32 = w[t,k] * acc`
   and accumulates into `C[t, :]` (atomic add or a deterministic two-phase
   reduce), optionally applying `routed_scaling_factor` and adding the shared
   expert. The JIT launcher side already has the token index
   (`offs_token // ROUTER_TOPK`, NV reference) and the routing weights.
2. **Fallback — MCTlass Base custom W4A8 grouped GEMM** (only if the
   public MCTlass Base authoring path exposes int8×int4 MMA on C550). This is
   the same blocker recorded by `kda-tasks/moe-gemm-c550/docs/escalation_proposal.md`
   ("public headers expose `GEMM_W4A16_TN_*` only; `W4A8` exists only in the
   closed mctlassEx wheel"). A W4A16 variant is a different operator
   (bf16 A) and needs model QA — do not silently substitute it.
3. **Do not** enable `--enable-fused-moe-sum-all-reduce` on C550 as a
   candidate: it takes the mctlass branch with an unsupported output layout
   (§2.1) and would need a fallback to the Triton GEMM, whose speed relative
   to the mctlass auto kernel is **not measured** in this audit (§8 item 4;
   the `moe-gemm-c550` Gate 2 window swept only mctlassEx keys against auto).

If the mctlassEx epilogue does not exist and cannot be added, the honest
verdict is **BLOCKED → vendor integration request** (moe-gemm Option D: ship a
grouped W4A8 GEMM with (a) int8×int4 MMA, (b) per-channel B scales, (c) a
token-major weighted-sum epilogue). That request is the deliverable; no KDA
kernel can close it from the public tree.

## 6. Correctness envelope

- Deployed semantics: `out[t,h] = bf16( fp32_sum_{k=0..5}( w[t,k] *
  down_out[t,k,h] ) * routed_scaling_factor )` (the reducer multiplies by
  `scale`; verify the exact order against `moe_sum_reduce.cu`).
- Epilogue atomic-add changes the accumulation order and may round bf16
  intermediates; the deployed reducer keeps fp32 accumulators and casts once.
  Required: fp32 accumulation per token, bf16 cast once at the end.
- Acceptance per report §11.4 / e2e protocol:
  1. full-shape numerical compare vs the deployed mctlass+`moe_sum_reduce`
     on the 35-shape mHC/MoE grid and the serving M = 176 / 2539 / 8368 /
     16384: prefer `max_abs_diff == 0`; if not bitwise, bound by ≤1 ULP of
     the bf16 output and pass the model QA gate (≥100 prompt byte/GSM8K/
     logprob drift) before any e2e claim;
  2. `-1` / non-local expert slots contribute nothing; EP1 local mapping,
     `routed_scaling_factor` applied exactly once; shared-expert add
     unchanged; `no_combine`/LoRA paths untouched;
  3. CUDA-graph capture + replay determinism (atomic order must be stable
     across replays or the QA gate fails);
  4. rollback: one env/flag, default OFF; deployed path unchanged when OFF.

## 7. Risks

- **bf16/fp32 atomic support on MACA**: nv uses `tl.atomic_add` on bf16; C550
  mctlass/ATen support must be checked (a fp32 staging buffer or a
  deterministic per-token serialized reduction avoids atomics but needs a
  second pass).
- **MACA swizzle/mask and NaN:** the mctlassEx epilogue must use an
  xcore1004-legal output layout (the MACA brief records no `LDS_TRANS` and
  differing swizzle/mask semantics; `docs/process.md:35-36`) and apply the
  same token/column mask as NV's `c_mask` (`token_mask & offs_cn < N`) so
  `-1`/non-local expert slots contribute nothing. Non-finite values have no
  stated contract: the deployed reducer's fp32 sum propagates NaN/Inf from
  any expert contribution, so the epilogue must match it (no sanitization
  unless the baseline has it) and the model-QA grid must include a
  non-finite case.
- **Atomic contention**: topk=6 contributions per token into a 2539-token ×
  5120-wide output; hash-conflict contention is plausible at M=2539.
- **Determinism**: the deployed `moe_sum_reduce` order is token-major and
  deterministic; atomics are not. Model QA gates (report §11.4) apply.
- **Closed library**: mctlassEx is a vendor wheel; `W4A8` is not in the public
  headers (`moe-gemm-c550` feasibility result). An epilogue-only change may
  still be possible if `FusedMoeGEMM` exposes an output-mode/config argument;
  check the installed Python/`mctlassEx` surface first.
- **Interaction with C7**: nv's option also fuses the TP all-reduce. Do not
  bundle that into this task; if the epilogue exists, hand the AR fusion to
  `comm_overlap` as a follow-up (the deployed output is allocated in NCCL
  symmetric memory, `MX: .../fused_moe.py:692-694`).
- **Graph capture / output aliasing**: `out_hidden_states` may alias
  `hidden_states` (`inplace=True`); the epilogue must not read rows after
  overwriting them. Both trees zero `out_slice` before the GEMM
  (`NV: .../fused_moe.py:956-959`; `MX: .../fused_moe.py:1110-1113`); the
  mctlass route must state its zero-init contract.

## 8. Exact evidence needed on the C550 container (Gate 0 → Gate 1)

CPU-side first (no GPU slot needed):

1. Inspect the installed `mctlassEx` Python surface and `/opt/maca-*/include/mctlass/`
   for an epilogue/output-mode argument on `FusedMoeGEMM`/grouped W4A8 GEMM
   (grep `epilogue`, `reduce`, `atomic`, `out_mode`, `sum`, `W4A8`). Record
   the exact header/function and whether a token-major bf16 output is legal.
2. Confirm `moe_sum_reduce.cu:72` reduction order and the `scale` application
   point; write the golden formula for the numerical contract.
3. Confirm the deployed flag state (`enable_fused_moe_sum_all_reduce`) in the
   served `/proc/<pid>/cmdline`/environ and the launch log (expected OFF).

GPU slot (coordinator-scheduled, single instance):

4. Standalone A/B: mctlass up/down + `moe_sum_reduce` vs the Triton MoE with
   `enable_fused_moe_sum_all_reduce=1` at M = 176 / 2539 / 8368 / 16384,
   topk=6, hidden=5120, E=384 — establishes the epilogue upper bound even if
   the Triton GEMM is slower (report both kernel and full-path times, wall and
   event).
5. If a mctlass epilogue exists: fused vs deployed on the same 4 shapes +
   the 35-shape grid, with `max_abs_diff`, ULP histogram, and graph-replay
   determinism.
6. Production trace marker: `moe_sum_reduce_kernel<1,6>` count/µs/step must
   go from 38/5,042.9 to 0 in the candidate arm while the down-GEMM time rises
   by the expected epilogue cost; no `moe_sum_reduce` calls in the prefill
   window.
7. Model QA if not bitwise: ≥100 prompts (byte compare), GSM8K noise band,
   logprob drift — report §11.4 gates; otherwise default REJECT.
