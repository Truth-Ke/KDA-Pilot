# Gate 1 → Gate 3 plan — GAP-MOE-01 weighted-sum epilogue

Date: 2026-12-14
Predecessor: `docs/gap0.md` (Gate 0 re-run on the deployment `49477`).
Related: `docs/vendor_request_moe_down_gemm_epilogue.md`,
`docs/handoff.md`

## 0. Decision tree

```text
Gate 0 (49477, done) ── deployment 3.10.0.10 adds MaskedGroupedGEMMCombine
   │                       (absent in non-deployment 3.10.1.11)
   │
   ├─ Gate 1A (CPU): vendor feasibility — C500/C550 + per-channel int8xint4
   │     ├─ vendor has/builds a C550 per-channel combine ──► Gate 2
   │     ├─ vendor offers only a FusedMoeGEMM output mode ─► Gate 2 on that surface
   │     ├─ vendor needs scoping ─────────────────────────► iterate (Gate 1A)
   │     └─ vendor declines / no C550 path ───────────────► BLOCKED-VENDOR; keep deployed
   │
   └─ Gate 1B: no representative GPU upper bound for W4A8 (see §2)
         ─────────────────────────────────────────────────► do not request a GPU slot
```

The deployed path stays unchanged at every gate. The fusion flag stays **OFF**
and `--enable-fused-moe-sum-all-reduce` is **not** used on C550.

## 1. Gate 1A — vendor feasibility (CPU only)

### 1.1 What changed

Gate 0 on the deployment found a **new combine surface** that the earlier
non-deployment probe lacked: `mctlassExMaskedGroupGemmCombine` /
`MaskedGroupedGEMMCombine` (`mctlassEx.h:444-469`;
`WHEEL: MaskedGroupedGEMMCombine.py:114-153`). The in-tree route is
**re-opened** as a feasibility line, but the only instantiated kernels are
`GemmMaskedGroupedCombine<mctlassExArch3>` / `c600u` FP4/FP8 blockwise, and
the deployed model is per-channel int8×int4. Gate 1A is the CPU/API
confirmation that a matching instantiation exists or can be built.

### 1.2 Work

1. Send `docs/vendor_request_moe_down_gemm_epilogue.md` to the mctlassEx
   owner and the `kda-tasks/moe-gemm-c550` escalation owner.
2. Get explicit answers on:
   - **Arch:** is there (or can you build) a `xcore1000` / C500-C550 combine
     kernel? The current wheel is `arch3`/`c600u` only.
   - **Scale layout:** is there a **per-channel int8×int4** combine path, or
     only blockwise FP4/FP8? The deployed model is per-channel
     (`group_size=null`).
   - **Routing:** can the combine accept the deployed
     `token_ids`/`expert_ids` + `moe_align_block_size` contract (preferred),
     or must we build an EP `packed_recv_*` adapter?
   - **Numerics:** can the combine expose the exact/fast modes, scale after
     the k-sum, one bf16 RNE cast, `-1` no-op, and graph replay stability?
3. Record the vendor wheel version and `libmctlassEx.so` sha256; re-run the
   Gate 0 hook check on the new wheel before accepting it.
4. If the vendor offers only the `FusedMoeGEMM` output-mode variant, evaluate
   that instead; it is the same arithmetic with the existing routing.

### 1.3 Exit criteria

- A written vendor answer with an API, a C550/per-channel confirmation (or a
  documented no-path), and a target release; **or**
- a documented decline → `BLOCKED-VENDOR`, deployed path kept.

### 1.4 Resources

None. No GPU, no service window, no code changes to the deployed tree.

## 2. Gate 1B — optional GPU upper bound: still not runnable

- The deployed 0.5.22 W4A8 branch calls mctlassEx unconditionally (the
  Triton `use_int4_w4a8` path is mctlassEx-only; the Triton kernel's B-unpack
  path implements `use_int4_w4a16`/`use_int8_w8a16` only,
  `fused_moe_triton_kernels.py:221-279`).
- A Triton fused-sum A/B would require a synthetic kernel on a different
  dtype contract and would not bound the W4A8 epilogue cost.
- **Decision:** do not request a GPU slot for Gate 1B. Gate 2 is the first
  GPU gate, and only after a C550/per-channel combine lands.

## 3. Gate 2 — standalone candidate (after the vendor ships)

### 3.1 Preconditions

- Vendor wheel/SDK with a C500/C550 per-channel combine (or a
  `FusedMoeGEMM` combine output mode); version and `.so` sha256 recorded.
- The vendor's standalone test passes; the Gate 0 hook check is re-run.
- Coordinator assigns a **single-GPU operator slot** (one idle card, physical
  id + PCI bus id + UUID recorded per `RULES` §6). No service start/stop.

### 3.2 A/B protocol

Two arms, same process/stream/allocation policy:

- **Arm A (reference):** deployed `FusedMoeGEMM` W4A8 down GEMM + AOT
  `sgl_kernel.moe_sum_reduce` (`moe_sum_reduce_kernel<1,6>`).
- **Arm B (candidate):** the vendor combine surface; no `moe_sum_reduce`.

Shapes: M = 176 / 2,539 / 8,368 / 16,384, `topk=6`, `N=5120`, `K=288` (TP8),
`E=384` local, plus the 35-shape mHC/MoE grid frozen in
`bench/workloads.json` (the report §11.4 text is a policy, not a
serving-shape list). Report kernel and full-path wall/event times; poison
outputs before correctness; same inputs both arms.

### 3.3 Correctness gates

1. `max_abs_diff`, ULP histogram, mismatch count vs Arm A. Prefer 0. Exact
   0-ULP parity applies only when both arms consume the same bf16 `C` (the
   skipped cast is then a no-op); an fp32-`C` or contract-B fast path is not
   ULP-bounded and requires a declared measured band plus the model QA gate.
2. Graph capture + 10 replays: for a deterministic fast-staged or exact
   combine, bitwise identical across replays; for fast-atomic, a measured
   replay ULP distribution and no drift beyond the declared band. A mode that
   misses its rule falls back to Arm A for graph capture.
3. `-1`/filtered experts no-op; per-channel scales; `combine_scale` exactly
   once; shared add, `no_combine`, LoRA hooks unchanged.
4. Output aliasing: `out` may alias `hidden_states` under `inplace=True`; test
   the zero-init/accumulate contract both ways.

### 3.4 Performance gate

- Remove the reduce: 0 calls/step / 0 µs in Arm B at M=2,539 (marker:
  `moe_sum_reduce_kernel<1,6>` absent from the candidate trace).
- Net prefill improvement **≥0.9 %** at M=2,539; no grid shape regresses
  >1 %.
- Report the down-GEMM `util_pct` and roofline; the `moe-gemm-c550` gate
  (floor 70 %, target 85 %) applies to any claim that the combine is also a
  GEMM improvement.

### 3.5 Verdict

- **PASS** → Gate 3.
- **FAIL (numerics)** → try the other vendor accumulation mode before
  rejecting.
- **FAIL (perf)** → keep the deployed path; record the negative result.
- **MISSING SURFACE** → back to Gate 1A with the exact gap.

## 4. Gate 3 — e2e production protocol

Only after Gate 2 PASS and a coordinator-owned service window.

1. Enable the new path with a single flag, default **OFF**. The deployed
   environment (model, TP8/EP1, attention backend, graph settings) is the
   production environment.
2. Prefill trace marker: `moe_sum_reduce_kernel<1,6>` count/µs per step must
   go from the reported external reference **38 / 5,042.9 µs** to **0** in the
   candidate arm; the down GEMM may rise by the combine cost. No
   `moe_sum_reduce` calls in the prefill window.
3. End-to-end: prefill latency/throughput at the production M grid; decode
   control (reported external at 0.84 % of overlapped VERIFY busy; do not
   claim a decode gain without a step-segmented trace).
4. Model QA if not bitwise: ≥100 prompts byte compare, GSM8K noise band,
   logprob drift (report §11.4).
5. Rollback: one env/flag; verify the deployed path is byte-identical when
   OFF.

## 5. Evidence and recording requirements

Every gate records:

- deployment identity (49477), MACA/KMD/BIOS, torch/triton/sglang/mcoplib,
  mctlassEx wheel version and `libmctlassEx.so` sha256;
- the exact command line, shapes, stream, and allocation policy;
- source commit + build command + loaded `.so` path for any candidate;
- raw traces: kernel name, count, µs/step, and the reduce marker;
- correctness artifacts: input hashes, `max_abs_diff`, ULP histogram, graph
  replay logs.

Rules references: `RULES: llm/docs/metax_kernel_optimization_rules.md` §2
(probe), §4 (baseline), §5.1 (prove the candidate ran), §6 (device), §7
(wiki), §8 (profiling), and `llm/docs/llm_correctness_contract.md`.

## 6. Stop conditions

- No C500/C550 per-channel combine path after the scoping window →
  `BLOCKED-VENDOR`; keep the deployed path; do not enable the flag.
- A vendor surface that still materializes `C` and only fuses the reduce
  launch → reject; it does not close GAP-MOE-01.
- Numerics exceed the declared measured band or model QA fails → reject; keep
  baseline.
- Any attempt to bundle the TP all-reduce → stop; that is comm C7.
- Any plan to hand-write a CUDA/mcTriton candidate for this epilogue → stop;
  `RULES` §3 forbids it.

## 7. Resource requests

| gate | GPU | service | code changes |
|---|---|---|---|
| 1A | none | none | none |
| 1B | none (dropped, §2) | none | none |
| 2 | one single-GPU operator slot | none | task-local adapter only |
| 3 | coordinator-owned window | coordinator-owned | guarded integration patch, default OFF |

## 8. Milestones (relative, not calendar commitments)

1. Gate 1A request filed and acknowledged — this handoff.
2. Vendor answer: C550/per-channel combine available or not.
3. Gate 2 slot request after the wheel lands.
4. Gate 2 PASS/FAIL record.
5. Gate 3 window request only on PASS.
