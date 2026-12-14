# Gate 2 harness, dispatch, and performance specification — GAP-MOE-01

Date: 2026-12-14. Status: **specification only.** No benchmark, GPU command,
service action, or model QA was run in Gate 1A. This document defines what
Gate 2 must execute after a vendor C500/C550 per-channel combine (or an
additive `FusedMoeGEMM` combine output mode) lands with a standalone repro and
the coordinator assigns a single-GPU operator slot.

## 1. Preconditions

- A vendor wheel/SDK with a usable C500/C550 (`xcore1000`) per-channel
  int8xint4 combine, or a `FusedMoeGEMM` per-channel combine output mode.
- Wheel version, `libmctlassEx.so` SHA-256, header SHA-256, wrapper SHA-256,
  and xcore1000 fatbin SHA-256 recorded. The record must be pinned
  independently with `tools/classify_vendor_surface.py
  --expected-wheel-sha256` (the record's own `expected_wheel_sha256` is
  advisory and is not a pin). The classifier must return `GO_PENDING_REPRO`
  on the complete, provenance-pinned record, and the vendor's standalone repro
  must pass; the verdict alone is not sufficient.
- `tools/verify_gate0_evidence.py` re-run against the new wheel's hashes; no
  stale hash is carried forward.
- The coordinator assigns one idle C550 GPU (physical id + PCI bus + UUID from
  `mx-smi`), with the deployed service stopped by the coordinator. No service
  start/stop by this task.
- The frozen shape grid is `bench/workloads.json` (39 declared rows, 36
  unique M values); the contract oracle is `tools/golden_oracle.py` with the
  frozen vectors in `tools/golden_vectors.json`. Arm A/B must use the same
  grid rows and the same oracle for the exact/fast comparison.
- The canonical harness files are pinned by path and hash and must be copied
  unchanged into the task branch as the first Gate 2 harness step:
  `standalone_metax_benchmark_template.py` SHA-256
  `887c31e6276f68a1e3af45a97959aadeb84ed0e9172fad959a986cc2278976c4`
  (main blob `b9611002dfec6e47edb2926bc1030116719dd1b2`), and
  `metax_bench_common/README.md`
  `61c963bbcdbb41db5ab88f4249dfa9ad0da205c4535ebd9d10d1eea2cfe002c0`,
  `metax_gate.py`
  `26528ee4a1a279a5048e51560101f8f4ba8b04ac71b6885ad1e46f10c0a443fc`,
  `summarize_results.py`
  `6fdb10952b183d68c246cb90a06831076f8b3ffe72f890e83232dbad1a90a9cc`.
  **These files are absent from this worktree**; adding them (unchanged) is the
  first Gate 2 harness step.

## 2. Arms

- **Arm A (deployed reference):** the per-expert W4A8 `FusedMoeGEMM` down GEMM
  with `mul_routed_weight=True`, writing `C` `(M*6, 5120)` bf16, followed by
  the AOT `sgl_kernel.moe_sum_reduce` (`moe_sum_reduce_kernel<1,6>`) with
  `routed_scaling_factor=1.5`.
- **Arm B (candidate):** the vendor combine or combine output mode, no
  `moe_sum_reduce`. The arm must declare either contract A (weight already in
  `C`; combine sums only) or contract B (`mul_routed_weight=False`; combine
  applies the weights). Contract A is the only exact path; contract B is fast
  mode only.
- Both arms use the same process, current stream, input tensors, output
  allocation policy, zero-init policy, and workload rows.
- The feature flag/selection defaults **OFF**; when OFF the deployed path must
  be byte-identical to Arm A.

## 3. Correctness matrix

| check | pass criterion |
|---|---|
| Output shape/dtype/stride | `(M, 5120)` bf16, stride matches Arm A |
| Poison-before-run | output buffer filled with NaN/sentinel before each arm; every written element must be non-poisoned |
| Exact-mode comparison | `max_abs_diff == 0` and mismatch count 0 vs Arm A on every row |
| Fast-mode comparison (same bf16 `C`) | at most one bf16 ULP per element (0 expected; the skipped per-contribution cast is a no-op); ULP histogram and mismatch count recorded; model-QA gate required |
| Fast-mode comparison (fp32 `C` or contract B) | no one-ULP pass criterion: cancellation can amplify the skipped cast by orders of magnitude; record `max_abs_diff`, the ULP histogram, and the mismatch count, and require a declared measured band plus the model-QA gate |
| NaN/Inf policy | out-of-contract inputs are documented; no silent NaN propagation into the deployed path |
| Sentinel rows | for Arm B (candidate combine), `token_id == -1` / padded rows contribute nothing and changing sentinel values leaves the output unchanged; for Arm A (deployed reducer), filtered slots must be zero in `C` because the reducer sums all `topk` slots |
| Route order | ascending `k` accumulation for exact mode; a descending or tile-order result is rejected |
| Route permutations | for the same per-token contribution set, permuting the input route rows (and the sorted row order) must produce bit-identical per-token outputs; the oracle `combine_sorted_rows` is the reference. A tile-order-dependent result is rejected |
| Scale point | `routed_scaling_factor=1.5` applied once, after the k-sum, before the single bf16 cast |
| Weight point | contract A rejects non-unit `topk_weights`; contract B applies them exactly once; a double weight is rejected |
| Per-channel scales | the vendor's B-scale layout matches the deployed per-channel int4 checkpoint (`group_size=null`) |
| Alias/in-place | `out` may alias `hidden_states` under `inplace=True`; zero-init before the combine; no row is read after overwrite |
| Strided/misaligned | the captured stride contract is honored or the row falls back to Arm A |
| Repeated runs | fast-staged: same inputs produce the same bits across at least 10 runs; fast-atomic: a declared measured replay ULP distribution, or the run is rejected |
| Graph capture | exact or fast-staged: capture + 10 replays are bitwise identical; fast-atomic: a measured replay ULP distribution with no drift beyond the declared band. A mode that misses its rule is rejected for graph capture and falls back to Arm A |
| Fast-mode determinism | the vendor declares deterministic fast-staged or order-nondeterministic fast-atomic; atomic is accepted only under a measured replay ULP distribution, never a bitwise claim |
| `topk_weights` layout | the flattened `(M*topk,)` tensor with `w = topk_weights.view(-1)[token_ids[i]]`, not a 2-D index |
| `C` rank/shape | the vendor's accepted rank is declared (2-D `(M*topk, N)` or 3-D `(M, topk, N)`) and asserted; no silent flattening |
| NaN/FTZ/subnormal probe | Gate 2 measures the deployed and candidate NaN-payload, FTZ/DAZ, and subnormal behavior; the CPU oracle does not certify hardware behavior |
| Dispatch correctness | every unverified condition falls back to Arm A (see §4) |
| Activation proof | a per-call counter/debug log or a marker trace shows Arm B is actually active; the baseline arm shows zero candidate hits |
| Shape coverage | the four production shapes plus the 35-row regression grid; the candidate's supported set is compared with captured serving rows, not assumed from the request length |

## 4. Dispatch and fallback matrix

The candidate may select Arm B only when **every** row below is verified. Any
unverified, mismatched, or missing condition falls back to Arm A.

| condition | required for Arm B | fallback trigger |
|---|---|---|
| Arch | xcore1000/C550 combine kernel instantiated | any other arch, missing fatbin evidence |
| Scale layout | per-channel int8xint4 (`group_size=null`) | blockwise, FP4/FP8, mixed, unknown |
| Routing layout | standard `token_ids`/`expert_ids`/`moe_align_block_size` | EP `packed_recv_*`, symmetric-buffer-only, unknown |
| `topk` | 6 | any other topk |
| `mul_routed_weight` | `True` for contract A (weight already in `C`; unit/absent `topk_weights`); `False` for contract B (weight applied in the combine) | ambiguous, mismatched, or double-weighting |
| `apply_router_weight_on_input` | `False` for the deployed contract A | `True` (the weight may already be in `C` through the input path, so contract B could double-weight) |
| Fast/contract selection | exact contract A, or fast contract B with model-QA approval and fast-mode evidence | contract B claimed as exact, or no model-QA approval |
| `no_combine` | false | true |
| `fuse_add_to_output` | false | true |
| `mask_output` | false | true |
| `c_sorted` | false | true |
| LoRA hooks | absent or preserved | any after-down hook |
| Output alias | declared and tested | unverified alias |
| Workspace/symmetric memory | declared and sufficient | missing or unverified |
| Graph capture | declared and meets its mode rule: bitwise replay for exact/fast-staged, measured replay ULP distribution for fast-atomic | misses its mode rule or is not replay-stable |
| TP/EP | deployed TP8/EP1 | any other topology |
| Shape | inside the verified set | outside the set |
| Dtype/layout | bf16 C, per-token int8 A, per-channel int4 B | any other dtype/layout |
| A-scale layout | per-token/1-D, `is_scale_a_1d=True`, `use_hier_scale=False`, `scale_t=None` | any other A-scale layout |
| `topk_weights` dtype/layout | fp32 flattened `(M*topk,)` | any other dtype/layout |
| Token/expert id dtype | the captured `token_ids`/`expert_ids` dtype | any other dtype |
| Routed scaling | exactly 1.5, applied once | other value or double application |
| Shape set | `N=5120`, `K=288`, `E=384`, `topk=6`, inside the verified M set | outside the verified set |
| Workspace | declared size/alignment/lifetime sufficient for the verified shapes | missing, insufficient, or unverified |
| Wheel identity | `.so`, header, wrapper, and xcore1000 fatbin hashes match their required independent pins (the re-entry classifier refuses GO without all four pins) | stale, skewed, or unrecorded hash |

Support is never inferred from a symbol name, a successful import, or a vendor
summary. The dispatch table, guard code, and per-shape evidence are Gate 2
deliverables.

## 5. Performance model and the corrected staging arithmetic

Gate 2 must count, per shape:

- avoided GEMM writes: `M*6*N*2` bytes of `C` no longer written;
- avoided reducer traffic: `M*(topk+1)*N*2` bytes of reads/writes;
- initialization and finalize traffic, if the combine needs a zeroing or
  finalize kernel;
- atomic cost and contention (if any);
- launch overhead at 38 calls per step.

**Correction.** The full fp32 top-k staging cost, if a vendor design stages
all routes, is `M*topk*N*4` bytes, not `M*N*4`. That is **312.0 MB at
M = 2,539** and 2,013.3 MB at M = 16,384. At the four production shapes:

| M | `M*topk*N*4` | decimal MB |
|---:|---:|---:|
| 176 | 21,626,880 B | 21.6 |
| 2,539 | 311,992,320 B | 312.0 |
| 8,368 | 1,028,259,840 B | 1,028.3 |
| 16,384 | 2,013,265,920 B | 2,013.3 |

The earlier `gap0.md` staging column used `M*N*4` (3.6/52.0/171.4/335.5 MB);
that understated the top-k staging by a factor of 6 and must not be quoted to
the vendor as the full fusion cost. A design that stages all routes in fp32 is
unlikely to win; prefer a per-token serialized accumulator or a deterministic
finalize that does not write the full top-k buffer.

## 6. Performance gates

These are two separate gates; do not merge them.

### 6.1 Operator-chain gate (Gate 2, standalone)

- `moe_sum_reduce_kernel<1,6>` calls per step at M = 2,539: **38 → 0** in Arm
  B; the marker must be absent from the candidate trace.
- Net prefill improvement at M = 2,539: **at least 0.9 %**.
- No grid shape regresses more than **1 %**.
- Report event and wall latency separately, with raw per-row samples, for
  Arm A and Arm B. Wall latency judges the standalone call cost; event latency
  explains the kernel change.
- Report `achieved_us / roofline_us / utilization %` per shape. Roofline time
  is `max(bytes/BW_achievable, FLOPs/peak_compute)`; the reduce traffic uses
  the measured copy bandwidth envelope, not a data-sheet peak.

### 6.2 Gate 3 e2e gate

- Same script, single-machine deployed baseline, at least 3 rounds.
- Improvement **at least 0.5 %** and above the measured A/A noise band.
- Model QA if the result is not bitwise: at least 100 prompts byte compare,
  GSM8K noise band, logprob drift.
- The ideal removal of a 1.17 % share caps the e2e gain near **1.012x**; the
  generic 1.2x promotion target is arithmetically impossible for this gap and
  must not be used as an acceptance gate.

## 7. Provenance and artifacts

Record for every run: task slug, wheel version and `libmctlassEx.so` SHA-256,
source commit of the task adapter, build command, loaded `.so` path, MACA SDK /
KMD / BIOS, torch / triton / SGLang / mcoplib versions, physical GPU id + PCI
bus + UUID, before/after GPU idleness, exact command line, workload manifest
SHA-256, and raw result JSONL. Every correctness row records input hashes,
`max_abs_diff`, ULP histogram, mismatch count, and graph-replay logs.

## 8. Non-claims

This specification does not assert that the vendor surface exists, that a
combine is faster, or that a GPU result exists. It is the Gate 2 protocol only.
Gate 1A remains BLOCKED-VENDOR until the preconditions in §1 are satisfied.
