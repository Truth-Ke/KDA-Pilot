# Golden oracle — CPU contract for the W4A8 down-GEMM weighted sum

Date: 2026-12-14. Status: CPU-only contract reference. No GPU, service, vendor
contact, candidate, or benchmark was used.

## 1. What this oracle is

`tools/golden_oracle.py` is a standard-library-only reference for the
numerical contract that a vendor combine must satisfy. It models:

- bf16 round-to-nearest-even from float32, implemented twice: a bit-level
  rounder and an exact-rational (`Fraction`) rounder;
- the deployed reducer: k-ascending fp32 accumulation, scale applied after
  the k-sum, exactly one final bf16 RNE cast per output element;
- the exact combine mode: every per-expert contribution is first rounded to
  bf16, then accumulated in fp32;
- the fast combine mode: fp32 accumulation without the per-contribution bf16
  rounding, followed by the scale and one cast;
- the weight contracts A and B, the sentinel-row rule, the zero-init
  contract, strided token-major buffers, and route order.

The frozen vectors are in `tools/golden_vectors.json`; the generator is
`tools/generate_golden_vectors.py`; the tests are
`tools/test_golden_oracle.py`.

## 2. The deployed arithmetic

For token `t`, route `k`, column `n`, with the down GEMM called with
`mul_routed_weight=True`:

```text
C[t*topk + k, n] = bf16_rne( acc_fp32(t,k,n) * a_scale[t] * b_scale[e,n] * w[t,k] )
out[t, n]        = bf16_rne( ( sum_{k=0..5} float(C[t*topk + k, n]) ) * 1.5 )
```

The reducer source `mcoplib op/sglang/csrc/moe/moe_sum_reduce.cu` (local
`mcoplib_0.4.15` at `e83f730`) uses eight fp32 accumulators, reads `k` in
ascending order with `#pragma unroll 8`, multiplies by `scale` after the sum,
and calls `__float2bfloat16_rn` once per output element. The deployment dist-info is
`0.4.15+g28d5782` and commit `28d5782` is absent locally, so the reducer source
is **source-consistent but binary-unverified**; Gate 2 must compare against
the deployed binary.

## 3. Exact versus fast mode

| mode | per-contribution rounding | accumulation | parity expectation |
|---|---|---|---|
| `exact` | each contribution is rounded to bf16 RNE before accumulation | fp32, k ascending, scale after the sum | the only mode that can be bitwise identical to the deployed reducer |
| `fast` | none | fp32, k ascending, scale after the sum | 0 ULP when it consumes the same bf16 `C` as exact (the skipped cast is a no-op); with an fp32 `C` no ULP bound holds — cancellation can amplify the difference, so a declared measured band plus the model-QA gate is required; not bitwise |

The frozen `fast_vs_exact_rounding_*` vectors demonstrate a concrete case
where the two modes produce different bf16 outputs (`0x4110` versus `0x4111`);
they feed non-bf16 fp32 contributions so the rounding difference is visible.
In the deployed contract A path `C` is already bf16, so exact and fast produce
the same result. The divergence matters for an fp32-`C` or contract-B
candidate, where a cancellation case can exceed one bf16 ULP by orders of
magnitude and must be covered by a measured band, never by a one-ULP pass
criterion.

**Deterministic fast-staged versus order-nondeterministic atomic.** The
oracle's `fast` mode is *deterministic fast-staged*: fp32 accumulation in
ascending `k`, then the scale and one cast. It does not model an atomic
combine whose accumulation order varies between runs. `combine_fast_with_order`
can sample an explicit order and shows that two orders can produce different
fp32 accumulators; the final bf16 cast may or may not expose the difference.
An atomic candidate is therefore only acceptable under a declared ULP bound and
the model-QA gate, never under a bitwise-exact claim. The vendor request must
say which fast design it implements.

**Exact parity caveats.** The exact-mode bitwise claim is limited to finite
values, the same bf16 `C`, ascending `k`, IEEE fp32 add/multiply without
flush-to-zero/denormals-are-zero, and the measured static
`moe_sum_reduce_kernel<1,6>` path. The `num_tokens <= 32` `torch.compile`
path, the `topk == 2 && routed_scaling_factor == 1.0` `torch.add` path, the
small-token kernel, and the general fallback kernels are outside the oracle's
measured contract. NaN payloads, MACA FTZ/DAZ behavior, and the deployed
`0.4.15+g28d5782` binary are Gate 2 probes, not oracle claims.

## 4. Weight contracts

The deployed down GEMM passes `mul_routed_weight=True`, so the routed weight
`w[t,k]` is already inside `C`. This creates two admissible vendor contracts:

- **Contract A (exact path):** the combine sums the contributions and applies
  only the final scale. Passing non-unit `topk_weights` is a double-weighting
  error; `combine_contract_a` raises `ContractError`.
- **Contract B (fast path only):** the candidate GEMM is called with
  `mul_routed_weight=False`; the combine applies `topk_weights` before the
  sum. This cannot be bitwise exact against the deployed reducer because the
  per-expert bf16 rounding point differs. `combine_contract_b` rejects every
  mode other than `fast`.

The vendor request must state which contract the proposed API implements. Do
not assume that a `topk_weights` argument is harmless.

## 5. Edge conditions covered

- **Deployed reducer versus candidate combine.** The deployed
  `moe_sum_reduce` reads a contiguous `(M, topk, N)` buffer, sums all `topk`
  slots in ascending `k`, and overwrites `out`. It has no sentinel skip, so a
  filtered `-1` slot must already be zero in `C`. `deployed_reducer_contiguous`
  models that contract and rejects a non-contiguous buffer.
- **Candidate combine.** `combine_sorted_rows` skips rows with `token < 0` and
  requires exactly `topk` unique `k` values in `[0, topk)` per token; a
  duplicate or missing `k` is a routing error. `combine_token_major` models a
  candidate accumulating combine; `accumulate=True` requires an `out` buffer
  and that buffer must be zeroed, while `accumulate=False` models an
  overwriting combine. Both high-level wrappers reject an unknown contract
  value instead of silently treating it as contract A.
- **Route permutations.** `combine_sorted_rows` sorts each token's rows by `k`,
  so permuting the input route rows leaves the per-token output unchanged.
  `test_route_row_permutation_is_invariant` verifies this on a non-commuting
  cancellation vector and includes a negative control showing that an
  input-order accumulator would produce a different result.
- **Weight application.** Contract A is the deployed C with the weight already
  inside each contribution; non-unit or wrong-length weights are rejected,
  including a supplied flattened `topk_weights` at the wrapper level. Contract
  B requires the candidate's bf16 C values (a non-bf16 input is rejected),
  applies flattened `topk_weights[token*topk + k]`, requires the exact
  `(num_tokens*topk,)` length, and is fast-mode only. `topk_weights` is the
  flattened `(M*topk,)` tensor used by the Triton kernel, not a 2-D indexing.
- **Strided buffers.** The padded token-major/topk-major test is a
  candidate-API model, not deployed reducer behavior. The deployed reducer
  requires contiguous `(M, topk, N)` with `stride_token = topk*N` and
  `stride_topk = N`; the 16-byte vector loads also assume an aligned base.
- **Specials.** Signed zero, bf16 subnormals, overflow to infinity, and NaN
  quieting are implemented and tested; NaN payload preservation and hardware
  FTZ/DAZ are not claimed.
- **Modes.** The exact mode preserves the per-contribution bf16 value; the
  deterministic fast-staged mode does not.

## 6. What this oracle does NOT prove

This is a **contract oracle**, not kernel validation. It does not prove:

- that the deployed `moe_sum_reduce` binary behaves exactly like the source;
- that mctlassEx or any vendor combine exists for C500/C550, per-channel
  int8xint4, or the deployed routing;
- anything about GPU arithmetic, graph replay, determinism under atomics,
  performance, or model quality;
- that the vendor's implementation uses the same rounding point or order.

Those require the Gate 2 A/B against the deployed Arm A path on a
coordinator-assigned single GPU, with the correctness and graph-replay gates in
`docs/gate2_harness_spec.md`.

## 7. Reproduce

```bash
python3 tools/generate_golden_vectors.py
python3 -m unittest tools/test_golden_oracle.py -v
```

The tests run with the Python standard library only; this environment has no
NumPy or Torch installed. The bf16 rounders are compared over all 65,536 bf16
patterns, the float32 neighbors of every bf16 midpoint, a seeded random
float32 corpus, and the special values.
