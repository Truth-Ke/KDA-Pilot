# Golden oracle — CPU contract for the W4A8 down-GEMM weighted sum

Date: 2026-12-14. Status: CPU-only contract reference. No GPU, service, vendor
contact, candidate, or benchmark was used.

## 1. What this oracle is

`tools/golden_oracle.py` is a standard-library-only reference for the
numerical contract that a vendor combine must satisfy. It models:

- bf16 round-to-nearest-even from float32, implemented twice: a bit-level
  rounder and an exact-rational (`Fraction`) rounder;
- the deployed reducer: k-ascending fp32 accumulation, scale applied after
  the k-sum, exactly one final bf16 RNE cast;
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
and calls `__float2bfloat16_rn` once. The deployment dist-info is
`0.4.15+g28d5782` and commit `28d5782` is absent locally, so the reducer source
is **source-consistent but binary-unverified**; Gate 2 must compare against
the deployed binary.

## 3. Exact versus fast mode

| mode | per-contribution rounding | accumulation | parity expectation |
|---|---|---|---|
| `exact` | each contribution is rounded to bf16 RNE before accumulation | fp32, k ascending, scale after the sum | the only mode that can be bitwise identical to the deployed reducer |
| `fast` | none | fp32, k ascending, scale after the sum | at most one bf16 ULP, plus the model-QA gate; not bitwise |

The frozen `fast_vs_exact_rounding_*` vectors demonstrate a concrete case
where the two modes produce different bf16 outputs (`0x4110` versus `0x4111`).

## 4. Weight contracts

The deployed down GEMM passes `mul_routed_weight=True`, so the routed weight
`w[t,k]` is already inside `C`. This creates two admissible vendor contracts:

- **Contract A (exact path):** the combine sums the contributions and applies
  only the final scale. Passing non-unit `topk_weights` is a double-weighting
  error; `combine_contract_a` raises `ContractError`.
- **Contract B (fast path only):** the candidate GEMM is called with
  `mul_routed_weight=False`; the combine applies `topk_weights` before the
  sum. This cannot be bitwise exact against the deployed reducer because the
  per-expert bf16 rounding point differs. `combine_contract_b` rejects
  `mode="exact"`.

The vendor request must state which contract the proposed API implements. Do
not assume that a `topk_weights` argument is harmless.

## 5. Edge conditions covered

- sentinel rows (`token < 0`) contribute nothing;
- route order is ascending `k`; the sorted-row API enforces it;
- the output must be zero-initialized before the combine; a nonzero entry is
  rejected;
- strided token-major and topk-major buffers produce the same result as the
  contiguous buffer;
- signed zero, bf16 subnormals, overflow to infinity, and NaN quieting are
  implemented and tested;
- the exact mode preserves the per-contribution bf16 value; the fast mode does
  not.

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
