# Oracle contract audit — independent Codex review

Date: 2026-12-14. CPU-only. Codex model `deepseek-v41-flash-1017:max`,
duration 781 s, exit 0. Raw log:
`.humanize/kernel-agent/codex_oracle_audit.log` sha256
`ad3c9b3043018a1a0b745bcb297d41ebe016c6140ddc67014b2b160de596769e`.

**Verdict: ISSUES found and integrated.** The audit independently derived the
reducer arithmetic from `mcoplib op/sglang/csrc/moe/moe_sum_reduce.cu` (local
release `mcoplib_0.4.15` at `e83f730`; deployment `0.4.15+g28d5782` is
source-consistent but binary-unverified) and compared it with
`tools/golden_oracle.py`.

## Derivation confirmed

- The measured path is the bf16 static kernel, eight fp32 accumulators per
  lane, k ascending with `#pragma unroll 8`, scale after the k-sum, one bf16
  RNE cast per output element. TOPK=6 selects the `case 6` launch; the measured
  symbol is `moe_sum_reduce_kernel<1,6>`.
- The deployed down GEMM passes `mul_routed_weight=True`, so the routed weight
  is inside `C`; the reducer signature has no weight tensor. Contract A is the
  deployed contract.

## Issues found and fixes applied

| issue | fix |
|---|---|
| `combine_contract_b` accepted unknown modes | rejects every mode other than `fast`; test added |
| contract B accepted non-bf16 contributions | rejects non-bf16 C values; test added |
| `_weight_is_one` ignored length | checks the contribution length; test added |
| double-weight test conflated mode and weight | rewritten as a single-vs-double contract-B test |
| fast mode was documented as atomic/order-free while the oracle is deterministic | split into deterministic fast-staged (oracle) and order-nondeterministic fast-atomic (measured ULP distribution only, never bitwise); `combine_fast_with_order` and a test added |
| sentinel/zero-init claims conflated the deployed reducer and a candidate combine | `deployed_reducer_contiguous` models the overwrite/all-slots reducer; `combine_sorted_rows` models the candidate sentinel skip; `accumulate=True` requires a zeroed output; tests added |
| padded/topk-major strides were overclaimed as deployed behavior | the deployed reducer requires a contiguous `(M, topk, N)` buffer; the padded test is labelled a candidate-API contract; `deployed_reducer_contiguous` rejects non-contiguous input |
| route completeness was not enforced | `combine_sorted_rows` requires exactly `topk` unique k values in `[0, topk)`; duplicate/missing-k tests added |
| `topk_weights` was not modelled end to end | contract B uses the flattened `(M*topk,)` layout (`w = topk_weights[token*topk + k]`) in both token-major and sorted-row APIs |
| mutation coverage was incomplete | unknown-mode, wrong-length, non-bf16, duplicate-k, missing-k, nonzero-sentinel, fast-order, and max-finite-ULP tests added |
| provenance claimed the kernel file was byte-identical at `a5817cbe` | corrected: pinned blob `e10aa7a4...` plus the recorded two-line patch reconstructs `528dd238...`; the shared worktree moved to `15ec9fce` and is recorded as drift |
| fusion-flag hazard was understated | documented: enabling the flag on W4A8 passes a 3-D `C`, does not consult `mctlass_output_supported`, and does not flatten `C` |
| reducer citations were imprecise | corrected to `BF16Vec8` `:55-67`, kernel `:70-134`, scale `:117-118`, casts `:123-130` (one per element) |

## Remaining Gate 2 probes (not oracle claims)

- Bitwise parity against the deployed `0.4.15+g28d5782` binary: source is
  consistent, binary is unverified.
- NaN-payload behavior, MACA FTZ/DAZ, and subnormal handling on hardware.
- Atomic fast-mode replay determinism (only a measured ULP bound is
  acceptable; never a bitwise claim).
- The `num_tokens <= 32` `torch.compile` path and the `topk == 2 && scale ==
  1.0` `torch.add` path are outside the measured contract.

The oracle is a contract reference only. It does not validate the deployed
binary, the vendor kernel, hardware arithmetic, graph replay, or performance.
