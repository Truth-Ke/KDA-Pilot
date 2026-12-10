# Dispatch table — qwen3_8b__fused_add_rmsnorm_metax

The captured workload spans token counts M from 1 to 8192 at hidden size 4096,
all contiguous BF16 with eps=1e-6. The candidate is shape-specialized: one
mcTriton program per row, with a measured `num_warps` band and an explicit
fallback to the deployed baseline for anything outside the captured contract.

## Regime boundary

- **decode**: captured M <= 8 (serving decode batch sizes; production rows
  M in {1, 7, 8}, 6552 of 7272 production calls).
- **prefill**: captured M > 8 (720 of 7272 production calls; the M=13 row
  captured under `decode_bs1` is classified prefill by its captured M).

`bench/summarize_results.py` scores these regimes separately; there is no
cross-regime headline.

## Kernel selection

| Condition | Route | num_warps | BLOCK | EVEN | Notes |
|---|---|---|---|---|---|
| M <= 8, N = 4096, contiguous bf16 | mcTriton cached-run | 4 | 4096 | True | dispatch-bound regime; guard/route resolved outside the timed call |
| 384 <= M < 1024, N = 4096 | mcTriton cached-run | 2 | 4096 | True | measured ~13% kernel-time win at M=721/809 (`tests/tune_midm.py`) |
| M >= 1024, N = 4096 | mcTriton cached-run | 4 | 4096 | True | bandwidth-bound; within ~4% of the 4-buffer traffic envelope |
| Other M, N = 4096 | mcTriton cached-run | 4 (or 2 in the band) | 4096 | True | frozen grid covers M in {1..8192}; no production row outside it |
| N != power of two, N <= 16384 | mcTriton cached-run (masked) | 4 (or 2 in the band) | next_power_of_2(N) | False | masked load/store branch; verified at N=6144 |
| N > 16384 | deployed baseline | — | — | — | guard bound; not part of the captured contract |
| non-contiguous x/residual | deployed baseline | — | — | — | explicit fallback; verified by the strided probe |
| dtype != bf16, CPU tensor, mixed devices, short/wrong weight, tensor eps, M<=0, numel >= 2^31, partial storage overlap | deployed baseline | — | — | — | guard negative cases |

The cache key is `(M, N, device, alignment_mask)`. Contiguity is enforced by
the guard, so row strides are exactly N; `alignment_mask` is the OR of the
three pointers' low 4 bits, covering Triton's 16-byte alignment specialization.
`num_warps` and `BLOCK`/`EVEN` are functions of M and N and therefore covered
by the key. The cached direct launch is used only on mcTriton 3.6 and when the
CompiledKernel exposes `run`/`function`/`packed_metadata`; otherwise the
normal `kernel[grid]` path is used.

## Fallback policy

Any input outside the captured contract routes to the deployed
`sgl_kernel.fused_add_rmsnorm` through the task-local adapter and must match it
exactly. The capture is 100% contiguous BF16 at hidden 4096, so no production
row exercises the fallback; the strided and guard probes do
(`bench/correctness.py`), and the fallback route is visible per row in
`bench/results.jsonl` (`route` field).

## Per-regime measured results

Filled from the authoritative run (`docs/verdict.json`, `docs/results.md`):

<!-- RESULTS_TABLE -->
