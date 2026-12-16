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
| M <= 8, N = 4096, contiguous bf16 | mcTriton cached-run | 4 | 4096 | True | dispatch-bound regime; the timed call is the public entry, guard included |
| 384 <= M < 1024, N = 4096 | mcTriton cached-run | 2 | 4096 | True | measured ~13% kernel-time win at M=721/809 (`tests/tune_midm.py`) |
| M >= 1024, N = 4096 | mcTriton cached-run | 4 | 4096 | True | bandwidth-bound; within ~4% of the 4-buffer traffic envelope |
| Other M, N = 4096 | mcTriton cached-run | 4 (or 2 in the band) | 4096 | True | frozen grid covers M in {1..8192}; no production row outside it |
| N != power of two, N <= 16384 | mcTriton cached-run (masked) | 4 (or 2 in the band) | next_power_of_2(N) | False | masked load/store branch; verified at N=6144 |
| N > 16384 | deployed baseline | — | — | — | guard bound; not part of the captured contract |
| non-contiguous x/residual | deployed baseline | — | — | — | explicit fallback; verified by the strided probe |
| dtype != bf16, CPU tensor, mixed devices, short/wrong weight, tensor eps, M<=0, numel >= 2^31, partial storage overlap | deployed baseline | — | — | — | guard negative cases |

The launcher cache key is `(M, N, device, alignment)` where `alignment` packs
the three pointers' low 4 bits (4 bits apart). The eps scalar is normalized to
a Python float before every launch, so the compiled scalar argument is always
fp32 and int/float eps inputs share one specialization (there is deliberately
no eps axis in the key). Triton specializes 16-byte divisibility per pointer,
so the per-pointer classes are kept separate — an OR of the three could
collide two divisibility sets and reuse an over-aligned binary. Contiguity is enforced by the
guard, so row strides are exactly N. `num_warps` and `BLOCK`/`EVEN` are pure
functions of M and N and are therefore covered indirectly by the key. The cached direct launch is used
only on mcTriton 3.6.0 and when the CompiledKernel exposes
`run`/`function`/`packed_metadata`; otherwise the normal `kernel[grid]` path is
used. Multi-device execution is not exercised on this single-GPU task; the key
and the device-handle initialization are device-scoped.

### Public-entry hot path (the timed candidate)

`fused_add_rmsnorm_candidate` is the configured entry. On every call it:

1. builds one cheap contract-class key (bf16 dtype identities, M/N/device,
   contiguity flags, weight numel/dim/stride, eps scalar kind). Exact
   `x is residual` aliasing or any pointer pair that cannot be proven disjoint
   skips the cache and runs the full `supported()` check every call — those
   inputs never appear in the captured deployment and stay fully guarded;
2. looks the class up in the dispatch cache (the class includes the launcher's
   per-pointer alignment classes, so the launcher key is its first four
   fields). A
   miss runs the full `supported()` (storage-overlap checks included), builds
   or reuses the compiled launcher, and stores the launch closure — or `False`
   for a rejected class; a hit skips all of that;
3. calls the stored launch closure (one dict lookup), which reads the current
   raw stream live on every call.

So the validated fast path still rejects out-of-contract inputs: the cache key
carries every property `supported()` decides on for disjoint bf16 inputs, and
non-disjoint/unknown inputs pay the full guard. The gate is measured: the
public-entry decode geomean below is the configured entry's own number, not a
lean proxy.

## Fallback policy

Any input outside the captured contract routes to the deployed
`sgl_kernel.fused_add_rmsnorm` through the task-local adapter and must match it
exactly. This is enforced in the PUBLIC entry named by `config.toml`
(`solution/fused_add_rmsnorm_mctriton.py::fused_add_rmsnorm_candidate`), not
only in the benchmark adapter; `probe__public_entry_fallback` verifies strided
and fp16 inputs through that entry against exact baseline outputs. The capture
is 100% contiguous BF16 at hidden 4096, so no production row exercises the
fallback; the strided/guard/public-entry probes do (`bench/correctness.py`),
and the fallback route is visible per row in `bench/results.jsonl` (`route`
field).

## Per-regime measured results

Filled from the authoritative run (`docs/verdict.json`, `docs/results.md`):

These are the configured public entry's numbers (guard included), measured on
the clean checkout at commit `576bd11` (`docs/verdict.json`, `docs/results.md`):

| Regime | Production rows | Production calls | Equal-weight wall geomean | Call-weighted wall geomean | Verdict |
|---|---|---|---|---|---|
| decode (M <= 8) | 3 | 6552 (90.1%) | **1.2151x** | 1.2156x | **GO** |
| prefill (M > 8) | 10 | 720 (9.9%) | **1.5976x** | 1.5976x | **GO** |

Per-row wall speedups — decode: M=1 1.212, M=7 1.200, M=8 1.233.
Prefill: M=13 1.230, M=32 1.291, M=46 1.284, M=181 1.474, M=721 1.848,
M=809 1.792, M=1291 1.804, M=2251 1.822, M=4501 1.816, M=8192 1.823.
All 13 production rows use the mcTriton route; no production row falls back.
The two synthetic fallback rows (strided bf16 with last-dim stride 1, and
fp16) exercise the PUBLIC entry's baseline-fallback route under the same
timing harness and are reported in the fallback bucket below. The strided,
fp16 and guard probes exercise the same route in `bench/correctness.py`
(48-row suite: 44 pass rows + 4 expected-fail probes, `all_ok=True`, exact
baseline match on fallback).

## Per-bucket speedups

| Bucket | Rows | Wall speedup |
|---|---|---|
| kernel (mcTriton, cached-run) | 13 production + 9 warmup-only | decode geomean **1.2151x**, prefill **1.5976x** (production) |
| fallback (public entry -> deployed baseline) | 2 synthetic (strided bf16, fp16) | strided **0.998x**, fp16 **0.997x** |

The fallback bucket is parity by design: the candidate is the configured
public entry, which runs its guard and then calls the deployed baseline, while
the baseline side calls the deployed baseline directly. Both fallback rows are
timed by the same harness (7 trials, common inner count, fresh per-call state)
and recorded with `route: baseline-fallback` in `bench/results.jsonl`.
