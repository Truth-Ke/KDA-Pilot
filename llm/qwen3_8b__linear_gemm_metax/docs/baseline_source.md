# Baseline source — Qwen3-8B dense linear on MetaX C500

## Verdict on baseline kind

**Binary / API baseline.** The deployed kernel is the vendor ATen bf16 GEMM
shipped inside the MetaX PyTorch port. There is no task-reachable source tree
that produces the executing binary, and no custom `.so` to copy.

## What the capture proves is deployed

`docs/captured_kernel_api_shapes.json` records a fresh SGLang kernel-API capture
of Qwen3-8B BF16 TP=1 on a MetaX C500 (`--disable-cuda-graph`, eager, radix cache
on, physical GPU 2 at capture time):

| field | value |
|---|---|
| `function` | `torch.nn.functional.linear` |
| `total_calls` | 80064 |
| `production_calls` | 14544 |
| `warmup_only_calls` | 65520 |
| `workload_count` | 88 (52 production, 36 warmup-only) |

Every captured call is `F.linear`. The optimized `bf16_gemm_dispatch` branch in
`sglang/srt/layers/quantization/unquant.py` was **never taken** — 0 captured
calls. So the production kernel is ATen's, reached via
`F.linear -> at::linear -> at::mm` (bias is `None` on all 88 rows), and the
MetaX BLAS-backed ATen GEMM behind it.

> Call-count correction: an earlier working note quoted "11808 of 15840" decode
> calls. Those numbers do not come from this frozen artifact. Recomputed from
> `bench/workloads.json`: production `observed_calls` total **14544**, of which
> **13104 (90.1%)** have `M <= 8` and **10656 (73.3%)** have `M == 1`. The
> qualitative conclusion is unchanged and in fact stronger; the exact figures
> used everywhere in this task are the recomputed ones.

## The local stand-in and why it is legitimate

`baseline/deployed_linear.py` calls

```python
torch.mm(x, weight.t(), out=out)
```

Three reasons this is the correct destination-passing form of the deployed call:

1. **Same lowering.** For 2-D input and `bias=None`, `at::linear` lowers to
   `at::mm(input, weight.t())`. `out=` selects the `at::mm_out` overload — the
   same kernel, only the owner of the output storage differs.
2. **Same ABI on both sides.** The benchmark contract forbids allocating output
   tensors inside the timed call. `F.linear` allocates; `torch.mm(out=)` does
   not. The candidate is also destination-passing, so neither side pays for an
   allocation the other avoids.
3. **Bitwise equality is measured, not assumed.** `bench/correctness.py`
   computes `deployed_reference(x, weight) = F.linear(x, weight)` on every row
   and asserts `torch.equal(torch.mm(x, weight.t(), out=o), F.linear(x, weight))`.
   That is an exact bit comparison, not a tolerance. A single differing bit
   fails the row and is reported as `baseline_bitwise_eq_deployed_linear=false`.
   Result: see `docs/results.md` and `bench/correctness.json`.

`weight.t()` is a **view**: zero-copy, no transpose kernel is launched, no extra
memory traffic. The adapter adds nothing the deployed path does not also do.

## What is deliberately excluded

* **sglang is not imported.** Task-local isolation, enforced at runtime by
  `bench/metax_gate.py::assert_no_banned_imports()` inside every measurement
  worker. Importing it would also pull in a dispatch branch the capture proves
  is dead.
* **The torch custom-op / python wrapper layer is excluded on BOTH sides.** The
  candidate is called at library level too, so wrapper overhead is symmetric.
* **No bias epilogue.** `args[2] is None` on all 88 rows; `bench/adapter.py`
  raises rather than inventing a bias if that ever changes.

## Provenance of the executing binary

`baseline/deployed_linear.py::loaded_binary_path()` reads `/proc/self/maps` in
the live measurement process and returns the distinct mapped shared objects
matching `libtorch_cuda`, `libtorch_cpu`, `libmablas`, `libmcblas`, `libmaca`.
The value is recorded in `bench/correctness.json` under `baseline_binary` —
it is read from the process, not guessed from the package layout.

## Candidate route decision (for contrast)

`MCTlassEx` was checked first, per the MetaX routing rule.
`/opt/maca/include/mctlassEx/mctlassEx.h` exposes only `ContiguousGrouped`,
`GroupGemm`, `FuseMoe` and `Scaled` descriptors — **no plain dense bf16 GEMM
API**. Ex therefore has no exact match for this contract, and MCTlass Base
`mctlass::gemm::device::MacaGemmGrouped` is used instead, with
`LayoutA=RowMajor`, `LayoutB=ColumnMajor`, bf16 in / FP32 accumulate,
`problem_count=1`. That layout pair is exactly torch's `F.linear` memory layout:
`x` is `(M,K)` row-major and `weight` is `(N,K)` row-major, which *is* `(K,N)`
column-major. No physical transpose of the weight is performed anywhere.
