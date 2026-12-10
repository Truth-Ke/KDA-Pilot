"""Task-local adapter for the DEPLOYED MetaX dense-linear baseline.

Baseline kind: **binary / API baseline**.

What is actually deployed
-------------------------
The serving capture behind bench/workloads.json records 15840 calls to
``torch.nn.functional.linear`` and ZERO calls to sglang's optimized
``bf16_gemm_dispatch`` path. The optimized branch in
``sglang/srt/layers/quantization/unquant.py`` is never taken on this deployment,
so the kernel that runs in production is ATen's own bf16 GEMM, reached through
``F.linear`` -> ``at::linear`` -> ``at::mm``/``addmm`` -> the MetaX BLAS-backed
ATen kernel. There is no custom .so to copy: the baseline IS the vendor ATen
binary shipped in the MetaX PyTorch port.

Why ``torch.mm(x, weight.t(), out=out)`` is the right local stand-in
------------------------------------------------------------------
``F.linear`` allocates its own output; the benchmark contract requires a
destination-passing call so that baseline and candidate have a symmetric ABI
and neither side pays for an allocation the other avoids. For a 2-D input and
``bias=None`` (every captured row has ``args[2] is None``), ``at::linear``
lowers to exactly ``at::mm(input, weight.t())``. Passing ``out=`` selects the
same ``at::mm_out`` overload and the same kernel; the only difference is who
owns the output storage.

This is not an assumption. bench/correctness.py asserts, on every workload row,
that

    torch.mm(x, weight.t(), out=o)   ==   torch.nn.functional.linear(x, weight)

BITWISE (``torch.equal``, not a tolerance). If that ever fails the harness
reports it as a failed check rather than silently comparing against a different
kernel. ``weight.t()`` is a view -- zero-copy, no transpose kernel is launched --
so the adapter adds no work that the deployed path does not also do.

Importing sglang here would violate the task-local isolation rule, and would
also drag in a dispatch branch that the capture proves is dead.

No tensor is allocated here: the caller passes a preallocated ``out``.
"""

from __future__ import annotations

import torch


def linear_baseline(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """out <- x @ weight.T, the deployed ATen bf16 GEMM, destination-passing.

    bias is None on every captured row, so no addmm/epilogue is involved.
    """
    return torch.mm(x, weight.t(), out=out)


def deployed_reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The literal deployed call, allocating its own output.

    Used ONLY by the bitwise-equality check in bench/correctness.py. Never used
    on a timing path, because the allocation would make the ABI asymmetric.
    """
    return torch.nn.functional.linear(x, weight)


def loaded_binary_path() -> str:
    """Provenance: the shared objects that actually back this call, read from
    the live process map rather than guessed from the package layout.

    ATen's bf16 GEMM on MetaX is dispatched into the vendor BLAS/runtime, so the
    interesting names are the torch CUDA/ATen libs and the MACA BLAS libs. Returns
    a ';'-joined list of the distinct matching mappings.
    """
    needles = ("libtorch_cuda", "libtorch_cpu", "libmablas", "libmcblas", "libmaca")
    found: list[str] = []
    try:
        with open("/proc/self/maps", encoding="utf-8") as handle:
            for line in handle:
                if not line.rstrip().endswith(".so"):
                    continue
                path = line.split()[-1]
                if any(n in path for n in needles) and path not in found:
                    found.append(path)
    except OSError:
        pass
    return ";".join(found) if found else "unknown"
