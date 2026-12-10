"""Adapter binding the frozen MetaX dense-linear workloads to baseline/candidate.

Consumes the captured-row schema in bench/workloads.json:
    tensors["arg.0"] = x       (M, K)
    tensors["arg.1"] = weight  (N, K)   <- row-major (N,K) == column-major (K,N)
    args[2]          = bias    (None on every captured row)
    result           = out     (M, N)

Shapes, dtypes and strides come from the record, never from a hardcoded guess.
The row's declared stride is honoured: if a captured tensor was non-contiguous
the adapter reproduces that layout with as_strided over a contiguous backing
allocation, so the candidate's unit-inner-stride guard is exercised on the real
thing rather than on a convenient copy.

Set KDA_AA=1 to run the baseline on both sides. The resulting geomean must be
~1.0; that is the A/A check that the timing slots are not biased.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from baseline.deployed_linear import linear_baseline as _BASELINE  # noqa: E402
from solution.linear_mctlass import linear_candidate as _CANDIDATE  # noqa: E402
from solution.linear_mctlass import supported as _SUPPORTED  # noqa: E402

_AA = os.environ.get("KDA_AA") == "1"

# bf16 tolerance from llm/docs/llm_correctness_contract.md.
_TOLERANCE = {"atol": 7e-2, "rtol": 2e-2}


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name.split(".", 1)[1])


def _make_tensor(meta: dict, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    """Allocate a tensor with the recorded shape, dtype and stride."""
    shape = list(meta["shape"])
    dtype = _dtype(meta["dtype"])
    base = torch.randn(shape, device=device, dtype=dtype, generator=gen)
    stride = meta.get("stride")
    offset = int(meta.get("storage_offset") or 0)
    if stride and list(stride) != list(base.stride()):
        # Reproduce the captured layout exactly, including any storage offset.
        need = offset + sum((s - 1) * st for s, st in zip(shape, stride)) + 1
        backing = torch.randn(need, device=device, dtype=dtype, generator=gen)
        return backing.as_strided(shape, list(stride), offset)
    return base


def make_case(workload: dict, *, device: torch.device, seed: int):
    tensors = workload["tensors"]
    bias = workload["args"][2]
    if bias is not None:
        raise ValueError(
            f"{workload['id']}: captured bias is not None; this task's contract "
            "is the bias-free dense linear and the adapter must not invent one"
        )

    gen = torch.Generator(device=device).manual_seed(seed)
    x = _make_tensor(tensors["arg.0"], device, gen)
    weight = _make_tensor(tensors["arg.1"], device, gen)

    rm = workload.get("result") or tensors["arg.0"]
    out_shape = list(rm["shape"])
    out_dtype = _dtype(rm["dtype"])
    baseline_out = torch.empty(out_shape, device=device, dtype=out_dtype)
    candidate_out = torch.empty(out_shape, device=device, dtype=out_dtype)

    return {
        "inputs": (x, weight),
        "baseline_outputs": (baseline_out,),
        "candidate_outputs": (candidate_out,),
        "tolerance": dict(_TOLERANCE),
    }


def call_baseline(workload: dict, inputs, outputs) -> None:
    x, weight = inputs
    _BASELINE(x, weight, outputs[0])


def call_candidate(workload: dict, inputs, outputs) -> None:
    x, weight = inputs
    out = outputs[0]
    if _AA:
        _BASELINE(x, weight, out)
        return
    if _SUPPORTED(x, weight, out):
        _CANDIDATE(x, weight, out)
    else:
        # Explicit fallback: uncovered shapes keep the deployed baseline.
        _BASELINE(x, weight, out)
