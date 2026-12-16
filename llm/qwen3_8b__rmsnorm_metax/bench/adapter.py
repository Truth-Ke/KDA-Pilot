"""Adapter binding the frozen MetaX workloads to baseline and candidate.

Consumes the captured-row schema produced by
llm/scripts/build_metax_workloads.py: args[0] = x, args[1] = weight,
args[2] = eps. Shapes, dtypes and strides come from the record, never from a
hardcoded guess.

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

from baseline.deployed_rmsnorm import rmsnorm_baseline as _BASELINE  # noqa: E402
from solution.rmsnorm_mctriton import rmsnorm_candidate as _CANDIDATE  # noqa: E402

_AA = os.environ.get("KDA_AA") == "1"

# bf16 tolerance from llm/docs/llm_correctness_contract.md.
_TOLERANCE = {"atol": 7e-2, "rtol": 2e-2}


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name.split(".", 1)[1])


def make_case(workload: dict, *, device: torch.device, seed: int):
    tensors = workload["tensors"]
    xm, wm = tensors["arg.0"], tensors["arg.1"]
    eps = float(workload["args"][2])

    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(xm["shape"], device=device, dtype=_dtype(xm["dtype"]), generator=gen)
    w = torch.randn(wm["shape"], device=device, dtype=_dtype(wm["dtype"]), generator=gen)

    rm = workload.get("result") or xm
    out_shape = rm["shape"]
    baseline_out = torch.empty(out_shape, device=device, dtype=_dtype(rm["dtype"]))
    candidate_out = torch.empty(out_shape, device=device, dtype=_dtype(rm["dtype"]))

    inputs = (x, w, eps)
    return {
        "inputs": inputs,
        "baseline_outputs": (baseline_out,),
        "candidate_outputs": (candidate_out,),
        "tolerance": dict(_TOLERANCE),
    }


def call_baseline(workload: dict, inputs, outputs) -> None:
    x, w, eps = inputs
    _BASELINE(x, w, eps, outputs[0])


def call_candidate(workload: dict, inputs, outputs) -> None:
    x, w, eps = inputs
    out = outputs[0]
    if _AA:
        _BASELINE(x, w, eps, out)
        return
    # The candidate owns its dispatch: it accelerates the captured contract and
    # falls back to the deployed baseline for anything uncovered. Both sides of
    # the benchmark therefore carry exactly one local adapter frame.
    _CANDIDATE(x, w, eps, out)
