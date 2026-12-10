"""Adapter binding the frozen MetaX workloads to baseline and candidate.

Consumes the captured-row schema produced by
llm/scripts/build_metax_workloads.py for the IN-PLACE fused-add contract:
args[0] = x (input), args[1] = residual, args[2] = weight, args[3] = eps.
``result`` is null in the capture: the outputs ARE the two mutated buffers.
Shapes, dtypes and strides come from the record, never from a hardcoded guess.

IN-PLACE TIMING DISCIPLINE (metax_kernel_optimization_rules.md §8):
every timed call gets its OWN fresh initial state, prepared OUTSIDE the timed
region on BOTH sides. Repeatedly accumulating into one residual buffer would
change the workload (and overflow bf16 after enough calls).

Implementation: per-side state pools. make_case allocates a pool of K slots
(x and residual, one slot per call). The optional harness hooks
prepare_baseline/prepare_candidate(workload, inputs, n) fill n slots with
i.i.d. randn state and pre-build the slot views BEFORE the event/wall window
opens; call_baseline/call_candidate then consume slot cursor++ with zero
copying inside the timed region. Both sides generate from the same trial seed
in the same order, so slot i holds IDENTICAL initial state on both sides.
The benchmark's outputs lists are views of slot 0 -- the buffers the first
(untimed) correctness call actually mutates.

Pool capacity is bounded by a 2 GiB-per-side budget: large-M rows calibrate to
small inner counts (they are memory-bound), small-M rows have tiny slots, so
capacity always exceeds the calibrated inner-iteration count. prepare() raises
if asked for more slots than capacity -- a harness bug, never silent reuse.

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

from baseline.deployed_fused_add_rmsnorm import fused_add_rmsnorm_baseline as _BASELINE  # noqa: E402
from solution.fused_add_rmsnorm_mctriton import fused_add_rmsnorm_candidate as _CANDIDATE  # noqa: E402
from solution.fused_add_rmsnorm_mctriton import supported as _SUPPORTED  # noqa: E402

_AA = os.environ.get("KDA_AA") == "1"

# bf16 tolerance from llm/docs/llm_correctness_contract.md.
_TOLERANCE = {"atol": 7e-2, "rtol": 2e-2}

_POOL_BUDGET_BYTES = 2 << 30  # per side
_POOL_MAX_SLOTS = 4096        # matches benchmark --inner-iterations-max default


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name.split(".", 1)[1])


def make_case(workload: dict, *, device: torch.device, seed: int):
    tensors = workload["tensors"]
    xm, rm, wm = tensors["arg.0"], tensors["arg.1"], tensors["arg.2"]
    eps = float(workload["args"][3])
    if workload.get("result") is not None:
        raise ValueError("fused_add_rmsnorm capture must have result=null (in-place)")
    for meta in (xm, rm, wm):
        if not meta["is_contiguous"]:
            raise ValueError(f"frozen grid is contiguous; got {meta}")

    M, N = xm["shape"]
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn(wm["shape"], device=device, dtype=_dtype(wm["dtype"]), generator=gen)

    slot_bytes = 2 * M * N * 2  # x + residual, bf16
    cap = min(_POOL_MAX_SLOTS, max(32, _POOL_BUDGET_BYTES // slot_bytes))
    pools = {}
    for side in ("baseline", "candidate"):
        px = torch.empty(cap, M, N, device=device, dtype=_dtype(xm["dtype"]))
        pr = torch.empty(cap, M, N, device=device, dtype=_dtype(rm["dtype"]))
        pools[side] = {"x": px, "r": pr, "cap": cap, "cursor": 0, "prepared": 0,
                       "vx": [], "vr": []}

    inputs = {"pools": pools, "w": w, "eps": eps, "seed": seed, "device": device}
    # Outputs are views of slot 0: the buffers the correctness call mutates.
    baseline_outputs = [pools["baseline"]["x"][0], pools["baseline"]["r"][0]]
    candidate_outputs = [pools["candidate"]["x"][0], pools["candidate"]["r"][0]]
    return {
        "inputs": inputs,
        "baseline_outputs": baseline_outputs,
        "candidate_outputs": candidate_outputs,
        "tolerance": dict(_TOLERANCE),
    }


def _prepare(inputs: dict, side: str, n: int) -> None:
    """Fill n fresh i.i.d. states + pre-build slot views. OUTSIDE timed region.
    Same seed and same generation order on both sides => identical slot values."""
    p = inputs["pools"][side]
    if n > p["cap"]:
        raise RuntimeError(
            f"state pool exhausted: need {n} slots, capacity {p['cap']}; "
            "lower --inner-iterations-max or raise the pool budget")
    gen = torch.Generator(device=inputs["device"]).manual_seed(inputs["seed"])
    p["x"][:n].normal_(0.0, 1.0, generator=gen)
    p["r"][:n].normal_(0.0, 1.0, generator=gen)
    p["vx"] = [p["x"][i] for i in range(n)]
    p["vr"] = [p["r"][i] for i in range(n)]
    p["cursor"] = 0
    p["prepared"] = n


def prepare_baseline(workload: dict, inputs: dict, n: int) -> None:
    _prepare(inputs, "baseline", n)


def prepare_candidate(workload: dict, inputs: dict, n: int) -> None:
    _prepare(inputs, "candidate", n)


def _next_state(inputs: dict, side: str):
    p = inputs["pools"][side]
    i = p["cursor"]
    if i >= p["prepared"]:
        raise RuntimeError(
            "call without prepared fresh state: the harness must call "
            "prepare_* before every window of calls (in-place contract)")
    p["cursor"] = i + 1
    return p["vx"][i], p["vr"][i]


def call_baseline(workload: dict, inputs, outputs) -> None:
    x, r = _next_state(inputs, "baseline")
    _BASELINE(x, r, inputs["w"], inputs["eps"])


def candidate_route(inputs, outputs) -> str:
    """Describe the route outside timing. All slots share the same layout."""
    if _AA:
        return "baseline_aa"
    x, r = outputs
    return "mctriton" if _SUPPORTED(x, r, inputs["w"]) else "baseline_fallback"


def call_candidate(workload: dict, inputs, outputs) -> None:
    x, r = _next_state(inputs, "candidate")
    w, eps = inputs["w"], inputs["eps"]
    if _AA:
        _BASELINE(x, r, w, eps)
        return
    if _SUPPORTED(x, r, w):
        _CANDIDATE(x, r, w, eps)
    else:
        # Explicit fallback: uncovered shapes keep the deployed baseline.
        _BASELINE(x, r, w, eps)
