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

Pool capacity is bounded by a 2 GiB-per-side budget (no artificial slot floor
that could exceed it). Large-M rows calibrate to small inner counts, small-M
rows have tiny slots; the correctness probe asserts capacity covers the
recorded calibrated inner count on every production row. prepare() raises if
asked for more slots than capacity -- a harness bug, never silent reuse.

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

from baseline.deployed_fused_add_rmsnorm import (  # noqa: E402
    assert_loaded_binary, assert_versions,
    fused_add_rmsnorm_baseline as _BASELINE, loaded_binary_path,
)
from solution.fused_add_rmsnorm_mctriton import (  # noqa: E402
    candidate_metadata,
    fused_add_rmsnorm_candidate as _CANDIDATE,
    supported as _SUPPORTED,
)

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
    # Stay inside the per-side budget: no artificial minimum that could exceed
    # it for large-M rows. Calibration starts at 1 and doubles, so a capacity of
    # at least the calibrated inner count is checked by the harness/probe.
    cap = min(_POOL_MAX_SLOTS, max(1, _POOL_BUDGET_BYTES // slot_bytes))
    pools = {}
    for side in ("baseline", "candidate"):
        px = torch.empty(cap, M, N, device=device, dtype=_dtype(xm["dtype"]))
        pr = torch.empty(cap, M, N, device=device, dtype=_dtype(rm["dtype"]))
        pools[side] = {"x": px, "r": pr, "cap": cap, "cursor": 0, "prepared": 0,
                       "vx": [], "vr": [], "route": None, "call": None}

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
    Same seed and same generation order on both sides => identical slot values.

    Route labeling also happens here, outside the timed region: the frozen
    workload's support decision is a property of the shape/dtype/alignment
    class, which is identical for every slot. The timed call itself is the
    configured public entry on the candidate side (both route labels), so its
    guarded dispatch is part of the measured per-call cost."""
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
    if side == "candidate":
        if _AA:
            p["route"], p["call"] = "baseline-aa", _BASELINE
        elif _SUPPORTED(p["vx"][0], p["vr"][0], inputs["w"], inputs["eps"]):
            # Time the CONFIGURED public entry, including its guarded dispatch
            # (the first call of a contract class runs the full guard; repeat
            # calls pay a cheap key build + dict lookup).
            p["route"], p["call"] = "mctriton", _CANDIDATE
        else:
            # Unsupported rows go through the same PUBLIC entry, which must
            # perform the guard and call the deployed baseline itself.
            p["route"], p["call"] = "baseline-fallback", _CANDIDATE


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


def call_candidate(workload: dict, inputs, outputs) -> None:
    x, r = _next_state(inputs, "candidate")
    # Route was resolved in prepare_* (outside the timed region) so both sides
    # are timed through one bound callable with no per-call support guard.
    inputs["pools"]["candidate"]["call"](x, r, inputs["w"], inputs["eps"])


def candidate_route(inputs: dict) -> str:
    """Route selected for the candidate side (provenance / dispatch table)."""
    return inputs["pools"]["candidate"]["route"]
