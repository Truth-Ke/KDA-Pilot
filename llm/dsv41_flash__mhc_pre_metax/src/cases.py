"""Deterministic inputs and call contract for the fused mHC ``mhc_pre`` task.

The candidate receives the production argument list:

    residual        [M, 4, 5120] bf16 contiguous   (four residual streams)
    fn              [24, 20480]  fp32 contiguous   (projection weights)
    hc_scale        [3]          fp32
    hc_base         [24]         fp32
    norm_weight     [5120]       bf16
    rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
    norm_eps

and returns ``(post, comb, y)``:

    post [M, 4] (the deployed callable returns a trailing singleton),
    comb [M, 4, 4], y [M, 5120] bf16.

The independent FP32 golden lives in ``src/reference.py`` and shares no
helper with any device path.
"""

from __future__ import annotations

import torch

from src import reference as R

HC = 4
H = 5120
K = HC * H

RMS_EPS = 1e-6
PRE_EPS = 1e-6
SINKHORN_EPS = 1e-6
POST_MULT = 1.0
SINKHORN_REPEAT = 20
NORM_EPS = 1e-6

CASES = (
    {"name": "main", "M": 10, "seed": 101, "weight": 1.0, "role": "observed"},
    {"name": "guard_m1", "M": 1, "seed": 102, "weight": 0.0, "role": "guard"},
    {"name": "guard_m128", "M": 128, "seed": 103, "weight": 0.0, "role": "guard"},
    {
        "name": "prefill_m4096",
        "M": 4096,
        "seed": 104,
        "weight": 0.25,
        "role": "observed_prefill",
    },
)

ORDER = tuple(c["name"] for c in CASES)
BY_NAME = {c["name"]: c for c in CASES}

# Per-output frozen gates.  post/comb are FP32 Sinkhorn/projection outputs;
# y is bf16 and tolerates bf16-rounding noise.
TOLERANCES = {
    "post": {"atol": 1e-5, "rtol": 1e-5},
    "comb": {"atol": 1e-5, "rtol": 1e-5},
    "y": {"atol": 1e-2, "rtol": 1e-2},
}


def make_inputs(case: dict) -> dict:
    """CPU tensors for one case (moved to the device by ``to_device``)."""
    inp = R.make_inputs(
        int(case["M"]),
        int(case["seed"]),
        hc=int(case.get("HC", HC)),
        hidden=int(case.get("H", H)),
        hc_scale=case.get("hc_scale", (1.0, 1.0, 1.0)),
        hc_base_zero=case.get("hc_base_zero", True),
        device="cpu",
    )
    inp["rms_eps"] = float(case.get("rms_eps", RMS_EPS))
    inp["hc_pre_eps"] = float(case.get("hc_pre_eps", PRE_EPS))
    inp["hc_sinkhorn_eps"] = float(case.get("hc_sinkhorn_eps", SINKHORN_EPS))
    inp["hc_post_mult_value"] = float(case.get("hc_post_mult_value", POST_MULT))
    inp["sinkhorn_repeat"] = int(case.get("sinkhorn_repeat", SINKHORN_REPEAT))
    inp["norm_eps"] = float(case.get("norm_eps", NORM_EPS))
    return inp


def to_device(inp: dict, device: torch.device) -> dict:
    out = {}
    for key, value in inp.items():
        if torch.is_tensor(value):
            out[key] = value.to(device=device, non_blocking=False).contiguous()
        else:
            out[key] = value
    return out


def call(fn, g: dict):
    """Production call shape: no n_splits override."""
    return fn(
        g["residual"],
        g["fn"],
        g["hc_scale"],
        g["hc_base"],
        g["rms_eps"],
        g["hc_pre_eps"],
        g["hc_sinkhorn_eps"],
        g["hc_post_mult_value"],
        g["sinkhorn_repeat"],
        norm_weight=g["norm_weight"],
        norm_eps=g["norm_eps"],
    )


OUTPUT_NAMES = ("post", "comb", "y")


def reference(inp: dict):
    """Independent FP32 golden; returns (post, comb, y), dropping `pre`."""
    _, post, comb, y = R.mhc_pre_reference(
        inp["residual"].detach().cpu(),
        inp["fn"].detach().cpu(),
        inp["hc_scale"].detach().cpu(),
        inp["hc_base"].detach().cpu(),
        float(inp["rms_eps"]),
        float(inp["hc_pre_eps"]),
        float(inp["hc_sinkhorn_eps"]),
        float(inp["hc_post_mult_value"]),
        int(inp["sinkhorn_repeat"]),
        norm_weight=inp["norm_weight"].detach().cpu(),
        norm_eps=float(inp["norm_eps"]),
        dtype=torch.float32,
    )
    return (post, comb, y)


def negatives(cand_mod, g: dict, got) -> dict:
    """A perturbed ``fn`` must change every output beyond a bit comparison."""
    bad_g = dict(g)
    bad_g["fn"] = (g["fn"] + 0.01).contiguous()
    bad = call(cand_mod.run, bad_g)
    changed = {
        name: bool(not torch.equal(a.detach(), b.detach()))
        for name, a, b in zip(OUTPUT_NAMES, got, bad)
    }
    return {"fn_perturb_changes_all_outputs": all(changed.values())}


def invariants(cand_mod, g: dict, got) -> dict:
    again = call(cand_mod.run, g)
    return {
        "repeat_bit_equal": all(
            bool(torch.equal(a.detach(), b.detach()))
            for a, b in zip(got, again)
        )
    }


def case_list(names=None):
    names = names or ORDER
    return [BY_NAME[n] for n in names]
