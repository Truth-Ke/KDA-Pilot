"""Deployed env-off mhc_pre callable as the KDA ABBA baseline.

Same callable the model runs in production (``mcoplib.mhc.mhc_pre`` ->
DeepGEMM tf32_hc_prenorm_gemm + ``mhc_pre_big_fuse_ext_kernel``), called in
the plain contract (no ``pre_mix_*``) so both arms in the ABBA duel receive
the identical argument list.  Production uses the delayed-pre contract; the
delayed/plain gap and the production per-call times are measured separately
in ``docs/gate0.md`` (the delayed call carries 4 extra floats/token of
pre-mix state, so the plain contract is the correct same-contract base for a
plain candidate).

This module only substitutes the speed baseline.  The correctness reference,
tolerances, A/A threshold and window floor are unchanged.
"""

from __future__ import annotations

import os
import sys

import torch

from eval.deployed import available, describe as _describe_deployed, mhc_pre_plain

BASELINE_CLASS = "deployed-mcoplib-plain"


def run(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int | None = None,
    n_splits_pre: int | None = None,
    *,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
):
    # mcoplib selects its own split count; the n_splits kwargs exist only to
    # keep the call contract shared with the candidate harness.
    del n_splits, n_splits_pre
    return mhc_pre_plain(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )


def describe() -> dict:
    return {
        "class": BASELINE_CLASS,
        "source_kind": "deployed-mcoplib",
        **_describe_deployed(),
        "contract": "plain (no pre_mix_in/pre_mix_out); production delayed contract measured separately",
    }
