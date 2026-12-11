"""Deployed env-off mhc_pre path (mcoplib), identified 2026-12-10.

Production call chain (V4.1, ``MX_ENABLE_FUSE_MHC_PRE=1``,
``SGLANG_OPT_DEEPGEMM_HC_PRENORM=1``, quant_mode="none"):

    sglang/srt/models/deepseek_v4_mhc.py::_maca_fused_pre
      -> mcoplib.mhc.mhc_pre(..., pre_mix_in=previous_pre,
                             pre_mix_out=next_pre, hc_post_mult_value=2.0)
           -> deep_gemm.tf32_hc_prenorm_gemm (n_splits=16, TF32, mctlassEx
              "MacaHcPrenormGemm")
           -> mcoplib.op.mhc_pre_big_fuse_out
              (trace: mhc_pre_big_fuse_ext_kernel<1024, 1, 5120, true, true,
               0, true, false, -1, false, false, false, 0>)

The production call uses the delayed-pre contract.  The same callable with no
``pre_mix_*`` arguments is the plain (current-pre) contract.  Both are wrapped
here so a plain-mode candidate can be compared kernel-vs-kernel on the same
contract and against the production delayed call.
"""

from __future__ import annotations

import os
import sys

import torch

MC_OPLIB_VERSION: str | None = None
_IMPORT_ERROR: str | None = None

try:
    import mcoplib  # noqa: F401

    from mcoplib import mhc as _mhc

    MC_OPLIB_VERSION = getattr(mcoplib, "__version__", None)
except Exception as exc:  # pragma: no cover - recorded by the harness
    _mhc = None
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def available() -> bool:
    return _mhc is not None


def _require():
    if _mhc is None:
        raise RuntimeError(
            "mcoplib.mhc unavailable on this host: " + str(_IMPORT_ERROR)
        )


def _common_kwargs(norm_weight, norm_eps):
    kw = {}
    if norm_weight is not None:
        kw["norm_weight"] = norm_weight
        kw["norm_eps"] = norm_eps
    return kw


def mhc_pre_delayed(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    *,
    norm_weight,
    norm_eps,
    pre_mix_in,
    pre_mix_out,
    quant_mode="none",
):
    """Production delayed-pre contract (pre_mix_in consumed, pre_mix_out saved)."""
    _require()
    return _mhc.mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        **_common_kwargs(norm_weight, norm_eps),
        pre_mix_in=pre_mix_in,
        pre_mix_out=pre_mix_out,
        quant_mode=quant_mode,
    )


def mhc_pre_plain(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    *,
    norm_weight,
    norm_eps,
    quant_mode="none",
):
    """Plain (non-delayed) contract: current-residual pre, no pre_mix state."""
    _require()
    return _mhc.mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        **_common_kwargs(norm_weight, norm_eps),
        quant_mode=quant_mode,
    )


def describe() -> dict:
    module = getattr(_mhc, "__file__", None)
    return {
        "callable": "mcoplib.mhc.mhc_pre (env-off deployed path)",
        "module_file": module,
        "mcoplib_version": MC_OPLIB_VERSION,
        "import_error": _IMPORT_ERROR,
        "launch_chain": [
            "deep_gemm.tf32_hc_prenorm_gemm (n_splits=16, TF32, mctlassEx "
            "MacaHcPrenormGemm)",
            "mcoplib.op.mhc_pre_big_fuse_out (mhc_pre_big_fuse_ext_kernel)",
        ],
        "production_call": {
            "site": "sglang/srt/models/deepseek_v4_mhc.py::_maca_fused_pre",
            "env": {
                "MX_ENABLE_FUSE_MHC_PRE": os.environ.get(
                    "MX_ENABLE_FUSE_MHC_PRE"
                ),
                "SGLANG_OPT_DEEPGEMM_HC_PRENORM": os.environ.get(
                    "SGLANG_OPT_DEEPGEMM_HC_PRENORM"
                ),
            },
            "contract": "delayed-pre: pre_mix_in/out supplied, "
            "hc_post_mult_value=2.0, quant_mode=none",
        },
    }
