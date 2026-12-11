"""Deployed 0.5.22 baseline: ``sglang.kernels.ops.layernorm.mhc.mhc_pre``.

With ``norm_weight``/``norm_eps`` supplied, 0.5.22 takes the TileLang big-fuse
path: the projection + row sum-of-squares is the DeepGEMM TF32 prenorm GEMM
(``MacaHcPrenormGemm``, reached through
``SGLANG_OPT_DEEPGEMM_HC_PRENORM``), and ``mhc_pre_big_fuse_with_norm_tilelang``
does stats/Sinkhorn/collapse/RMSNorm.

``SGLANG_ENABLE_JIT_DEEPGEMM=1`` is required for ``_use_deep_gemm_hc_prenorm()``
to resolve true; without it 0.5.22 falls back to the split-k TileLang kernel,
which does not implement hc_hidden_size=20480.  The flag is a prerequisite of
the documented baseline, not a tuning knob.

The environment is set before the SGLang import so ``envs`` and the DeepGEMM
configurer observe it.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("SGLANG_OPT_USE_TILELANG_MHC_PRE", "1")
os.environ.setdefault("SGLANG_OPT_DEEPGEMM_HC_PRENORM", "1")
os.environ.setdefault("SGLANG_ENABLE_JIT_DEEPGEMM", "1")
os.environ.setdefault("SGLANG_DSV4_MHC_PREWARM", "0")

import torch  # noqa: E402

from sglang.kernels.ops.layernorm.mhc import mhc_pre  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

# 0.5.22's mhc_pre calls
#   use_symmetric_memory(get_parallel().tp_group, disabled=not is_allocation_symmetric())
# to allocate layer_input. A standalone harness has no distributed rank bundle,
# so the lookup raises before the math runs. Publish a single-rank stub once,
# before timing: in this process symmetric memory is not initialised
# (is_symmetric_memory_enabled() is False), so use_symmetric_memory is disabled
# regardless of the group and the stub only satisfies the context lookup.
get_parallel().override_permanently(
    tp_size=1, tp_group=SimpleNamespace(world_size=1)
)

HC = 4
H = 5120
# KDA class.  The source is the deployed 0.5.22 callable, but it fails the
# independent FP32 golden on post/comb at the frozen 1e-5 gate (the TF32
# prenorm projection differs from the FP32 reference), so the comparison is
# labeled library-baseline and the failure is recorded in correctness.json
# (`baseline_golden_pass=false`); it is not hidden.
BASELINE_CLASS = "library-baseline"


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
    kwargs = {}
    if norm_weight is not None:
        kwargs["norm_weight"] = norm_weight
        kwargs["norm_eps"] = norm_eps
    if n_splits is not None:
        kwargs["n_splits"] = n_splits
    if n_splits_pre is not None:
        kwargs["n_splits_pre"] = n_splits_pre
    return mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        **kwargs,
    )


def describe() -> dict:
    module = sys.modules[mhc_pre.__module__]
    return {
        "class": BASELINE_CLASS,
        "source_kind": "deployed-sglang-0.5.22",
        "callable": "sglang.kernels.ops.layernorm.mhc.mhc_pre (norm_weight path)",
        "module_file": getattr(module, "__file__", None),
        "kernel_launches_per_call": 2,
        "baseline_golden_note": (
            "Fails the independent FP32 golden on post/comb at the frozen "
            "atol=rtol=1e-5 gate (TF32 prenorm projection); y passes. Recorded "
            "as baseline_golden_pass=false in correctness.json."
        ),
        "env": {
            "SGLANG_OPT_USE_TILELANG_MHC_PRE": os.environ.get(
                "SGLANG_OPT_USE_TILELANG_MHC_PRE"
            ),
            "SGLANG_OPT_DEEPGEMM_HC_PRENORM": os.environ.get(
                "SGLANG_OPT_DEEPGEMM_HC_PRENORM"
            ),
            "SGLANG_ENABLE_JIT_DEEPGEMM": os.environ.get(
                "SGLANG_ENABLE_JIT_DEEPGEMM"
            ),
        },
    }
