"""Independent golden reference for mHC pre (mhc_pre).

This module intentionally imports no SGLang code and shares no conversion
helper with the candidate. It implements GOLDEN-SPEC.md directly in
FP32 (default) or FP64 (``dtype=torch.float64``) on the requested device.

The fused-norm golden performs the mandatory BF16 round between the weighted
collapse and the RMS statistic:

    y_unorm = sum_j pre_j * residual_j
    y_bf    = bf16_round(y_unorm)
    y       = bf16_round(y_bf * rsqrt(mean(y_bf**2) + norm_eps) * norm_weight)
"""

from __future__ import annotations

import hashlib

import torch

HC = 4
H = 5120
K = HC * H


def _seed_for(case_seed: int, name: str) -> int:
    """Derive an independent generator seed from (case_seed, tensor_name)."""
    digest = hashlib.sha256(f"{case_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def make_inputs(
    M: int,
    case_seed: int,
    *,
    hc: int = HC,
    hidden: int = H,
    hc_scale=(1.0, 1.0, 1.0),
    hc_base_zero: bool = True,
    device="cpu",
):
    """Deterministic inputs for one case (GOLDEN-SPEC value distributions)."""
    k = hc * hidden
    g_res = torch.Generator().manual_seed(_seed_for(case_seed, "residual"))
    g_fn = torch.Generator().manual_seed(_seed_for(case_seed, "fn"))
    g_w = torch.Generator().manual_seed(_seed_for(case_seed, "norm_weight"))

    residual = torch.randn(M, hc, hidden, generator=g_res).to(torch.bfloat16)
    fn = (torch.randn(24, k, generator=g_fn) * 0.02).to(torch.float32)
    norm_weight = (torch.randn(hidden, generator=g_w) * 0.02 + 1.0).to(torch.bfloat16)
    scale = torch.tensor(list(hc_scale), dtype=torch.float32)
    if hc_base_zero:
        base = torch.zeros(24, dtype=torch.float32)
    else:
        g_b = torch.Generator().manual_seed(_seed_for(case_seed, "hc_base"))
        base = torch.randn(24, generator=g_b).to(torch.float32) * 0.5
    return {
        "residual": residual.to(device),
        "fn": fn.to(device),
        "hc_scale": scale.to(device),
        "hc_base": base.to(device),
        "norm_weight": norm_weight.to(device),
    }


def sinkhorn(cm: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    """Exact production order: first row-softmax, first col norm, then pairs."""
    row_max = cm.max(dim=-1, keepdim=True).values
    cm = torch.exp(cm - row_max)
    cm = cm / cm.sum(dim=-1, keepdim=True) + eps
    cm = cm / (cm.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        cm = cm / (cm.sum(dim=-1, keepdim=True) + eps)
        cm = cm / (cm.sum(dim=-2, keepdim=True) + eps)
    return cm


def mhc_pre_reference(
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
    dtype=torch.float32,
):
    """Return (pre, post, comb, layer_input) per GOLDEN-SPEC.

    ``pre`` is returned for diagnostics; the production callable returns only
    (post, comb, layer_input).
    """
    orig_shape = residual.shape
    hc = orig_shape[-2]
    hidden = orig_shape[-1]
    k = hc * hidden
    m = residual.reshape(-1, hc, hidden).shape[0]

    res = residual.reshape(m, hc, hidden).to(dtype)
    x = res.reshape(m, k)
    w = fn.to(dtype)
    sc = hc_scale.to(dtype)
    base = hc_base.to(dtype)

    raw = x @ w.t()
    sq = (x * x).sum(dim=-1)
    rms = torch.rsqrt(sq / k + rms_eps)
    mix = raw * rms.unsqueeze(1)

    pre = torch.sigmoid(mix[:, :hc] * sc[0] + base[:hc]) + hc_pre_eps
    post = (
        torch.sigmoid(mix[:, hc : 2 * hc] * sc[1] + base[hc : 2 * hc])
        * hc_post_mult_value
    )
    cm = mix[:, 2 * hc :].reshape(m, hc, hc) * sc[2] + base[2 * hc :].reshape(1, hc, hc)
    comb = sinkhorn(cm, sinkhorn_repeat, hc_sinkhorn_eps)

    y_unorm = (pre.unsqueeze(-1) * res).sum(dim=1)
    y_bf = y_unorm.to(torch.bfloat16).to(dtype)
    inv = torch.rsqrt((y_bf * y_bf).sum(dim=-1) / hidden + norm_eps)
    y = (y_bf * inv.unsqueeze(1) * norm_weight.to(dtype)).to(torch.bfloat16)

    outer = orig_shape[:-2]
    return (
        pre.view(*outer, hc),
        post.view(*outer, hc),
        comb.view(*outer, hc, hc),
        y.view(*outer, hidden),
    )
