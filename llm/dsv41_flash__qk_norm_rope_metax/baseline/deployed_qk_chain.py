"""Deployed-chain wrappers (the Gate 0 baseline implementation).

Imports the exact kernels the running 0.5.22 service uses on MACA for the
main-model V4.1 path (`q_head_norm=False`, kv cache bf16):

- Q RoPE:      `sglang.kernels.ops.attention.dsv4.fused_rope_inplace`
  (JIT `deepseek_v4/rope.cuh::FusedQKRopeKernel`, warp per (token, head),
  rotates the last 64 dims in place)
- KV norm+RoPE: `...dsv4.compress_old.fused_norm_rope_inplace`
  (JIT `deepseek_v4/fused_norm_rope.cuh`, weighted RMSNorm + RoPE)
- KV paged store: `...dsv4.attn.fused_store_cache` with a bf16 SWA pool
  -> `index_buf_accessor._set_k_bf16_triton`
- Q-lora norm+quant: `sgl_kernel.rmsnorm` then
  `sglang.kernels.ops.quantization.int8_kernel.per_token_quant_int8`

The deployed chain also materialises `kv.contiguous()` because the fused
`wqkv_a` output leaves the KV slice with row stride 1792; that copy is part of
the baseline cost and stays in the timed arm.
"""

from __future__ import annotations

import torch

from eval.cases import EPS, HEAD_DIM, KV_ROW_STRIDE, Q_LORA_RANK, ROPE_DIM


def _imports():
    from sglang.kernels.ops.attention.dsv4 import (
        fused_norm_rope_inplace,
        fused_rope_inplace,
    )
    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    return fused_rope_inplace, fused_norm_rope_inplace, fused_store_cache, KVLayout


def q_rope_chain(case: dict):
    """Deployed Q RoPE (in place on the last 64 dims of `q`)."""
    fused_rope_inplace, _, _, _ = _imports()
    fused_rope_inplace(
        case["q"][..., -ROPE_DIM:],
        None,
        case["cos_sin_complex"],
        case["positions"].long(),
    )
    return case["q"]


def kv_chain(case: dict):
    """Deployed KV copy + weighted norm/RoPE + paged bf16 store."""
    _, fused_norm_rope_inplace, fused_store_cache, KVLayout = _imports()
    kv_c = case["kv"].contiguous()
    fused_norm_rope_inplace(
        kv_c,
        case["kv_weight"],
        EPS,
        case["cos_sin_complex"],
        case["positions"].long().contiguous(),
    )
    fused_store_cache(
        input=kv_c,
        cache=case["swa_cache"],
        indices=case["swa_loc"],
        page_size=case["page_size"],
        type="flashmla",
        layout=KVLayout.V4,
    )
    return kv_c


def qk_rope_chain(case: dict):
    """Deployed per-layer Q RoPE and KV chain (both streams, sequentially)."""
    q = q_rope_chain(case)
    kv_c = kv_chain(case)
    return q, kv_c


def qlora_chain(case: dict):
    """Deployed Q-lora RMSNorm -> per-token int8 quant pair."""
    from sgl_kernel import rmsnorm
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    y = rmsnorm(case["q_lora"], case["q_lora_weight"], EPS)
    xq, scale = per_token_quant_int8(y)
    return y, xq, scale


def self_check() -> dict:
    """Report which deployed symbols resolved (ENV failures are recorded)."""
    info = {"imports": {}, "ok": True}
    try:
        _imports()
        info["imports"]["dsv4_fused_rope"] = "ok"
    except Exception as exc:  # noqa: BLE001 - evidence, not control flow
        info["imports"]["dsv4_fused_rope"] = f"{type(exc).__name__}: {exc}"
        info["ok"] = False
    try:
        from sgl_kernel import rmsnorm  # noqa: F401
        from sglang.kernels.ops.quantization.int8_kernel import (  # noqa: F401
            per_token_quant_int8,
        )
        info["imports"]["sgl_kernel_rmsnorm_quant"] = "ok"
    except Exception as exc:  # noqa: BLE001
        info["imports"]["sgl_kernel_rmsnorm_quant"] = f"{type(exc).__name__}: {exc}"
        info["ok"] = False
    info["constants"] = {
        "head_dim": HEAD_DIM,
        "q_lora_rank": Q_LORA_RANK,
        "kv_row_stride": KV_ROW_STRIDE,
        "eps": EPS,
    }
    return info


def warmup() -> None:
    """First-call JIT compilation is not part of any timed window."""
    from eval import cases

    for m in (1, 15):
        c = cases.build_case(m)
        qk_rope_chain(c)
        qlora_chain(c)
    torch.cuda.synchronize()
