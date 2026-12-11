"""Independent fp32 reference for the deployed DSV4.1 Q-RoPE + KV norm/RoPE.

Clauses frozen from the deployed kernels on this host
(`kernels/jit/csrc/deepseek_v4/rope.cuh` and `fused_norm_rope.cuh`) and from
the V4.1 config (`q_head_norm=False`, so the Q path is RoPE only):

- Q: GPT-J interleaved RoPE on the last 64 dims, in place
  (a, b) = (y[448+2j], y[449+2j]); out_a = a*cos - b*sin, out_b = a*sin + b*cos.
- KV: RMSNorm over head_dim 512 in fp32 from bf16 inputs, weighted inside the
  same fp32 expression and **rounded to bf16 before RoPE**; then the same
  interleaved rotation, fp32 rotate then bf16.
- The paged bf16 store maps loc -> (loc//page_size, (loc%page_size)*512) and
  skips negative locations.

This module never imports the candidate and shares no conversion helper.
"""

from __future__ import annotations

import torch

HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA_RANK = 1280


def rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    nf = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * nf
    if weight is not None:
        y = y * weight.to(torch.float32)
    return y.to(torch.bfloat16)


def rope_interleaved(y: torch.Tensor, cos_sin: torch.Tensor,
                     positions: torch.Tensor) -> torch.Tensor:
    """`y` [..., 512] bf16; `cos_sin` [max_pos, 64] fp32 interleaved."""
    yf = y.to(torch.float32)
    cs = cos_sin[positions.long()].to(torch.float32)  # [..., 64]
    while cs.dim() < yf.dim():
        cs = cs.unsqueeze(-2)  # [M,64] -> [M,1,64] for per-head rows
    cos = cs[..., 0::2]
    sin = cs[..., 1::2]
    a = yf[..., -ROPE_DIM::2]
    b = yf[..., -ROPE_DIM + 1::2]
    out_a = a * cos - b * sin
    out_b = a * sin + b * cos
    out = torch.stack((out_a, out_b), dim=-1).flatten(-2)
    y2 = y.clone()
    y2[..., -ROPE_DIM:] = out.to(torch.bfloat16)
    return y2


def q_rope_only(q: torch.Tensor, cos_sin: torch.Tensor,
                positions: torch.Tensor) -> torch.Tensor:
    return rope_interleaved(q, cos_sin, positions)


def kv_norm_rope(kv: torch.Tensor, weight: torch.Tensor, eps: float,
                 cos_sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    y = rmsnorm_bf16(kv, weight, eps)
    return rope_interleaved(y, cos_sin, positions)


def store_bf16(cache: torch.Tensor, loc: torch.Tensor, rows: torch.Tensor,
               page_size: int) -> torch.Tensor:
    """Paged bf16 scatter with the deployed negative-location skip rule."""
    out = cache.clone()
    flat = rows.reshape(rows.shape[0], HEAD_DIM)
    loc_l = loc.tolist()
    for i, l in enumerate(loc_l):
        if l < 0:
            continue
        page, off = divmod(int(l), page_size)
        out[page, off * HEAD_DIM:(off + 1) * HEAD_DIM] = flat[i]
    return out


def qk_rope_reference(case: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full deployed-math reference for one layer. Returns (q, kv, cache)."""
    q = q_rope_only(case["q"], case["cos_sin"], case["positions"])
    kv = kv_norm_rope(case["kv"], case["kv_weight"], 1e-20,
                      case["cos_sin"], case["positions"])
    cache = store_bf16(case["swa_cache"], case["swa_loc"], kv, case["page_size"])
    return q, kv, cache


def qlora_reference(case: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm(bf16 out) + per-token int8 quant, deployed clauses."""
    y = rmsnorm_bf16(case["q_lora"], case["q_lora_weight"], 1e-20)
    yf = y.to(torch.float32)
    absmax = torch.clamp(yf.abs().amax(dim=-1), min=1e-10)
    scale = absmax / 127.0
    # libdevice.round is half-away-from-zero (not torch.round's half-to-even).
    mag = torch.floor((yf * (127.0 / absmax[:, None])).abs() + 0.5)
    xq = (torch.sign(yf) * mag).clamp(-128, 127).to(torch.int8)
    return y, xq, scale
