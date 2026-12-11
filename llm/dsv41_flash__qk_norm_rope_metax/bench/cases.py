"""Workloads and input builders for the QK norm+RoPE task.

Shapes come from the deployed model config
(`/mx-data/models/DeepSeek-V4.1-Flash-W4A8-PerChannel/config.json`):
hidden 5120, 40 layers, 64 q heads (TP8 -> 8 local), head_dim 512,
qk_rope_head_dim 64, q_lora_rank 1280, rms_norm_eps 1e-20, kv cache bf16.
The fused `wqkv_a` projection makes `kv` a strided slice with row stride
1280+512=1792, which the deployed chain copies before the in-place norm+RoPE.
"""

from __future__ import annotations

import os

import torch

HEAD_DIM = 512
ROPE_DIM = 64
NUM_HEADS = 8          # 64 heads / TP8
Q_LORA_RANK = 1280
KV_ROW_STRIDE = Q_LORA_RANK + HEAD_DIM  # fused wqkv_a row: 1792
EPS = 1e-20
PAGE_SIZE = int(os.environ.get("QK_PAGE_SIZE", "128"))
MAX_POS = 4096
NUM_PAGES = 64

# Graph decode buckets (report §11.1 Gate 2), DSpark verify M = 4*bs, and
# the chunked-prefill chunk sizes (16384 chunk plus smaller chunks/remainders).
# 8368 is the real GSP first-prefill chunk measured in the Gate 3 window
# (7782-token system prompt + question tokenizes to 8368, not 8192). The
# 2464/3336/6505/7337 shapes are representative server-side prefill chunks
# from the same window (range-guard coverage evidence, policy §12).
DECODE_M = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15)
VERIFY_M = tuple(4 * bs for bs in range(1, 16))
PREFILL_M = (1024, 2464, 3336, 4096, 6505, 7337, 8192, 8368, 16384)
ALL_M = tuple(sorted(set(DECODE_M) | set(VERIFY_M) | set(PREFILL_M)))

FLOAT_CASES = ("qkrope", "qlora")


def make_cos_sin(max_pos: int = MAX_POS, theta: float = 10000.0, device=None):
    """[max_pos, 32] complex64 table, the model's `freqs_cis` layout.

    Values use the plain theta schedule; the kernel sees the same interleaved
    real view regardless of the YaRN factors baked into the deployed table.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, ROPE_DIM, 2, device=device).float()
                                / ROPE_DIM))
    t = torch.arange(max_pos, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.polar(torch.ones_like(freqs), freqs)


def build_case(m: int, device="cuda", seed: int = 0, page_size: int = PAGE_SIZE):
    """Inputs for one per-layer chain at token count `m`."""
    g = torch.Generator(device="cpu").manual_seed(seed + 131 * m)
    def bf16(*shape, scale=1.0):
        t = torch.randn(*shape, generator=g, dtype=torch.float32) * scale
        return t.to(torch.bfloat16).to(device)

    q = bf16(m, NUM_HEADS, HEAD_DIM, scale=0.5)
    kv_src = bf16(m, KV_ROW_STRIDE, scale=0.5)
    kv = kv_src[:, Q_LORA_RANK:]
    kv_weight = (1.0 + 0.25 * torch.randn(HEAD_DIM, generator=g)).to(torch.bfloat16).to(device)
    q_lora = bf16(m, Q_LORA_RANK, scale=0.5)
    q_lora_weight = (1.0 + 0.25 * torch.randn(Q_LORA_RANK, generator=g)).to(torch.bfloat16).to(device)
    cos_sin_complex = make_cos_sin(device=device)
    cos_sin = torch.view_as_real(cos_sin_complex).flatten(-2).contiguous()
    positions = torch.randint(0, MAX_POS - 8, (m,), generator=g, dtype=torch.int64).to(device)
    num_pages = max(NUM_PAGES, (m + page_size - 1) // page_size)
    swa_cache = torch.zeros(num_pages, page_size * HEAD_DIM, dtype=torch.bfloat16, device=device)
    # Unique slots; a couple of negative locations exercise the skip-store rule.
    swa_loc = torch.randperm(num_pages * page_size, generator=g)[:m].to(device).to(torch.int64)
    if m >= 4:
        swa_loc[-1] = -1
        swa_loc[-2] = -1
    return {
        "name": f"m{m}",
        "m": m,
        "q": q,
        "kv": kv,
        "kv_src": kv_src,
        "kv_weight": kv_weight,
        "q_lora": q_lora,
        "q_lora_weight": q_lora_weight,
        "cos_sin": cos_sin,
        "cos_sin_complex": cos_sin_complex,
        "positions": positions,
        "swa_cache": swa_cache,
        "swa_loc": swa_loc,
        "page_size": page_size,
    }


def fresh_case(case: dict) -> dict:
    """Return a deep copy so a validation call cannot perturb the source case."""
    out = {}
    for k, v in case.items():
        out[k] = v.clone() if torch.is_tensor(v) else v
    return out
