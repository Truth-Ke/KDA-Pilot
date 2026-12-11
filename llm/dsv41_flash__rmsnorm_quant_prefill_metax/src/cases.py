"""Case matrix and exact reference for the fused RMSNorm+INT8 quant operator.

Operator (deployed separate path, current 0.5.22 service):
    y     = sgl_kernel.rmsnorm(x, w, eps)            # bf16
    q, s  = per_token_quant_int8(y)                  # Triton reciprocal-multiply
Merged path (cr1-v1 c30e4a83, env MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL):
    q, s, y = rms_norm_dynamic_per_token_quant_custom(x, w, eps, int8)
"""

from __future__ import annotations

import hashlib

import torch

EPS_MODEL = 1e-20          # deepseek_v41 text_config.rms_norm_eps
INT8_MIN = -128
INT8_MAX = 127

BW_GBPS = 1355.0           # measured C550 streaming envelope (task int8-quant-v2-c550)

# Measured empty-launch graph floors (us) per grid, 2026-12-10 (sibling task).
LAUNCH_FLOOR_US = {
    1: 1.727, 4: 1.744, 16: 1.744, 24: 1.783, 32: 1.784, 60: 1.892,
    96: 1.985, 104: 1.987, 128: 2.066, 240: 2.381, 360: 2.720, 512: 3.151,
    1024: 4.623, 4096: 13.451,
}

# (name, M, seed, weight, role); N is always 5120 (hidden_size; the operator
# is only instantiated at the model hidden width).
CASES = (
    {"name": "decode_m1", "M": 1, "seed": 401, "weight": 0.0, "role": "guard"},
    {"name": "decode_m4", "M": 4, "seed": 402, "weight": 0.0, "role": "guard"},
    {"name": "decode_m15", "M": 15, "seed": 403, "weight": 0.0, "role": "guard"},
    {"name": "decode_m60", "M": 60, "seed": 404, "weight": 0.0, "role": "guard"},
    {"name": "prefill_trace_176", "M": 176, "seed": 405, "weight": 1.0,
     "role": "observed_prefill"},
    {"name": "prefill_m1024", "M": 1024, "seed": 406, "weight": 0.5,
     "role": "observed_prefill"},
    {"name": "prefill_trace_2539", "M": 2539, "seed": 407, "weight": 1.0,
     "role": "observed_prefill"},
    {"name": "prefill_m4096", "M": 4096, "seed": 408, "weight": 0.5,
     "role": "observed_prefill"},
    {"name": "prefill_m8192", "M": 8192, "seed": 409, "weight": 0.5,
     "role": "observed_prefill"},
    {"name": "prefill_m16384", "M": 16384, "seed": 410, "weight": 0.5,
     "role": "observed_prefill"},
)
ORDER = tuple(c["name"] for c in CASES)
BY_NAME = {c["name"]: c for c in CASES}
N = 5120


def roofline_fused_us(m: int, n: int = N) -> float:
    """Minimal fused traffic: read 2B + write bf16 y 2B + write int8 q 1B."""
    return (m * n * 5 + m * 4) / (BW_GBPS * 1e9) * 1e6


def roofline_sep_us(m: int, n: int = N) -> float:
    """Deployed separate traffic: rmsnorm 4B + quant 3B per element."""
    return (m * n * 7 + m * 4) / (BW_GBPS * 1e9) * 1e6


def launch_floor_us(grid: int) -> float:
    keys = sorted(LAUNCH_FLOOR_US)
    best = keys[0]
    for k in keys:
        if abs(k - grid) < abs(best - grid):
            best = k
    return LAUNCH_FLOOR_US[best]


def regime(m: int, cand_grid: int) -> dict:
    roof = roofline_fused_us(m)
    floor = launch_floor_us(cand_grid)
    launch = roof < floor
    return {
        "roofline_us": roof,
        "roofline_sep_us": roofline_sep_us(m),
        "launch_floor_us": floor,
        "grid": cand_grid,
        "regime": "launch" if launch else "bandwidth",
        "reference_us": floor if launch else roof,
    }


def _gen(seed: int, tensor: str) -> torch.Generator:
    digest = hashlib.sha256(f"{seed}:{tensor}".encode()).digest()
    g = torch.Generator(device="cpu")
    g.manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))
    return g


def make_inputs(case: dict) -> dict:
    m = int(case["M"])
    x = torch.randn((m, N), generator=_gen(case["seed"], "x"),
                    dtype=torch.float32)
    row_scale = 0.5 + 2.0 * torch.rand(
        (m, 1), generator=_gen(case["seed"], "row_scale"), dtype=torch.float32)
    x = (x * row_scale).to(torch.bfloat16).contiguous()
    w = torch.randn((N,), generator=_gen(case["seed"], "w"),
                    dtype=torch.float32)
    w = (1.0 + 0.02 * w).to(torch.bfloat16).contiguous()
    return {"x": x, "w": w}


def to_device(inp: dict, device: torch.device) -> dict:
    return {k: v.to(device=device, non_blocking=False) for k, v in inp.items()}


def call(fn, g: dict, eps: float = EPS_MODEL):
    return fn(g["x"], g["w"], eps)


def _round_half_away(v: torch.Tensor) -> torch.Tensor:
    return torch.sign(v) * torch.floor(torch.abs(v) + 0.5)


def reference_from_y(y: torch.Tensor):
    """Strict fp32 reference of the quant given the bf16 norm output y."""
    yf = y.detach().float().cpu()
    s = yf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 127.0
    q = _round_half_away(yf / s).clamp_(INT8_MIN, INT8_MAX).to(torch.int8)
    return q, s
