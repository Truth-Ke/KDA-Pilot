"""Task-workspace bitwise INT8 epilogue for the deployed V4.1 mHC pre path.

Replaces the deployed two-step

    mcoplib.mhc.mhc_pre(quant_mode="none")  -> BF16 layer input
    per_token_quant_int8(layer_input)       -> INT8 + FP32 scale

with one callable that keeps the vendor DeepGEMM TF32 prenorm GEMM
(``deep_gemm.tf32_hc_prenorm_gemm``, bitwise projection) and runs our
epilogue kernel (``src/mhc_pre_epilogue.cu``).  The epilogue reproduces the
deployed mcoplib big-fuse arithmetic and returns the model's expected
5-value quantized contract (post, comb, int8 layer input, scale, BF16 norm),
which the installed mcoplib build does not provide (it returns 4 values).

No SGLang import; torch + deep_gemm + the compiled kernel only.
"""

from __future__ import annotations

import ctypes
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The workspace layout resolves build/mhc_ext/...; a service-tree copy must
# point at the deployed .so explicitly (policy 12 deployment preflight).
_LIB_PATH = os.environ.get(
    "SGLANG_OPT_MHC_PRE_BITWISE_EXT_LIB",
    os.path.join(_ROOT, "build", "mhc_ext", "mhc_pre_epilogue.so"),
)

# Activation proof (policy 12): with the debug env ON, log the first hit of
# each serving shape and every 1000th hit to stderr (the service launch log).
# Default OFF; no effect on outputs.
_DEBUG = os.environ.get("SGLANG_OPT_MHC_PRE_BITWISE_EXT_DEBUG", "0") == "1"
_DUMP_PATH = os.environ.get("SGLANG_OPT_MHC_PRE_BITWISE_EXT_DUMP", "")
_HITS: dict[tuple[str, int], int] = {}
_MARKERS = {"mhc_pre": "MHC_EXT_HIT", "mhc_post_next_pre": "MHC_FUSED_HIT"}


def _note_hit(op: str, m: int) -> None:
    if not _DEBUG:
        return
    key = (op, m)
    n = _HITS.get(key, 0) + 1
    _HITS[key] = n
    if n == 1 or n % 1000 == 0:
        print(f"{_MARKERS[op]} m={m} count={n}", file=sys.stderr, flush=True)
    # Timing-after proof (policy 7.4): create the marker file after the
    # measurement window; the next hit dumps the full per-shape counter.
    if _DUMP_PATH and os.path.exists(_DUMP_PATH):
        for (op2, m2), n2 in sorted(_HITS.items()):
            print(f"{_MARKERS[op2]} m={m2} count={n2}",
                  file=sys.stderr, flush=True)
        try:
            os.remove(_DUMP_PATH)
        except OSError:
            pass

HC = 4
HIDDEN = 5120
K = HC * HIDDEN
MIX = 24
PACKED_ROW_BYTES = ((HIDDEN + 4 + 511) // 512) * 512  # 5632
PACKED_ROW_ELEMENTS = PACKED_ROW_BYTES // 2  # 2816

_LIB = None


def available() -> bool:
    return os.path.exists(_LIB_PATH)


def _lib():
    global _LIB
    if _LIB is None:
        if not os.path.exists(_LIB_PATH):
            raise RuntimeError(
                f"epilogue library missing: {_LIB_PATH}; run scripts/build_ext.sh"
            )
        lib = ctypes.CDLL(_LIB_PATH)
        lib.mhc_pre_epilogue_launch.restype = None
        lib.mhc_post_launch.restype = None
        lib.mhc_post_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.mhc_pre_epilogue_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.mhc_post_collapse_launch.restype = None
        lib.mhc_post_collapse_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p,
        ]
        _LIB = lib
    return _LIB


def _ptr(t):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def _flatten(residual: torch.Tensor):
    assert residual.shape[-2:] == (HC, HIDDEN), tuple(residual.shape)
    outer = residual.shape[:-2]
    m = residual.numel() // K
    return outer, residual.reshape(m, HC, HIDDEN)


def mhc_pre_candidate_ext(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    pre_mix_in: torch.Tensor | None = None,
    pre_mix_out: torch.Tensor | None = None,
    quant_mode: str = "none",
):
    assert residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert fn.dtype == torch.float32 and fn.is_contiguous()
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    assert sinkhorn_repeat == 20
    assert quant_mode in ("none", "int8", "pack_int8")
    outer, residual_flat = _flatten(residual)
    m = residual_flat.shape[0]
    device = residual.device
    if m > 0:
        _note_hit("mhc_pre", m)

    pre_in_flat = None
    if pre_mix_in is not None:
        assert pre_mix_in.dtype == torch.float32 and pre_mix_in.is_contiguous()
        pre_in_flat = pre_mix_in.reshape(m, HC)
    pre_out_flat = None
    if pre_mix_out is not None:
        assert pre_mix_out.dtype == torch.float32 and pre_mix_out.is_contiguous()
        pre_out_flat = pre_mix_out.reshape(m, HC)

    post = torch.empty(m, HC, dtype=torch.float32, device=device)
    comb = torch.empty(m, HC * HC, dtype=torch.float32, device=device)
    rows = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
    if m == 0:
        return _pack_returns(post, comb, rows, None, None, None, None, outer,
                             quant_mode, device)
    if quant_mode == "none":
        xq = None
        scale = None
        packed = None
    elif quant_mode == "int8":
        xq = torch.empty(m, HIDDEN, dtype=torch.int8, device=device)
        scale = torch.empty(m, dtype=torch.float32, device=device)
        packed = None
    else:
        packed = torch.zeros(m, PACKED_ROW_ELEMENTS, dtype=torch.bfloat16,
                             device=device)
        xq = torch.empty(m, HIDDEN, dtype=torch.int8, device=device)
        scale = torch.empty(m, dtype=torch.float32, device=device)

    n_splits = 16
    part_mix = torch.empty(n_splits, m, MIX, dtype=torch.float32, device=device)
    part_sq = torch.empty(n_splits, m, dtype=torch.float32, device=device)

    import deep_gemm

    deep_gemm.tf32_hc_prenorm_gemm(
        residual_flat.reshape(m, K), fn, part_mix, part_sq,
        num_splits=n_splits,
    )

    mode = {"none": 0, "int8": 1, "pack_int8": 2}[quant_mode]
    stream = torch.cuda.current_stream().cuda_stream
    _lib().mhc_pre_epilogue_launch(
        _ptr(post), _ptr(comb), _ptr(rows), _ptr(xq), _ptr(scale),
        _ptr(packed), _ptr(pre_out_flat), _ptr(part_mix), _ptr(part_sq),
        _ptr(hc_scale), _ptr(hc_base), _ptr(residual_flat), None,
        _ptr(pre_in_flat), _ptr(norm_weight), int(m), int(n_splits),
        float(rms_eps), float(hc_pre_eps), float(hc_sinkhorn_eps),
        float(hc_post_mult_value), float(norm_eps), int(mode),
        ctypes.c_void_p(stream),
    )
    return _pack_returns(post, comb, rows, xq, scale, packed,
                         pre_out_flat if pre_mix_out is None else pre_mix_out,
                         outer, quant_mode, device)


def _pack_returns(post, comb, rows, xq, scale, packed, pre_mix_out, outer,
                  quant_mode, device):
    m = post.shape[0]
    post_v = post.view(*outer, HC, 1)
    comb_v = comb.view(*outer, HC, HC)
    rows_v = rows.view(*outer, HIDDEN)
    if quant_mode == "none":
        return post_v, comb_v, rows_v
    scale_v = scale.view(*outer) if m else torch.empty(*outer, dtype=torch.float32, device=device)
    if quant_mode == "int8":
        return post_v, comb_v, xq.view(*outer, HIDDEN), scale_v, rows_v
    packed_v = packed.view(*outer, PACKED_ROW_ELEMENTS)
    return (post_v, comb_v, packed_v, scale_v, rows_v,
            xq.view(*outer, HIDDEN))


# Harness entry (plain contract compared against mcoplib plain in the plans).
run = mhc_pre_candidate_ext
BACKEND = "maca_cpp_epilogue_bitwise_int8"
LAUNCHES = 2  # deep_gemm + epilogue


def mhc_post_candidate(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Bitwise replacement for the deployed mcoplib TileLang mHC post."""
    assert x.shape[-1] == HIDDEN and x.dtype == torch.bfloat16
    assert residual.shape[-2:] == (HC, HIDDEN)
    assert residual.dtype == torch.bfloat16
    outer = x.shape[:-1]
    m = x.numel() // HIDDEN
    x_flat = x.reshape(m, HIDDEN)
    res_flat = residual.reshape(m, HC, HIDDEN)
    post_flat = post_mix.reshape(m, HC).contiguous()
    comb_flat = comb.reshape(m, HC * HC).contiguous()
    out = torch.empty(m, HC, HIDDEN, dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out.view(*outer, HC, HIDDEN)
    stream = torch.cuda.current_stream().cuda_stream
    _lib().mhc_post_launch(
        _ptr(comb_flat), _ptr(res_flat), _ptr(post_flat), _ptr(x_flat),
        _ptr(out), int(m), ctypes.c_void_p(stream),
    )
    return out.view(*outer, HC, HIDDEN)


def mhc_post_next_pre_candidate(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    pre_mix_next_in: torch.Tensor,
    quant_mode: str = "none",
):
    """Fused post + next combine/RMSNorm/quant prototype.

    Dataflow: post+collapse kernel -> vendor projection on the new residual ->
    epilogue reading the pre-collapsed row (coefficients + sumsq + norm +
    quant).  Returns (residual_new, pre_mix_out, *next_pre_outputs) where the
    next_pre_outputs follow `_pack_returns` for the requested quant mode.
    """
    assert x.shape[-1] == HIDDEN and x.dtype == torch.bfloat16
    assert residual.shape[-2:] == (HC, HIDDEN)
    assert residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert fn.dtype == torch.float32 and fn.is_contiguous()
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    assert sinkhorn_repeat == 20
    assert quant_mode in ("none", "int8", "pack_int8")
    outer = x.shape[:-1]
    m = x.numel() // HIDDEN
    device = x.device
    if m > 0:
        _note_hit("mhc_post_next_pre", m)
    x_flat = x.reshape(m, HIDDEN)
    res_flat = residual.reshape(m, HC, HIDDEN)
    post_flat = post_mix.reshape(m, HC).contiguous()
    comb_flat = comb.reshape(m, HC * HC).contiguous()
    pre_next_flat = pre_mix_next_in.reshape(m, HC).contiguous()

    residual_new = torch.empty(m, HC, HIDDEN, dtype=torch.bfloat16,
                               device=device)
    collapse = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
    post = torch.empty(m, HC, dtype=torch.float32, device=device)
    comb_out = torch.empty(m, HC * HC, dtype=torch.float32, device=device)
    rows = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device)
    pre_out_flat = torch.empty(m, HC, dtype=torch.float32, device=device)
    if quant_mode == "none":
        xq = None
        scale = None
        packed = None
    elif quant_mode == "int8":
        xq = torch.empty(m, HIDDEN, dtype=torch.int8, device=device)
        scale = torch.empty(m, dtype=torch.float32, device=device)
        packed = None
    else:
        packed = torch.zeros(m, PACKED_ROW_ELEMENTS, dtype=torch.bfloat16,
                             device=device)
        xq = torch.empty(m, HIDDEN, dtype=torch.int8, device=device)
        scale = torch.empty(m, dtype=torch.float32, device=device)

    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if m == 0:
        outs = _pack_returns(post, comb_out, rows, xq, scale, packed,
                             pre_out_flat, outer, quant_mode, device)
        return (residual_new.view(*outer, HC, HIDDEN),
                pre_out_flat.view(*outer, HC), *outs)

    lib = _lib()
    lib.mhc_post_collapse_launch(
        _ptr(comb_flat), _ptr(res_flat), _ptr(post_flat), _ptr(x_flat),
        _ptr(pre_next_flat), _ptr(residual_new), _ptr(collapse), int(m),
        stream,
    )

    n_splits = 16
    part_mix = torch.empty(n_splits, m, MIX, dtype=torch.float32, device=device)
    part_sq = torch.empty(n_splits, m, dtype=torch.float32, device=device)
    import deep_gemm

    deep_gemm.tf32_hc_prenorm_gemm(
        residual_new.view(m, K), fn, part_mix, part_sq,
        num_splits=n_splits,
    )

    mode = {"none": 0, "int8": 1, "pack_int8": 2}[quant_mode]
    lib.mhc_pre_epilogue_launch(
        _ptr(post), _ptr(comb_out), _ptr(rows), _ptr(xq), _ptr(scale),
        _ptr(packed), _ptr(pre_out_flat), _ptr(part_mix), _ptr(part_sq),
        _ptr(hc_scale), _ptr(hc_base), _ptr(residual_new), _ptr(collapse),
        _ptr(pre_next_flat), _ptr(norm_weight), int(m), int(n_splits),
        float(rms_eps), float(hc_pre_eps), float(hc_sinkhorn_eps),
        float(hc_post_mult_value), float(norm_eps), int(mode), stream,
    )
    outs = _pack_returns(post, comb_out, rows, xq, scale, packed,
                         pre_out_flat, outer, quant_mode, device)
    return (residual_new.view(*outer, HC, HIDDEN),
            pre_out_flat.view(*outer, HC), *outs)
