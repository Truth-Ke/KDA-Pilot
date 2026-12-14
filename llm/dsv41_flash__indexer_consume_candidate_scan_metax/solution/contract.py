#!/usr/bin/env python3
"""Candidate eligibility, input validation, and a CPU epilogue mirror.

This module is intentionally stdlib-only so the guard, validation grid, and
epilogue arithmetic can be exercised on a CPU-only host. The mcTriton wrapper
calls ``validate_inputs`` before any launch; the deployment integration calls
``candidate_eligible``/``candidate_fallback_reason`` to decide whether the
candidate path may run at all.

The arithmetic mirror reproduces the modeled deployed epilogue: exact integer
ReLU, the pinned resident KV256 packed fold (eight fp32 FMA partials,
TF32-truncated and folded), and the per-position K scale after the head sum.
The route was pinned with ``DG_MQA_POLICY_DEBUG=1`` on 2026-12-14; the
pre-pin contiguous/RNE model was wrong and is not used. It is a
reference for CPU tests, not the production kernel.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
import struct
from fractions import Fraction

BLOCK_SIZE = 8
MAX_CANDIDATE_WIDTH = 16_384
HEADS = 32
HEAD_DIM = 128
QUAD_HEADS = 8
N_QUADS = 4


def candidate_width(n_blocks: int, block_size: int = BLOCK_SIZE) -> int:
    return n_blocks * block_size


def candidate_eligible(
    lc: int,
    block_size: int = BLOCK_SIZE,
    n_blocks: int = 0,
    request_count: int = 1,
) -> bool:
    """True only when the candidate path is exactly the deployed-equivalent one."""
    return (
        request_count == 1
        and block_size == BLOCK_SIZE
        and n_blocks > 0
        and 0 < candidate_width(n_blocks, block_size) <= MAX_CANDIDATE_WIDTH
        and 2 * candidate_width(n_blocks, block_size) <= lc
    )


def candidate_fallback_reason(
    lc: int,
    block_size: int = BLOCK_SIZE,
    n_blocks: int = 0,
    request_count: int = 1,
) -> str | None:
    """Return a human-readable fallback reason, or None when eligible."""
    if request_count != 1:
        return f"multi-request batch ({request_count} requests)"
    if block_size != BLOCK_SIZE:
        return f"block_size {block_size} is not {BLOCK_SIZE}"
    if n_blocks <= 0:
        return "empty candidate block table"
    width = candidate_width(n_blocks, block_size)
    if width > MAX_CANDIDATE_WIDTH:
        return f"candidate width {width} exceeds {MAX_CANDIDATE_WIDTH}"
    if 2 * width > lc:
        return (
            f"candidate width {width} is not at least 2x narrower than lc {lc}"
        )
    return None


_DTYPE_NAMES = {"int8", "float32", "int32"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _shape(value, label: str) -> tuple[int, ...]:
    _require(isinstance(value, (tuple, list)), f"{label} shape must be a tuple")
    _require(
        all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value),
        f"{label} shape must contain non-negative ints",
    )
    return tuple(value)


def validate_inputs(
    *,
    q_shape,
    q_dtype: str,
    w_shape,
    w_dtype: str,
    k_shape,
    k_dtype: str,
    k_scale_shape,
    k_scale_dtype: str,
    blocks_shape,
    blocks_dtype: str,
    lens_shape,
    lens_dtype: str,
    out_shape=None,
    out_dtype: str | None = None,
    contiguous: bool = True,
    request_count: int = 1,
) -> None:
    """Validate the task-local candidate ABI before any launch.

    Raises ``ValueError`` with a specific message on the first violation. The
    caller must fall back to the deployed full-width path on any rejection.
    """
    q_shape = _shape(q_shape, "q")
    w_shape = _shape(w_shape, "w")
    k_shape = _shape(k_shape, "k_payload")
    k_scale_shape = _shape(k_scale_shape, "k_scale")
    blocks_shape = _shape(blocks_shape, "blocks")
    lens_shape = _shape(lens_shape, "lens")

    _require(contiguous, "strided operands are not supported; fall back")
    _require(
        request_count == 1,
        f"multi-request batch ({request_count}) is not supported; fall back",
    )

    _require(q_dtype == "int8", f"q dtype must be int8, got {q_dtype}")
    _require(w_dtype == "float32", f"w dtype must be float32, got {w_dtype}")
    _require(k_dtype == "int8", f"k dtype must be int8, got {k_dtype}")
    _require(
        k_scale_dtype == "float32",
        f"k_scale dtype must be float32, got {k_scale_dtype}",
    )
    _require(
        blocks_dtype == "int32",
        f"blocks dtype must be int32, got {blocks_dtype}",
    )
    _require(lens_dtype == "int32", f"lens dtype must be int32, got {lens_dtype}")

    _require(len(q_shape) == 3, f"q must be [rows, {HEADS}, {HEAD_DIM}]")
    _require(
        q_shape[1:] == (HEADS, HEAD_DIM),
        f"q must be [rows, {HEADS}, {HEAD_DIM}], got {q_shape}",
    )
    _require(len(w_shape) == 2, "w must be [rows, heads]")
    _require(
        w_shape[1] == HEADS,
        f"w must be [rows, {HEADS}], got {w_shape}",
    )
    _require(len(k_shape) == 2, "k_payload must be [columns, dim]")
    _require(
        k_shape[1] == HEAD_DIM,
        f"k_payload must be [columns, {HEAD_DIM}], got {k_shape}",
    )
    _require(
        len(k_scale_shape) == 1,
        f"k_scale must be [columns], got {k_scale_shape}",
    )
    _require(
        k_scale_shape[0] == k_shape[0],
        "k_scale length must equal the k_payload column count",
    )
    _require(len(blocks_shape) == 2, "blocks must be [rows, n_blocks]")
    _require(len(lens_shape) == 1, "lens must be [rows]")

    rows = q_shape[0]
    _require(w_shape[0] == rows, "w rows must match q rows")
    _require(blocks_shape[0] == rows, "blocks rows must match q rows")
    _require(lens_shape[0] == rows, "lens length must match q rows")

    if out_shape is not None:
        out_shape = _shape(out_shape, "out")
        _require(out_dtype == "float32", "out dtype must be float32")
        _require(len(out_shape) == 2, "out must be [rows, width]")
        _require(out_shape[0] == rows, "out rows must match q rows")
        _require(
            out_shape[1] == candidate_width(blocks_shape[1]),
            "out width must equal n_blocks * block_size",
        )


def validate_request_length(lc, k_columns: int) -> None:
    """Reject a request length that can index past the gathered K columns."""
    if not isinstance(lc, int) or isinstance(lc, bool):
        raise ValueError(f"lc must be an int, got {lc!r}")
    if lc < 1:
        raise ValueError(f"lc must be positive, got {lc}")
    if k_columns < 1:
        raise ValueError(f"k_payload must have at least one column, got {k_columns}")
    if lc > k_columns:
        raise ValueError(
            f"lc {lc} exceeds the k_payload column count {k_columns}; "
            "the kernel could read past the gathered K rows"
        )


def validate_devices(q_device: str, operand_devices: dict[str, str]) -> None:
    """All operands and the output must live on the same device as q."""
    if not isinstance(q_device, str) or not q_device:
        raise ValueError("q device must be a non-empty string")
    for name, device in operand_devices.items():
        if device != q_device:
            raise ValueError(
                f"{name} is on {device}, but q is on {q_device}; "
                "cross-device operands are not supported"
            )


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def tf32_round(value: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", f32(value)))[0]
    sign = bits & 0x80000000
    mag = bits & 0x7FFFFFFF
    if mag >= 0x7F800000:
        return value
    mag = (mag + 0x0FFF + ((mag >> 13) & 1)) & 0xFFFFE000
    return struct.unpack("<f", struct.pack("<I", sign | mag))[0]


def tf32_trunc(value: float) -> float:
    """TF32 conversion by truncation, the pinned C500 MMA behavior."""
    bits = struct.unpack("<I", struct.pack("<f", f32(value)))[0]
    sign = bits & 0x80000000
    mag = bits & 0x7FFFFFFF
    if mag >= 0x7F800000:
        return value
    mag &= 0xFFFFE000
    return struct.unpack("<f", struct.pack("<I", sign | mag))[0]


def _load_libm_fmaf():
    try:
        name = ctypes.util.find_library("m")
        if not name:
            return None
        libm = ctypes.CDLL(name)
        libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
        libm.fmaf.restype = ctypes.c_float
        return libm.fmaf
    except (OSError, AttributeError):
        return None


_LIBM_FMAF = _load_libm_fmaf()


def _round_half_even(value: Fraction) -> int:
    quotient, remainder = divmod(value.numerator, value.denominator)
    twice = 2 * remainder
    if twice < value.denominator:
        return quotient
    if twice > value.denominator:
        return quotient + 1
    return quotient if quotient % 2 == 0 else quotient + 1


def _round_fraction_to_f32(value: Fraction) -> float:
    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    value = abs(value)
    two = Fraction(2)
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < two ** exponent:
        exponent -= 1
    while value >= two ** (exponent + 1):
        exponent += 1
    if exponent >= -126:
        mantissa = _round_half_even(value / two ** (exponent - 23))
        if mantissa >= 1 << 24:
            exponent += 1
            mantissa >>= 1
        if exponent > 127:
            return sign * float("inf")
        return sign * math.ldexp(mantissa, exponent - 23)
    mantissa = _round_half_even(value / two ** -149)
    if mantissa >= 1 << 23:
        return sign * math.ldexp(1, -126)
    return sign * math.ldexp(mantissa, -149)


def fma32(a: float, b: float, c: float) -> float:
    """Correctly rounded fp32 fused multiply-add."""
    if _LIBM_FMAF is not None:
        return float(_LIBM_FMAF(a, b, c))
    return _round_fraction_to_f32(Fraction(a) * Fraction(b) + Fraction(c))


def _quad_partial(relu_by_head: list[float], weights: list[float], heads) -> float:
    partial = 0.0
    for pair_start in range(0, len(heads), 2):
        first = heads[pair_start]
        second = heads[pair_start + 1]
        inner = fma32(relu_by_head[second], weights[second], partial)
        partial = fma32(relu_by_head[first], weights[first], inner)
    return partial


def quad_reduce(partials: list[float]) -> float:
    if len(partials) != N_QUADS:
        raise ValueError(f"expected {N_QUADS} quad partials, got {len(partials)}")
    total = 0.0
    for value in partials:
        total = f32(total + tf32_round(value))
    return total


def _resident_fold_total(relu: list[float], weights: list[float]) -> float:
    """Pinned C500 resident KV256 packed fold (TF32 truncation)."""
    values = []
    for quad in range(N_QUADS):
        p0 = 0.0
        p1 = 0.0
        for fragment in range(2):
            base = fragment * 16 + quad * 4
            p0 = fma32(relu[base + 0], weights[base + 0], p0)
            p1 = fma32(relu[base + 1], weights[base + 1], p1)
            p0 = fma32(relu[base + 2], weights[base + 2], p0)
            p1 = fma32(relu[base + 3], weights[base + 3], p1)
        values.append(tf32_trunc(p0))
        values.append(tf32_trunc(p1))
    total = 0.0
    for value in values:
        total = f32(total + value)
    return total


def epilogue_cpu(
    acc_by_head: list[int],
    weights: list[float],
    k_scale: float,
    *,
    mode: str = "candidate",
) -> float:
    """CPU mirror of the pinned resident score epilogue for one slot."""
    if len(acc_by_head) != HEADS:
        raise ValueError(f"expected {HEADS} accumulators, got {len(acc_by_head)}")
    if len(weights) != HEADS:
        raise ValueError(f"expected {HEADS} weights, got {len(weights)}")
    scale = f32(k_scale)

    if mode == "candidate":
        relu = [float(value) if value > 0 else 0.0 for value in acc_by_head]
        return f32(_resident_fold_total(relu, weights) * scale)

    if mode == "pre_relu_scale":
        relu = []
        for value in acc_by_head:
            scaled = f32(float(value) * scale)
            relu.append(scaled if scaled > 0 else 0.0)
        return _resident_fold_total(relu, weights)

    if mode == "pre_quad_scale":
        relu = [
            f32((float(value) if value > 0 else 0.0) * scale)
            for value in acc_by_head
        ]
        return _resident_fold_total(relu, weights)

    raise ValueError(f"unknown epilogue mode: {mode}")
