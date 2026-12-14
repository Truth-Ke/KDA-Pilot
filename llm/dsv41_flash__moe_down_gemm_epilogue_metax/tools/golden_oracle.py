#!/usr/bin/env python3
"""CPU reference oracle for the W4A8 down-GEMM weighted top-k sum.

This module models the deployed reducer contract and two combine modes using
only the Python standard library. It is a contract oracle, not a kernel
validator.

What it proves:
- the bit-level meaning of bf16 round-to-nearest-even from float32;
- the documented reducer arithmetic: k-ascending fp32 accumulation, scale
  after the sum, one final bf16 RNE cast;
- the difference between the exact mode (each contribution first rounded to
  bf16) and the fast mode (fp32 accumulation, one cast);
- the admissible weight contracts A and B, the sentinel-row rule, the
  zero-init contract, strided buffers, and route order.

What it does not prove:
- that the deployed mcoplib binary or the mctlassEx vendor kernel behaves this
  way;
- anything about GPU arithmetic, graph replay, performance, or correctness on
  hardware;
- that the vendor surface exists. See docs/golden_oracle.md.
"""

from __future__ import annotations

import math
import struct
from fractions import Fraction
from typing import Iterable, List, Optional, Sequence


class ContractError(ValueError):
    """Raised when a weight or output contract is violated."""


def f32_bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0x7F800000 if value > 0 else 0xFF800000


def f32_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def f32(value: float) -> float:
    """Round a Python float to float32."""
    return f32_from_bits(f32_bits(value))


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def bf16_bits_to_f32_bits(bits: int) -> int:
    return (bits & 0xFFFF) << 16


def bf16_bits_to_float(bits: int) -> float:
    return f32_from_bits(bf16_bits_to_f32_bits(bits))


def bf16_rne_bits_from_f32_bits(bits: int) -> int:
    """Bit-manipulation bf16 round-to-nearest-even from float32 bits.

    Handles signed zero, float32/bf16 subnormals, overflow to infinity, and
    NaN quieting. This is implementation 1 of 2.
    """
    sign = (bits >> 31) & 1
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    if exponent == 0xFF:
        if mantissa == 0:
            return (sign << 15) | 0x7F80
        quiet = ((bits >> 16) & 0x7F) | 0x40
        return (sign << 15) | 0x7F80 | quiet
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
    return (rounded >> 16) & 0xFFFF


def bf16_rne_bits(value: float) -> int:
    return bf16_rne_bits_from_f32_bits(f32_bits(value))


def _f32_bits_to_fraction(bits: int) -> Fraction:
    sign = -1 if (bits >> 31) & 1 else 1
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    if exponent == 0:
        if mantissa == 0:
            return Fraction(0)
        return sign * Fraction(mantissa, 1 << 149)
    return sign * Fraction((1 << 23) + mantissa, 1) * Fraction(2) ** (exponent - 127 - 23)


def _floor_log2(value: Fraction) -> int:
    """floor(log2(value)) for a positive Fraction."""
    if value <= 0:
        raise ValueError("value must be positive")
    estimate = value.numerator.bit_length() - value.denominator.bit_length()
    power = Fraction(2) ** estimate
    if power > value:
        estimate -= 1
    elif power * 2 <= value:
        estimate += 1
    return estimate


def _round_fraction_to_int(value: Fraction) -> int:
    """Round a non-negative Fraction to the nearest integer, ties to even."""
    floor_n = value.numerator // value.denominator
    remainder = value.numerator - floor_n * value.denominator
    twice = 2 * remainder
    if twice > value.denominator:
        return floor_n + 1
    if twice < value.denominator:
        return floor_n
    return floor_n if floor_n % 2 == 0 else floor_n + 1


def _fraction_to_bf16_bits(value: Fraction) -> int:
    sign = 0
    if value < 0:
        sign = 1
        value = -value
    if value == 0:
        return sign << 15
    exponent = _floor_log2(value)
    if exponent < -126:
        quantum = Fraction(2) ** -133
    else:
        quantum = Fraction(2) ** (exponent - 7)
    scaled = value / quantum
    coefficient = _round_fraction_to_int(scaled)
    rounded = Fraction(coefficient) * quantum
    if rounded == 0:
        return sign << 15
    rounded_exponent = _floor_log2(rounded)
    if rounded_exponent >= 128:
        return (sign << 15) | 0x7F80
    if rounded_exponent < -126:
        mantissa = int(rounded / (Fraction(2) ** -133))
        return (sign << 15) | mantissa
    significand = rounded / (Fraction(2) ** rounded_exponent)
    mantissa = int((significand - 1) * 128)
    if mantissa == 128:
        rounded_exponent += 1
        mantissa = 0
        if rounded_exponent >= 128:
            return (sign << 15) | 0x7F80
    return (sign << 15) | ((rounded_exponent + 127) << 7) | mantissa


def bf16_rne_bits_exact(value: float) -> int:
    """Exact-rational bf16 round-to-nearest-even from a float32 value.

    This is implementation 2 of 2; it decodes the float32 value as an exact
    Fraction and rounds to the nearest bf16 with ties-to-even.
    """
    bits = f32_bits(value)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    if exponent == 0 and mantissa == 0:
        return ((bits >> 31) & 1) << 15
    if exponent == 0xFF:
        sign = (bits >> 31) & 1
        if mantissa == 0:
            return (sign << 15) | 0x7F80
        quiet = ((bits >> 16) & 0x7F) | 0x40
        return (sign << 15) | 0x7F80 | quiet
    return _fraction_to_bf16_bits(_f32_bits_to_fraction(bits))


def bf16_ulp(value: float) -> float:
    """Return the bf16 ULP at the magnitude of value (finite, nonzero)."""
    bits = bf16_rne_bits(value)
    exponent = (bits >> 7) & 0xFF
    if exponent == 0:
        return 2.0 ** -133
    return 2.0 ** (exponent - 127 - 7)


def _weight_is_one(weights: Optional[Sequence[float]], expected_length: int) -> bool:
    if weights is None:
        return True
    if len(weights) != expected_length:
        return False
    return all(f32(value) == 1.0 for value in weights)


def is_bf16_value(value: float) -> bool:
    """True when the float32 value is exactly representable as bf16."""
    return bf16_bits_to_float(bf16_rne_bits(value)) == f32(value)


def combine_exact_accumulator(contributions: Sequence[float], scale: float) -> float:
    """Exact-mode fp32 accumulator after the scale, before the final cast."""
    accumulator = 0.0
    for contribution in contributions:
        accumulator = f32_add(accumulator, bf16_bits_to_float(bf16_rne_bits(contribution)))
    return f32_mul(accumulator, scale)


def combine_exact(contributions: Sequence[float], scale: float) -> int:
    """Exact-mode combine: per-contribution bf16, k-ascending fp32, one cast.

    Contract A only: the contributions already contain the routed weight.
    """
    return bf16_rne_bits(combine_exact_accumulator(contributions, scale))


def combine_fast_accumulator(contributions: Sequence[float], scale: float) -> float:
    """Fast-mode fp32 accumulator after the scale, before the final cast."""
    accumulator = 0.0
    for contribution in contributions:
        accumulator = f32_add(accumulator, contribution)
    return f32_mul(accumulator, scale)


def combine_fast(contributions: Sequence[float], scale: float) -> int:
    """Fast-mode combine: fp32 accumulation, scale, one cast."""
    return bf16_rne_bits(combine_fast_accumulator(contributions, scale))


def combine_contract_a(
    contributions: Sequence[float],
    scale: float,
    weights: Optional[Sequence[float]] = None,
    mode: str = "exact",
) -> int:
    """Contract A: the weight is already inside each contribution.

    Passing non-unit weights is a double-weighting error and is rejected.
    """
    if not _weight_is_one(weights, len(contributions)):
        raise ContractError("contract A requires unit or absent weights of the same length; the deployed C already contains the routed weight")
    if mode == "exact":
        return combine_exact(contributions, scale)
    if mode == "fast":
        return combine_fast(contributions, scale)
    raise ContractError(f"unknown mode: {mode}")


def combine_contract_b(
    contributions: Sequence[float],
    scale: float,
    weights: Sequence[float],
    mode: str = "fast",
) -> int:
    """Contract B: the combine applies the routed weight.

    Exact mode is rejected because the per-expert bf16 rounding point would
    differ from the deployed C; contract B is a fast-mode contract only.
    """
    if mode != "fast":
        raise ContractError("contract B is fast-mode only; exact and unknown modes are rejected")
    if len(weights) != len(contributions):
        raise ContractError("weights and contributions must have the same length")
    for contribution in contributions:
        if not is_bf16_value(contribution):
            raise ContractError("contract B contributions must be the candidate's bf16 C values")
    accumulator = 0.0
    for contribution, weight in zip(contributions, weights):
        accumulator = f32_add(accumulator, f32_mul(contribution, weight))
    accumulator = f32_mul(accumulator, scale)
    return bf16_rne_bits(accumulator)


def combine_fast_with_order(contributions: Sequence[float], scale: float, order: Sequence[int]) -> int:
    """Fast-mode combine with an explicit accumulation order.

    This models an order-nondeterministic staged/atomic candidate. The result
    is only a sample for one order; it is not a determinism certificate.
    """
    if sorted(order) != list(range(len(contributions))):
        raise ContractError("order must be a permutation of the contribution indices")
    accumulator = 0.0
    for index in order:
        accumulator = f32_add(accumulator, contributions[index])
    accumulator = f32_mul(accumulator, scale)
    return bf16_rne_bits(accumulator)


def combine_token_major(
    buffer: Sequence[float],
    num_tokens: int,
    topk: int,
    width: int,
    scale: float,
    mode: str = "exact",
    token_stride: Optional[int] = None,
    topk_stride: Optional[int] = None,
    out: Optional[Sequence[int]] = None,
    contract: str = "A",
    topk_weights: Optional[Sequence[float]] = None,
    accumulate: bool = False,
) -> List[int]:
    """Combine a token-major (M, topk, N) buffer.

    Contract A models the deployed C (the routed weight is already inside each
    contribution). Contract B models a candidate GEMM called with
    mul_routed_weight=False; its contributions must be bf16 C values and the
    combine applies flattened topk_weights[token*topk + k].

    accumulate=False models a combine that overwrites the output. accumulate=True
    models an accumulating combine and requires a zero-initialized out buffer.

    The padded/topk-major strides are a candidate-API model. The deployed
    reducer requires a contiguous (M, topk, N) buffer; use
    deployed_reducer_contiguous for that contract.
    """
    token_stride = topk * width if token_stride is None else token_stride
    topk_stride = width if topk_stride is None else topk_stride
    if contract not in ("A", "B"):
        raise ContractError(f"unknown contract: {contract!r}; only 'A' and 'B' are defined")
    if accumulate and out is None:
        raise ContractError("accumulate=True requires the zero-initialized out buffer")
    if contract == "B":
        if topk_weights is None or len(topk_weights) != num_tokens * topk:
            raise ContractError("contract B requires flattened topk_weights of length num_tokens*topk")
    elif topk_weights is not None:
        if len(topk_weights) != num_tokens * topk:
            raise ContractError("contract A weights must be flattened with length num_tokens*topk")
        if any(f32(weight) != 1.0 for weight in topk_weights):
            raise ContractError("contract A rejects non-unit topk_weights; the deployed C already contains the routed weight")
    result: List[int] = []
    for token in range(num_tokens):
        for column in range(width):
            if accumulate and out is not None:
                existing = out[token * width + column]
                if existing not in (0, 0x0000, 0x8000):
                    raise ContractError("output must be zero-initialized before an accumulating combine")
            contributions = [
                buffer[token * token_stride + k * topk_stride + column]
                for k in range(topk)
            ]
            if contract == "B":
                weights = [topk_weights[token * topk + k] for k in range(topk)]
                result.append(combine_contract_b(contributions, scale, weights, "fast"))
            else:
                result.append(combine_contract_a(contributions, scale, None, mode))
    return result


def deployed_reducer_contiguous(
    buffer: Sequence[float],
    num_tokens: int,
    topk: int,
    width: int,
    scale: float,
) -> List[int]:
    """Model the measured deployed reducer for a contiguous (M, topk, N) C.

    The reducer sums all topk slots in ascending k, applies the scale after the
    sum, casts once, and overwrites the output. It has no sentinel skip; a
    filtered (-1) slot must already be zero in C.
    """
    if len(buffer) != num_tokens * topk * width:
        raise ContractError("deployed reducer requires a contiguous num_tokens*topk*width buffer")
    result: List[int] = []
    for token in range(num_tokens):
        for column in range(width):
            contributions = [buffer[(token * topk + k) * width + column] for k in range(topk)]
            result.append(combine_contract_a(contributions, scale, None, "exact"))
    return result


def infer_uniform_topk(grouped: dict[int, list[tuple[int, Sequence[float]]]]) -> Optional[int]:
    """Infer a uniform contiguous 0..k_max-1 topk from the grouped rows."""
    if not grouped:
        return None
    expected: Optional[list[int]] = None
    for contributions in grouped.values():
        k_values = sorted(k for k, _ in contributions)
        if k_values != list(range(len(k_values))):
            return None
        if expected is None:
            expected = k_values
        elif k_values != expected:
            return None
    return len(expected) if expected is not None else None


def combine_sorted_rows(
    rows: Iterable[dict],
    scale: float,
    mode: str = "exact",
    topk: Optional[int] = None,
    contract: str = "A",
    topk_weights: Optional[Sequence[float]] = None,
) -> List[int]:
    """Combine sorted routing rows with sentinel and k-order semantics.

    Each row is {"token": int, "k": int, "values": [float, ...]}. Rows with
    token < 0 are sentinels and contribute nothing. For each token, rows are
    accumulated in ascending k. Contract A is the deployed C; contract B uses
    flattened topk_weights[token*topk + k].

    If topk is given, every token must have exactly topk unique k values in
    [0, topk); a duplicate or missing k is a routing error. If topk is None,
    the k set must be contiguous starting at 0.
    """
    width = None
    grouped: dict[int, list[tuple[int, Sequence[float]]]] = {}
    for row in rows:
        token = int(row["token"])
        if token < 0:
            continue
        values = row["values"]
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise ContractError("all rows must have the same width")
        grouped.setdefault(token, []).append((int(row["k"]), values))
    if contract not in ("A", "B"):
        raise ContractError(f"unknown contract: {contract!r}; only 'A' and 'B' are defined")
    if width is None:
        return []
    if contract == "B" and topk is None:
        raise ContractError("contract B requires an explicit topk for the flattened weights")
    if contract == "A" and topk is None and topk_weights is not None:
        inferred = infer_uniform_topk(grouped)
        if inferred is None:
            raise ContractError("contract A with topk_weights requires an explicit topk")
        topk = inferred
    num_tokens = max(grouped) + 1 if grouped else 0
    if contract == "B":
        if topk_weights is None or len(topk_weights) != num_tokens * topk:
            raise ContractError("contract B requires flattened topk_weights of length num_tokens*topk")
    elif topk_weights is not None:
        if len(topk_weights) != num_tokens * topk or any(f32(weight) != 1.0 for weight in topk_weights):
            raise ContractError("contract A rejects non-unit or mis-sized topk_weights; the deployed C already contains the routed weight")
    output = [0] * (num_tokens * width)
    for token, contributions in grouped.items():
        k_values = sorted(k for k, _ in contributions)
        if len(k_values) != len(set(k_values)):
            raise ContractError(f"duplicate k values for token {token}: {k_values}")
        expected_topk = topk if topk is not None else (k_values[-1] + 1)
        if k_values != list(range(expected_topk)):
            raise ContractError(f"token {token} has k values {k_values}; expected 0..{expected_topk - 1}")
        contributions.sort(key=lambda item: item[0])
        for column in range(width):
            values = [values[column] for _, values in contributions]
            if contract == "B":
                weights = [topk_weights[token * expected_topk + k] for k in range(expected_topk)]
                output[token * width + column] = combine_contract_b(values, scale, weights, "fast")
            else:
                output[token * width + column] = combine_contract_a(values, scale, None, mode)
    return output


def bf16_bits_to_hex(bits: int) -> str:
    return f"0x{bits & 0xFFFF:04x}"


def float_to_hex(value: float) -> str:
    return f"0x{f32_bits(value):08x}"


def hex_to_float(text: str) -> float:
    return f32_from_bits(int(text, 16))


def summarize_bf16_bits(bits: int) -> dict:
    exponent = (bits >> 7) & 0xFF
    mantissa = bits & 0x7F
    sign = bits >> 15
    if exponent == 0xFF:
        kind = "nan" if mantissa else "inf"
    elif exponent == 0 and mantissa == 0:
        kind = "zero"
    elif exponent == 0:
        kind = "subnormal"
    else:
        kind = "normal"
    return {"bits": bf16_bits_to_hex(bits), "kind": kind, "sign": sign, "value": bf16_bits_to_float(bits)}
