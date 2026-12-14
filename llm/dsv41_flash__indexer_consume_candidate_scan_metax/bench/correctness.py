#!/usr/bin/env python3
"""CPU reference model for the candidate-only int8 consume score.

This module models the contraction that the deployed MetaX consume path
performs with ``deep_gemm.int8_mqa_logits`` on the four ratio-1 consumer
layers, but only at the published candidate columns:

  * per-head int8 dot with exact int32 accumulation (K = 128);
  * exact integer ReLU before the head weight;
  * the **pinned installed-wheel epilogue** for the dispatched route:
    - candidate-eligible requests (H32, SKV >= 8192) route to
      ``resident_kv256`` (block_kv=256, the shared kv384 K16 body): eight
      fp32 FMA partials, TF32-truncated, folded in one fp32 accumulation;
    - the controlled SKV<=8192 route is ``merged`` dense KV128 Standard:
      four sequential 8-head partials, TF32-truncated, summed in fp32;
  * the per-position K scale applied once, after the head sum;
  * ``-inf`` at every invalid candidate column.

The route was pinned on 2026-12-14 with ``DG_MQA_POLICY_DEBUG=1``; the headers
(``mqa_dtype_policy.hpp``, ``mqa_epilogue.hpp``, ``mqa_reduce.hpp``,
``nonpaged/xcore1600_mqa_logits_resident_kv384.hpp``,
``nonpaged/dense_kv128.hpp``) define the arithmetic. The deployed operator
remains the authority; ``scripts/epilogue_probe.py`` validates the emulation
against the installed baseline (resident max abs 0.0039, dense control
6.1e-5 on the sampled cells). The pre-pin contiguous-quad / RNE model is kept
as ``legacy_contiguous_rne_total`` only to show that the wrong contract
differs (max abs ~72 on the same cells).

The module uses only the Python standard library so it runs on a CPU-only
host. Inputs are plain nested lists; ``blocks`` is ``[rows][n]`` with ``-1``
padding, ``lens`` is ``[rows]``, and ``lc`` is the request-level visible
compressed length used by the candidate-width gate. A single request is
assumed (flat column == position), matching the production ``long1`` case.

Pinned arithmetic (header order):

* resident fold: head = fragment*16 + quad*4 + i; ``p0`` chains
  i in {0,2} over both fragments, ``p1`` chains i in {1,3}; each partial is
  converted to TF32 by truncation and the eight values are summed in fp32;
* dense Standard: one sequential fp32 chain over the eight heads
  ``q*4+0..3, 16+q*4+0..3`` per lane quad, TF32-truncated, then four partials
  summed in fp32;
* the K scale is applied once after the head sum.

The ``legacy_quad_rne`` mode is the superseded assumption; it must not be
used as the Gate 1 oracle.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
import random
import struct
import sys
from fractions import Fraction

NEG_INF = float("-inf")
HEADS = 32
HEAD_DIM = 128
QUAD_HEADS = 8
N_QUADS = 4
BLOCK_SIZE = 8


def f32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32, round-to-nearest-even."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def tf32_round(value: float) -> float:
    """Round an fp32 value to TF32 (10-bit mantissa) with RNE.

    Inf/NaN inputs are returned unchanged. The deployed cross-quad reduction
    uses a TF32 MMA; with a vector of ones as the A operand this models each
    quad partial rounded to TF32 before the fp32 accumulation.
    """
    bits = struct.unpack("<I", struct.pack("<f", f32(value)))[0]
    sign = bits & 0x80000000
    mag = bits & 0x7FFFFFFF
    if mag >= 0x7F800000:  # inf or NaN
        return value
    mag = (mag + 0x0FFF + ((mag >> 13) & 1)) & 0xFFFFE000
    return struct.unpack("<f", struct.pack("<I", sign | mag))[0]


def tf32_trunc(value: float) -> float:
    """Round an fp32 value to TF32 by truncating the low 13 mantissa bits.

    The pinned C500 resident/fold and merged/Standard bodies convert the MMA
    B operand with truncation, not RNE (measured 2026-12-14: the truncating
    model matches the installed baseline to <= 1 ulp while the RNE model is
    off by 10..180 absolute on the same cells).
    """
    bits = struct.unpack("<I", struct.pack("<f", f32(value)))[0]
    sign = bits & 0x80000000
    mag = bits & 0x7FFFFFFF
    if mag >= 0x7F800000:  # inf or NaN
        return value
    mag &= 0xFFFFE000
    return struct.unpack("<f", struct.pack("<I", sign | mag))[0]


def _load_libm_fmaf():
    """Return the platform libm ``fmaf`` symbol, or None when unavailable."""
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
    """Correctly round an exact rational to binary32 (RNE)."""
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
        scaled = value / two ** (exponent - 23)
        mantissa = _round_half_even(scaled)
        if mantissa >= 1 << 24:
            exponent += 1
            mantissa >>= 1
        if exponent > 127:
            return sign * float("inf")
        return sign * math.ldexp(mantissa, exponent - 23)

    # Subnormal range: quantum 2^-149.
    mantissa = _round_half_even(value / two ** -149)
    if mantissa >= 1 << 23:
        return sign * math.ldexp(1, -126)
    return sign * math.ldexp(mantissa, -149)


def fma32(a: float, b: float, c: float, backend: str | None = None) -> float:
    """Exact fp32 fused multiply-add: round(a*b + c) with one rounding.

    ``backend="libm"`` uses the platform ``fmaf``; ``backend="fraction"``
    rounds the exact rational product-plus-add. Both are correctly rounded and
    must agree bit for bit.
    """
    if backend is None:
        backend = "libm" if _LIBM_FMAF is not None else "fraction"
    if backend == "libm":
        if _LIBM_FMAF is None:
            raise RuntimeError("libm fmaf is unavailable")
        return float(_LIBM_FMAF(a, b, c))
    if backend == "fraction":
        return _round_fraction_to_f32(Fraction(a) * Fraction(b) + Fraction(c))
    raise ValueError(f"unknown fma backend: {backend}")


def quad_reduce(partials: list[float], *, pairwise: bool = False) -> float:
    """Cross-quad reduction over four fp32 partials.

    Each partial is rounded to TF32 (RNE) first. The default is a sequential
    fp32 sum (quad 0 to quad 3), the modeled deployed order; ``pairwise`` is
    provided only to demonstrate that the order is observable.
    """
    if len(partials) != N_QUADS:
        raise ValueError(f"expected {N_QUADS} quad partials, got {len(partials)}")
    rounded = [tf32_round(value) for value in partials]
    if pairwise:
        left = f32(rounded[0] + rounded[1])
        right = f32(rounded[2] + rounded[3])
        return f32(left + right)
    total = 0.0
    for value in rounded:
        total = f32(total + value)
    return total


def _quad_partial(
    relu_by_head: list[int | float], weights: list[float], heads: list[int]
) -> float:
    """Weighted quad partial with the modeled fp32 pair-FMA order."""
    partial = 0.0
    for pair_start in range(0, len(heads), 2):
        first = heads[pair_start]
        second = heads[pair_start + 1]
        inner = fma32(float(relu_by_head[second]), weights[second], partial)
        partial = fma32(float(relu_by_head[first]), weights[first], inner)
    return partial


def int32_dot_bound() -> int:
    """Maximum |dot| for K = 128 int8 operands; must fit in int32."""
    return HEAD_DIM * 128 * 128


def _valid(block: int, pos: int, length: int, lc: int, columns: int) -> bool:
    return block >= 0 and pos < length and pos < lc and pos < columns


def _slot_position(block: int, slot: int, block_size: int) -> int:
    return block * block_size + (slot % block_size)


def _relu(value: int) -> int:
    return value if value > 0 else 0


def _dot(q_row: list[int], k_row: list[int]) -> int:
    return sum(q * k for q, k in zip(q_row, k_row))


def resident_fold_partials(
    relu_by_head: list[int | float], weights: list[float]
) -> list[float]:
    """Eight TF32-truncated partials of the pinned resident KV256 fold.

    Head layout: ``head = fragment*16 + quad*4 + i``. ``p0`` chains
    ``i in {0,2}`` over both fragments, ``p1`` chains ``i in {1,3}``.
    """
    if len(relu_by_head) != HEADS or len(weights) != HEADS:
        raise ValueError("expected 32 head scores and weights")
    relu = [max(0.0, float(value)) for value in relu_by_head]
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
    return values


def resident_fold_total(
    relu_by_head: list[int | float],
    weights: list[float],
    *,
    order: str = "sequential",
) -> float:
    """Pinned C500 resident KV256 packed-fold epilogue (TF32 truncation)."""
    values = resident_fold_partials(relu_by_head, weights)
    if order == "sequential":
        total = 0.0
        for value in values:
            total = f32(total + value)
        return total
    if order == "pairwise":
        pairs = [
            f32(values[2 * index] + values[2 * index + 1])
            for index in range(4)
        ]
        left = f32(pairs[0] + pairs[1])
        right = f32(pairs[2] + pairs[3])
        return f32(left + right)
    raise ValueError(f"unknown fold order: {order}")


def dense_standard_total(
    relu_by_head: list[int | float], weights: list[float]
) -> float:
    """Pinned merged dense KV128 Standard epilogue (TF32 truncation)."""
    if len(relu_by_head) != HEADS or len(weights) != HEADS:
        raise ValueError("expected 32 head scores and weights")
    relu = [max(0.0, float(value)) for value in relu_by_head]
    partials = []
    for quad in range(N_QUADS):
        partial = 0.0
        for fragment in range(2):
            for i in range(4):
                head = fragment * 16 + quad * 4 + i
                partial = fma32(relu[head], weights[head], partial)
        partials.append(tf32_trunc(partial))
    total = 0.0
    for partial in partials:
        total = f32(total + partial)
    return total


def _weighted_quads(
    relu_by_head: list[int | float],
    weights: list[float],
    mode: str,
) -> float:
    """Combine per-head ReLU values with the head weights.

    mode selects the arithmetic contract:
      * ``resident_fold`` (default): the pinned C500 resident KV256 packed
        fold with truncating TF32 partials (see ``resident_fold_total``);
      * ``dense_standard``: the pinned merged dense KV128 Standard contract;
      * ``quad_tf32``: the pre-pin contiguous-quad / RNE model, kept only to
        show that the wrong contract differs;
      * ``plain_sum``: sequential fp32 FMA over all heads, no TF32;
      * ``interleaved_quads``: the pre-pin TF32 path with head -> quad
        assigned by ``head % 4`` instead of contiguous groups.
    """
    if mode == "resident_fold":
        return resident_fold_total(relu_by_head, weights)
    if mode == "dense_standard":
        return dense_standard_total(relu_by_head, weights)
    if mode == "plain_sum":
        total = 0.0
        for head in range(HEADS):
            total = fma32(float(relu_by_head[head]), weights[head], total)
        return total

    quads: list[list[int]] = [[] for _ in range(N_QUADS)]
    for head in range(HEADS):
        if mode == "interleaved_quads":
            quads[head % N_QUADS].append(head)
        else:
            quads[head // QUAD_HEADS].append(head)

    partials = [_quad_partial(relu_by_head, weights, quad) for quad in quads]
    return quad_reduce(partials)


def candidate_scores_model(
    q: list[list[list[int]]],
    w: list[list[float]],
    k_payload: list[list[int]],
    k_scale: list[float],
    blocks: list[list[int]],
    lens: list[int],
    lc: int,
    *,
    block_size: int = BLOCK_SIZE,
    mode: str = "resident_fold",
    mask: str = "candidate",
) -> list[list[float]]:
    """Reference model of the candidate-only score, vectorized by head.

    ``mask`` selects the validity contract:
      * ``candidate``: block >= 0, pos < length, pos < lc;
      * ``block_only``: only block >= 0 (a deliberately wrong variant).
    """
    rows = len(blocks)
    n_blocks = len(blocks[0]) if rows else 0
    width = n_blocks * block_size
    out = [[NEG_INF] * width for _ in range(rows)]
    if rows == 0 or width == 0:
        return out

    columns = len(k_payload)
    if len(k_scale) < columns:
        raise ValueError(
            f"k_scale has {len(k_scale)} entries, need at least {columns}"
        )
    for row in range(rows):
        q_row = q[row]
        w_row = w[row]
        block_row = blocks[row]
        length = lens[row]

        # Per-head dot products at every candidate slot.
        dots: list[list[int]] = []
        for head in range(HEADS):
            q_head = q_row[head]
            head_dots = [0] * width
            for slot in range(width):
                pos = _slot_position(block_row[slot // block_size], slot, block_size)
                if not _valid(block_row[slot // block_size], pos, length, lc, columns):
                    continue
                # Out-of-range blocks are masked above; guard the gather too.
                if pos < 0:
                    continue
                head_dots[slot] = _dot(q_head, k_payload[pos])
            dots.append(head_dots)

        for slot in range(width):
            block = block_row[slot // block_size]
            pos = _slot_position(block, slot, block_size)
            if mask == "block_only":
                valid = block >= 0
            else:
                valid = _valid(block, pos, length, lc, columns)
            if not valid:
                continue
            relu_by_head = [_relu(dots[head][slot]) for head in range(HEADS)]
            total = _weighted_quads(relu_by_head, w_row, mode)
            out[row][slot] = f32(total * f32(k_scale[pos]))
    return out


def candidate_scores_reference(
    q: list[list[list[int]]],
    w: list[list[float]],
    k_payload: list[list[int]],
    k_scale: list[float],
    blocks: list[list[int]],
    lens: list[int],
    lc: int,
    *,
    block_size: int = BLOCK_SIZE,
) -> list[list[float]]:
    """Second, loop-first reference; recomputes dots per candidate slot.

    The traversal is deliberately different from ``candidate_scores_model``:
    slots are the outer loop and every head dot is recomputed for that slot.
    The arithmetic contract is identical, so the two are expected to agree
    bit for bit.
    """
    rows = len(blocks)
    n_blocks = len(blocks[0]) if rows else 0
    width = n_blocks * block_size
    out = [[NEG_INF] * width for _ in range(rows)]
    if rows == 0 or width == 0:
        return out

    columns = len(k_payload)
    if len(k_scale) < columns:
        raise ValueError(
            f"k_scale has {len(k_scale)} entries, need at least {columns}"
        )
    for row in range(rows):
        block_row = blocks[row]
        length = lens[row]
        for slot in range(width):
            block = block_row[slot // block_size]
            pos = _slot_position(block, slot, block_size)
            if not _valid(block, pos, length, lc, columns) or pos < 0:
                continue
            relu_by_head = []
            for head in range(HEADS):
                acc = 0
                q_head = q[row][head]
                k_row = k_payload[pos]
                for dim in range(HEAD_DIM):
                    acc += q_head[dim] * k_row[dim]
                relu_by_head.append(_relu(acc))
            total = _weighted_quads(relu_by_head, w[row], "resident_fold")
            out[row][slot] = f32(total * f32(k_scale[pos]))
    return out


def candidate_scores_variant(
    q, w, k_payload, k_scale, blocks, lens, lc, *, block_size=BLOCK_SIZE,
    variant: str,
) -> list[list[float]]:
    """Deliberately wrong variants used to prove the checks have teeth."""
    if variant == "pre_relu_k_scale":
        return _scores_pre_relu_scale(
            q, w, k_payload, k_scale, blocks, lens, lc, block_size
        )
    if variant == "mask_only_block":
        return candidate_scores_model(
            q, w, k_payload, k_scale, blocks, lens, lc,
            block_size=block_size, mask="block_only",
        )
    if variant == "interleaved_quads":
        return candidate_scores_model(
            q, w, k_payload, k_scale, blocks, lens, lc,
            block_size=block_size, mode="interleaved_quads",
        )
    if variant == "plain_sum":
        return candidate_scores_model(
            q, w, k_payload, k_scale, blocks, lens, lc,
            block_size=block_size, mode="plain_sum",
        )
    raise ValueError(f"unknown variant: {variant}")


def _scores_pre_relu_scale(q, w, k_payload, k_scale, blocks, lens, lc, block_size):
    """Apply the K scale to the int32 dot before ReLU (known-wrong order)."""
    rows = len(blocks)
    n_blocks = len(blocks[0]) if rows else 0
    width = n_blocks * block_size
    out = [[NEG_INF] * width for _ in range(rows)]
    columns = len(k_payload)
    if len(k_scale) < columns:
        raise ValueError(
            f"k_scale has {len(k_scale)} entries, need at least {columns}"
        )
    for row in range(rows):
        for slot in range(width):
            block = blocks[row][slot // block_size]
            pos = _slot_position(block, slot, block_size)
            if not _valid(block, pos, lens[row], lc, columns) or pos < 0:
                continue
            scale = f32(k_scale[pos])
            relu_by_head = []
            for head in range(HEADS):
                acc = _dot(q[row][head], k_payload[pos])
                scaled = f32(float(acc) * scale)
                relu_by_head.append(max(0.0, scaled))
            total = _weighted_quads(relu_by_head, w[row], "resident_fold")
            out[row][slot] = total
    return out


def max_abs_error(
    a: list[list[float]], b: list[list[float]]
) -> tuple[float, int, int]:
    """Return (max abs diff over finite pairs, finite pairs, mask mismatches).

    NaN in either input is a hard error: a NaN score is always a defect and
    must not be absorbed into a mask-mismatch count. ``-inf`` versus finite is
    counted as a mask mismatch; ``-inf`` versus ``-inf`` is skipped.
    """
    worst = 0.0
    finite_pairs = 0
    mask_mismatch = 0
    for row_a, row_b in zip(a, b):
        for va, vb in zip(row_a, row_b):
            if math.isnan(va) or math.isnan(vb):
                raise ValueError("NaN in comparison inputs")
            a_fin = math.isfinite(va)
            b_fin = math.isfinite(vb)
            if a_fin != b_fin:
                mask_mismatch += 1
                continue
            if not a_fin:
                continue
            diff = abs(va - vb)
            worst = max(worst, diff)
            finite_pairs += 1
    return worst, finite_pairs, mask_mismatch


def bitwise_equal(a: list[list[float]], b: list[list[float]]) -> bool:
    """True iff shapes match and every cell has identical bits (incl. -inf)."""
    if len(a) != len(b):
        return False
    for row_a, row_b in zip(a, b):
        if len(row_a) != len(row_b):
            return False
        for va, vb in zip(row_a, row_b):
            ba = struct.pack("<f", va)
            bb = struct.pack("<f", vb)
            if ba != bb:
                return False
    return True


# ---------------------------------------------------------------------------
# Test inputs and checks
# ---------------------------------------------------------------------------


def toy_inputs(
    seed: int = 0,
    rows: int = 2,
    n_blocks: int = 4,
    lc: int = 61,
    lens: list[int] | None = None,
) -> dict:
    """Deterministic small-case inputs; block ids stay inside the request."""
    rnd = random.Random(seed)
    max_block = max(1, lc // BLOCK_SIZE)
    blocks = []
    for _ in range(rows):
        ids = rnd.sample(range(0, max_block), min(n_blocks, max_block))
        while len(ids) < n_blocks:
            ids.append(ids[-1])
        rnd.shuffle(ids)
        blocks.append(ids)
    columns = lc + 2 * BLOCK_SIZE
    return {
        "q": [
            [[rnd.randint(-128, 127) for _ in range(HEAD_DIM)] for _ in range(HEADS)]
            for _ in range(rows)
        ],
        "w": [
            [f32(rnd.uniform(-1.0, 1.0)) for _ in range(HEADS)]
            for _ in range(rows)
        ],
        "k_payload": [
            [rnd.randint(-128, 127) for _ in range(HEAD_DIM)]
            for _ in range(columns)
        ],
        "k_scale": [rnd.uniform(0.05, 2.0) for _ in range(columns)],
        "blocks": blocks,
        "lens": list(lens) if lens is not None else [lc] * rows,
        "lc": lc,
    }


def run_model(case: dict, **kwargs) -> list[list[float]]:
    return candidate_scores_model(
        case["q"], case["w"], case["k_payload"], case["k_scale"],
        case["blocks"], case["lens"], case["lc"], **kwargs,
    )


def run_reference(case: dict) -> list[list[float]]:
    return candidate_scores_reference(
        case["q"], case["w"], case["k_payload"], case["k_scale"],
        case["blocks"], case["lens"], case["lc"],
    )


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_int32_dot_bounds() -> None:
    bound = int32_dot_bound()
    _assert(bound == 2_097_152, f"unexpected dot bound {bound}")
    _assert(bound < 2 ** 31 - 1, "K=128 int8 dot must fit int32")


def test_model_matches_reference_bitwise() -> None:
    for seed in range(3):
        case = toy_inputs(seed=seed)
        model = run_model(case)
        reference = run_reference(case)
        _assert(
            bitwise_equal(model, reference),
            f"model and loop reference differ (seed={seed})",
        )


def test_invalid_columns_are_neg_inf() -> None:
    case = toy_inputs(seed=7, rows=2, n_blocks=5, lc=61)
    case["lens"][1] = 17
    out = run_model(case)
    block_size = BLOCK_SIZE
    for row in range(2):
        for slot in range(len(case["blocks"][0]) * block_size):
            block = case["blocks"][row][slot // block_size]
            pos = _slot_position(block, slot, block_size)
            valid = block >= 0 and pos < case["lens"][row] and pos < case["lc"]
            if not valid:
                _assert(
                    out[row][slot] == NEG_INF,
                    f"invalid slot {row},{slot} is not -inf",
                )
            else:
                _assert(
                    math.isfinite(out[row][slot]),
                    f"valid slot {row},{slot} is not finite",
                )


def test_partial_newest_block() -> None:
    # lc = 61: the block 7 positions 56..63 include 61..63 as invalid.
    case = toy_inputs(seed=11, rows=1, n_blocks=8, lc=61)
    case["blocks"][0] = [7, 6, 5, 4, 3, 2, 1, 0]
    out = run_model(case)
    width = 8 * BLOCK_SIZE
    for slot in range(width):
        pos = _slot_position(case["blocks"][0][slot // BLOCK_SIZE], slot, BLOCK_SIZE)
        if pos >= 61:
            _assert(out[0][slot] == NEG_INF, f"pos {pos} must be masked")


def test_lens_zero_and_small() -> None:
    case = toy_inputs(seed=13, rows=2, n_blocks=3, lc=64)
    case["lens"] = [0, 5]
    out = run_model(case)
    _assert(all(v == NEG_INF for v in out[0]), "lens=0 row must be all -inf")
    for slot in range(len(case["blocks"][1]) * BLOCK_SIZE):
        pos = _slot_position(case["blocks"][1][slot // BLOCK_SIZE], slot, BLOCK_SIZE)
        expected_inf = pos >= 5
        _assert(
            (out[1][slot] == NEG_INF) == expected_inf,
            f"lens=5 masking wrong at slot {slot}",
        )


def test_duplicate_blocks_equal_scores() -> None:
    case = toy_inputs(seed=17, rows=1, n_blocks=4, lc=64)
    case["blocks"][0] = [3, 3, 1, 0]
    out = run_model(case)
    # Slots 0..7 come from block 3 and slots 8..15 from the duplicate block 3;
    # each position appears twice with an identical score.
    for offset in range(BLOCK_SIZE):
        _assert(
            out[0][offset] == out[0][BLOCK_SIZE + offset],
            f"duplicate block slots differ at offset {offset}",
        )


def test_all_zero_q_scores_zero() -> None:
    case = toy_inputs(seed=19, rows=1, n_blocks=2, lc=32)
    case["q"] = [
        [[0 for _ in range(HEAD_DIM)] for _ in range(HEADS)]
        for _ in range(1)
    ]
    out = run_model(case)
    for slot in range(len(case["blocks"][0]) * BLOCK_SIZE):
        block = case["blocks"][0][slot // BLOCK_SIZE]
        pos = _slot_position(block, slot, BLOCK_SIZE)
        if pos < 32:
            _assert(out[0][slot] == 0.0, "zero q must produce zero score")


def test_negative_weights_are_supported() -> None:
    case = toy_inputs(seed=23, rows=1, n_blocks=2, lc=32)
    case["w"] = [[-0.75] * HEADS]
    out = run_model(case)
    finite = [v for v in out[0] if math.isfinite(v)]
    _assert(finite and any(v != 0.0 for v in finite), "negative weights lost")


def test_rows_or_width_zero() -> None:
    case = toy_inputs(seed=29, rows=0, n_blocks=2, lc=32)
    _assert(run_model(case) == [], "rows=0 must return empty")
    case = toy_inputs(seed=29, rows=1, n_blocks=0, lc=32)
    _assert(run_model(case) == [[]], "width=0 must return one empty row")


def test_pre_relu_k_scale_variant_detected() -> None:
    case = toy_inputs(seed=31, rows=1, n_blocks=4, lc=64)
    # Push the scale away from 1 so the wrong order changes the score.
    case["k_scale"] = [0.25 if i % 2 == 0 else 1.75 for i in range(len(case["k_scale"]))]
    good = run_model(case)
    bad = candidate_scores_variant(
        case["q"], case["w"], case["k_payload"], case["k_scale"],
        case["blocks"], case["lens"], case["lc"], variant="pre_relu_k_scale",
    )
    worst, pairs, masks = max_abs_error(good, bad)
    _assert(pairs > 0, "no finite pairs for the pre-ReLU variant")
    _assert(not bitwise_equal(good, bad), "pre-ReLU scale variant was not detected")
    _assert(worst > 0.5, f"pre-ReLU scale variant only differs by {worst}")


def test_mask_only_block_variant_detected() -> None:
    case = toy_inputs(seed=37, rows=1, n_blocks=4, lc=61)
    case["lens"] = [17]
    bad = candidate_scores_variant(
        case["q"], case["w"], case["k_payload"], case["k_scale"],
        case["blocks"], case["lens"], case["lc"], variant="mask_only_block",
    )
    leaked = 0
    for slot in range(len(case["blocks"][0]) * BLOCK_SIZE):
        pos = _slot_position(case["blocks"][0][slot // BLOCK_SIZE], slot, BLOCK_SIZE)
        if pos >= 17 and math.isfinite(bad[0][slot]):
            leaked += 1
    _assert(leaked > 0, "mask-only-block variant did not leak an invalid score")


def test_interleaved_quad_variant_detected() -> None:
    detected = False
    for seed in range(10):
        case = toy_inputs(seed=seed, rows=1, n_blocks=4, lc=64)
        good = run_model(case)
        bad = candidate_scores_variant(
            case["q"], case["w"], case["k_payload"], case["k_scale"],
            case["blocks"], case["lens"], case["lc"], variant="interleaved_quads",
        )
        if not bitwise_equal(good, bad):
            detected = True
            break
    _assert(detected, "interleaved quad grouping was not detected on 10 seeds")


def test_plain_sum_variant_detected() -> None:
    detected = False
    for seed in range(10):
        case = toy_inputs(seed=seed, rows=1, n_blocks=4, lc=64)
        good = run_model(case)
        bad = candidate_scores_variant(
            case["q"], case["w"], case["k_payload"], case["k_scale"],
            case["blocks"], case["lens"], case["lc"], variant="plain_sum",
        )
        if not bitwise_equal(good, bad):
            detected = True
            break
    _assert(detected, "plain fp32 head sum was not distinguished from quad TF32")


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def test_tf32_round_known_values() -> None:
    """Pin RNE at the 13-bit drop boundary, including ties and overflow."""
    cases = [
        (0x3F800000, 0x3F800000),  # 1.0 unchanged
        (0x3F801000, 0x3F800000),  # exactly half a quantum -> even (down)
        (0x3F803000, 0x3F804000),  # 1.5 quanta -> even (up)
        (0x3F805000, 0x3F804000),  # 2.5 quanta -> even (down)
        (0x3F800FFF, 0x3F800000),  # just below half a quantum
        (0xBF801000, 0xBF800000),  # negative half quantum -> even (down)
        (0x7F7FFFFF, 0x7F800000),  # largest finite rounds up to +inf
    ]
    for source, expected in cases:
        got = _bits(tf32_round(_from_bits(source)))
        _assert(
            got == expected,
            f"tf32_round(0x{source:08X}) = 0x{got:08X}, expected 0x{expected:08X}",
        )


def test_fma_backends_agree() -> None:
    if _LIBM_FMAF is None:
        raise AssertionError("libm fmaf is required for the backend comparison")
    rnd = random.Random(202)
    for _ in range(500):
        a = f32(rnd.uniform(-4.0, 4.0))
        b = f32(rnd.uniform(-4.0, 4.0))
        c = f32(rnd.uniform(-1.0e5, 1.0e5))
        libm = fma32(a, b, c, backend="libm")
        exact = fma32(a, b, c, backend="fraction")
        _assert(
            _bits(libm) == _bits(exact),
            f"fma backends differ for ({a}, {b}, {c}): {libm} vs {exact}",
        )


def test_fma_vs_separate_rounding_diverges() -> None:
    rnd = random.Random(303)
    for _ in range(20000):
        a = f32(rnd.uniform(-1.0, 1.0))
        b = f32(rnd.uniform(-1.0, 1.0))
        c = f32(rnd.uniform(-1.0e4, 1.0e4))
        fused = fma32(a, b, c)
        separate = f32(c + f32(a * b))
        if _bits(fused) != _bits(separate):
            return
    raise AssertionError("no fused-vs-separate divergence found in 20000 triples")


def test_quad_reduce_micro() -> None:
    """Pin the cross-quad order and the TF32 rounding inside the reduction."""
    # Sequential order absorbs both +1s into the 2^24 magnitudes before the
    # -2^24 cancels, so the result is 0.0. A pairwise tree cancels first and
    # keeps one +1, giving 1.0; the order is therefore observable.
    partials = [float(2 ** 24), 1.0, 1.0, -float(2 ** 24)]
    _assert(
        _bits(quad_reduce(partials)) == _bits(0.0),
        "sequential cross-quad order is not the modeled one",
    )
    _assert(
        _bits(quad_reduce(partials, pairwise=True)) == _bits(1.0),
        "pairwise control did not expose the order difference",
    )
    # Hand-computed TF32 rounding inside the reduction:
    #   1 + 2^-11 (tie) -> 1.0;  1 + 3*2^-11 (tie) -> 1 + 2^-9.
    rounded_case = [
        _from_bits(0x3F801000),
        _from_bits(0x3F803000),
        0.0,
        0.0,
    ]
    expected = 2.0 + 2.0 ** -9
    _assert(
        _bits(quad_reduce(rounded_case)) == _bits(expected) == 0x40002000,
        "quad-reduce rounding does not match the hand-computed value",
    )
    _assert(
        _bits(tf32_round(_from_bits(0x3F803000))) == 0x3F804000,
        "quad partial TF32 rounding is wrong",
    )


def test_padded_blocks_are_neg_inf() -> None:
    case = toy_inputs(seed=41, rows=2, n_blocks=6, lc=64)
    case["blocks"][0] = [-1, 2, -1, 5, 1, -1]
    case["lens"][0] = 63
    model = run_model(case)
    reference = run_reference(case)
    _assert(bitwise_equal(model, reference), "padded-row model/reference differ")
    for slot in range(6 * BLOCK_SIZE):
        block = case["blocks"][0][slot // BLOCK_SIZE]
        pos = _slot_position(block, slot, BLOCK_SIZE)
        if block < 0:
            _assert(
                model[0][slot] == NEG_INF,
                f"padded block slot {slot} is not -inf",
            )
        elif pos < 63:
            _assert(
                math.isfinite(model[0][slot])
                and not math.isnan(model[0][slot]),
                f"valid slot {slot} is not a finite score",
            )


def test_reference_matches_masked_rows() -> None:
    case = toy_inputs(seed=43, rows=2, n_blocks=5, lc=61)
    case["blocks"] = [[-1, 0, 7, 3, -1], [2, -1, 6, 1, 4]]
    case["lens"] = [37, 61]
    _assert(
        bitwise_equal(run_model(case), run_reference(case)),
        "model and reference differ on masked rows",
    )


def test_weights_are_fp32_rounded() -> None:
    for seed in range(3):
        case = toy_inputs(seed=seed)
        for row in case["w"]:
            for value in row:
                _assert(
                    _bits(value) == _bits(f32(value)),
                    "test weight is not an fp32 value",
                )
    _assert(
        f32(0.1) != 0.1,
        "0.1 must not be exactly representable in fp32 (rounding is required)",
    )


def test_max_abs_error_rejects_nan() -> None:
    cases = [
        ([[float("nan")]], [[1.0]]),
        ([[1.0]], [[float("nan")]]),
        ([[float("nan")]], [[float("nan")]]),
    ]
    for a, b in cases:
        try:
            max_abs_error(a, b)
        except ValueError as exc:
            _assert("NaN" in str(exc), f"unexpected message: {exc}")
            continue
        raise AssertionError("max_abs_error accepted a NaN input")
    _, pairs, masks = max_abs_error([[NEG_INF]], [[1.0]])
    _assert(pairs == 0 and masks == 1, "finite/-inf must be a mask mismatch")
    _, pairs, masks = max_abs_error([[NEG_INF]], [[NEG_INF]])
    _assert(pairs == 0 and masks == 0, "-inf/-inf must be skipped")


def test_k_scale_length_rejected() -> None:
    case = toy_inputs(seed=47, rows=1, n_blocks=2, lc=32)
    case["k_scale"] = case["k_scale"][:-1]
    for name, fn in (("model", run_model), ("reference", run_reference)):
        try:
            fn(case)
        except ValueError as exc:
            _assert("k_scale" in str(exc), f"unexpected message: {exc}")
            continue
        raise AssertionError(f"{name} accepted a short k_scale vector")


TESTS = [
    test_int32_dot_bounds,
    test_model_matches_reference_bitwise,
    test_invalid_columns_are_neg_inf,
    test_partial_newest_block,
    test_lens_zero_and_small,
    test_duplicate_blocks_equal_scores,
    test_all_zero_q_scores_zero,
    test_negative_weights_are_supported,
    test_rows_or_width_zero,
    test_pre_relu_k_scale_variant_detected,
    test_mask_only_block_variant_detected,
    test_interleaved_quad_variant_detected,
    test_plain_sum_variant_detected,
    test_tf32_round_known_values,
    test_fma_backends_agree,
    test_fma_vs_separate_rounding_diverges,
    test_quad_reduce_micro,
    test_padded_blocks_are_neg_inf,
    test_reference_matches_masked_rows,
    test_weights_are_fp32_rounded,
    test_max_abs_error_rejects_nan,
    test_k_scale_length_rejected,
]


def main() -> int:
    failures = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures += 1
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(TESTS) - failures}/{len(TESTS)} checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
