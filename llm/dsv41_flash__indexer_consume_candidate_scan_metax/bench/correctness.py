#!/usr/bin/env python3
"""CPU reference model for the candidate-only int8 consume score.

This module models the contraction that the deployed MetaX consume path
performs with ``deep_gemm.int8_mqa_logits`` on the four ratio-1 consumer
layers, but only at the published candidate columns:

  * per-head int8 dot with exact int32 accumulation (K = 128);
  * exact integer ReLU before the head weight;
  * fp32 weighted accumulation inside four contiguous head quads;
  * TF32 rounding of each quad partial, then an fp32 cross-quad sum;
  * the per-position K scale applied once, after the head sum;
  * ``-inf`` at every invalid candidate column.

The arithmetic here is a model of the installed-wheel headers
(``mqa_dtype_policy.hpp``, ``mqa_epilogue.hpp``, ``mqa_reduce.hpp``,
``nonpaged/dense_kv128.hpp``) whose hashes are recorded in ``docs/run_log.md``.
The deployed operator remains the authority; the GPU gate measures the error
between this model and the live operator and freezes the tolerance from that
measurement. No performance number is produced here.

The module uses only the Python standard library so it runs on a CPU-only
host. Inputs are plain nested lists; ``blocks`` is ``[rows][n]`` with ``-1``
padding, ``lens`` is ``[rows]``, and ``lc`` is the request-level visible
compressed length used by the candidate-width gate. A single request is
assumed (flat column == position), matching the production ``long1`` case.
"""
from __future__ import annotations

import math
import random
import struct
import sys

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


def _weighted_quads(
    relu_by_head: list[int],
    weights: list[float],
    mode: str,
) -> float:
    """Combine per-head ReLU values with the head weights.

    mode selects the arithmetic contract:
      * ``quad_tf32``: contiguous quads of eight heads, fp32 within a quad,
        TF32-rounded partials summed in fp32 cross-quad;
      * ``plain_sum``: sequential fp32 over all heads, no TF32;
      * ``interleaved_quads``: the same TF32 path with head -> quad assigned
        by ``head % 4`` instead of contiguous groups.
    """
    if mode == "plain_sum":
        total = 0.0
        for head in range(HEADS):
            total = f32(total + f32(float(relu_by_head[head]) * weights[head]))
        return total

    quads: list[list[int]] = [[] for _ in range(N_QUADS)]
    for head in range(HEADS):
        if mode == "interleaved_quads":
            quads[head % N_QUADS].append(head)
        else:
            quads[head // QUAD_HEADS].append(head)

    total = 0.0
    for quad in quads:
        partial = 0.0
        for head in quad:
            partial = f32(partial + f32(float(relu_by_head[head]) * weights[head]))
        total = f32(total + tf32_round(partial))
    return total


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
    mode: str = "quad_tf32",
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
            scale = f32(k_scale[pos]) if pos < len(k_scale) else 0.0
            out[row][slot] = f32(total * scale)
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
            total = 0.0
            for quad in range(N_QUADS):
                partial = 0.0
                for head in range(quad * QUAD_HEADS, (quad + 1) * QUAD_HEADS):
                    partial = f32(
                        partial + f32(float(relu_by_head[head]) * w[row][head])
                    )
                total = f32(total + tf32_round(partial))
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
            total = _weighted_quads(relu_by_head, w[row], "quad_tf32")
            out[row][slot] = total
    return out


def max_abs_error(
    a: list[list[float]], b: list[list[float]]
) -> tuple[float, int, int]:
    """Return (max abs diff over finite pairs, finite pairs, mask mismatches).

    ``-inf`` and finite cells are counted as mask mismatches; NaN propagates
    into the maximum.
    """
    worst = 0.0
    finite_pairs = 0
    mask_mismatch = 0
    for row_a, row_b in zip(a, b):
        for va, vb in zip(row_a, row_b):
            a_fin = math.isfinite(va)
            b_fin = math.isfinite(vb)
            if a_fin != b_fin:
                mask_mismatch += 1
                continue
            if not a_fin:
                continue
            if math.isnan(va) or math.isnan(vb):
                return float("nan"), finite_pairs, mask_mismatch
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
        "w": [[rnd.uniform(-1.0, 1.0) for _ in range(HEADS)] for _ in range(rows)],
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
