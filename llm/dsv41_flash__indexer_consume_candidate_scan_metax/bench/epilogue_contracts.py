#!/usr/bin/env python3
"""Pinned epilogue contracts for the installed C500 deep_gemm MQA routes.

Round 4 compared the candidate against a dense KV128 "Standard" model with
contiguous 8-head quads and RNE TF32 rounding. The coordinator's skeptical
re-check showed that the route was never pinned. Pinning it on 2026-12-14
(`DG_MQA_POLICY_DEBUG=1`) gives:

* H32 / SKV = 131,072 -> ``route=resident_kv256 block_kv=256`` (the shared
  ``mqa_logits_q_shared_b_resident_kv384`` K16 body);
* H32 / SKV = 4,096  -> ``route=merged block_kv=128`` (dense KV128 Standard).

Reading the installed headers gives the two arithmetic contracts:

**resident KV256 packed fold** (``xcore1600_mqa_logits_resident_kv384.hpp``,
K16 branch, plus ``mqa_reduce.hpp::mqa_quad_reduce_tf32_fold``): per lane
quad ``q`` (0..3) and fragment ``n`` (0..1), the head index is
``n*16 + q*4 + i``. Two fp32 FMA chains of four heads are formed:

* ``p0`` over ``(n=0,i=0), (n=0,i=2), (n=1,i=0), (n=1,i=2)``;
* ``p1`` over ``(n=0,i=1), (n=0,i=3), (n=1,i=1), (n=1,i=3)``.

Both partials are converted to TF32 (truncation) and the eight values (4
quads x 2) are folded in one MMA k-accumulation with fp32 accumulation.

**dense KV128 Standard** (``dense_kv128.hpp`` Standard branch plus
``mqa_reduce.hpp::mqa_quad_reduce_tf32(FLOAT2)``): per lane quad ``q`` one
sequential fp32 FMA chain over the eight heads
``q*4+0..3, 16+q*4+0..3`` (the ``m``/``e`` loop order); the partial is
converted to TF32 (truncation), and the four quad partials are summed in
fp32.

The module is stdlib-only. The deployed operator remains the authority; this
model is validated by ``scripts/epilogue_probe.py`` against the installed
baseline (max abs <= one fp32 ulp on the sampled cells).
"""
from __future__ import annotations

import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from correctness import (  # noqa: E402
    dense_standard_total,
    f32,
    fma32,
    resident_fold_partials,
    resident_fold_total,
    tf32_trunc,
)

HEADS = 32
N_QUADS = 4


def _relu(scores) -> list[float]:
    if len(scores) != HEADS:
        raise ValueError(f"expected {HEADS} head scores, got {len(scores)}")
    return [float(max(0, int(score))) for score in scores]


def _check_weights(weights) -> None:
    if len(weights) != HEADS:
        raise ValueError(f"expected {HEADS} weights, got {len(weights)}")


def legacy_contiguous_rne_total(scores, weights) -> float:
    """The round-4 model: contiguous 8-head quads, pair FMA, RNE TF32.

    Kept only to demonstrate that the pre-pin contract was different; it must
    not be used as the Gate 1 oracle.
    """
    from correctness import tf32_round

    _check_weights(weights)
    relu = _relu(scores)
    partials = []
    for quad in range(N_QUADS):
        partial = 0.0
        for pair in range(4):
            first = quad * 8 + pair * 2
            second = first + 1
            inner = fma32(relu[second], float(weights[second]), partial)
            partial = fma32(relu[first], float(weights[first]), inner)
        partials.append(tf32_round(partial))
    total = 0.0
    for partial in partials:
        total = f32(total + partial)
    return total


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def self_test() -> int:
    checks = 0
    failures = 0

    def check(name: str, condition: bool) -> None:
        nonlocal checks, failures
        checks += 1
        if condition:
            print(f"PASS {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    # Truncation vs RNE differs by one TF32 ulp on this value: 1 + 7*2^-12
    # is 1.75 TF32 ulps above 1.0, so truncation keeps the first ulp while
    # RNE moves to the second.
    value = f32(1.0 + 7.0 * 2.0 ** -12)
    check("trunc_drops_low_bits", tf32_trunc(value) == f32(1.0 + 2.0 ** -10))
    from correctness import tf32_round
    check("rne_rounds_up_low_bits", tf32_round(value) == f32(1.0 + 2.0 ** -9))
    check("trunc_keeps_negative", tf32_trunc(-value) == -f32(1.0 + 2.0 ** -10))

    # Dense Standard groups q*4+i and 16+q*4+i; resident splits them into
    # p0 (i even) and p1 (i odd). Construct a case where the grouping shows.
    scores = [0] * HEADS
    weights = [0.0] * HEADS
    for head in range(HEADS):
        scores[head] = head + 1
        weights[head] = 1.0
    dense = dense_standard_total(scores, weights)
    resident = resident_fold_total(scores, weights)
    legacy = legacy_contiguous_rne_total(scores, weights)
    check("dense_runs", dense > 0)
    check("resident_runs", resident > 0)
    check("legacy_runs", legacy > 0)

    # A cancellation-heavy deterministic case makes the head grouping
    # observable (the two routes round different 4/8-head partials).
    split_scores = [((h * 37 + 1) * 1_234_567) % 100_003 + 1 for h in range(HEADS)]
    split_weights = [
        ((-1) ** h) * (1.0 + (h % 5) * 2.0 ** -12) for h in range(HEADS)
    ]
    check(
        "grouping_is_observable",
        dense_standard_total(split_scores, split_weights)
        != resident_fold_total(split_scores, split_weights),
    )

    # All-positive scores make every partial exact in fp32 up to TF32
    # truncation; the dense and resident totals then equal the same integer
    # sum (the exact sum of 1..32) if no truncation were applied.
    exact_sum = float(sum(range(1, 33)))
    check("dense_close_to_exact", abs(dense - exact_sum) <= 4 * 2.0 ** -3)
    check("resident_close_to_exact", abs(resident - exact_sum) <= 4 * 2.0 ** -3)

    # FMA chain order: a single-head difference must move a partial by one
    # fused product, not by a rounded product.
    scores2 = list(scores)
    scores2[0] = 1 << 20
    check(
        "dense_depends_on_head0",
        dense_standard_total(scores2, weights) != dense,
    )
    check(
        "resident_depends_on_head0",
        resident_fold_total(scores2, weights) != resident,
    )

    # Fold order variants agree at this precision on ordinary values.
    check(
        "fold_orders_agree",
        resident_fold_total(scores, weights, order="sequential")
        == resident_fold_total(scores, weights, order="pairwise"),
    )

    # Reject malformed inputs.
    for bad in ([0] * 31, [0] * 33):
        try:
            dense_standard_total(bad, weights)
        except ValueError:
            check(f"reject_{len(bad)}_scores", True)
        else:
            check(f"reject_{len(bad)}_scores", False)
    try:
        resident_fold_total(scores, [1.0] * 31)
    except ValueError:
        check("reject_short_weights", True)
    else:
        check("reject_short_weights", False)
    try:
        resident_fold_total(scores, weights, order="bogus")
    except ValueError:
        check("reject_bad_order", True)
    else:
        check("reject_bad_order", False)

    print(f"{checks - failures}/{checks} epilogue contract checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(self_test())
