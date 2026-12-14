#!/usr/bin/env python3
"""CPU tests for the kernel's pinned fold association and head split tree.

The Triton kernel cannot be imported on a CPU-only host. These tests cover the
three checkable pieces:

* an adversarial wide-exponent tuple where the model's sequential eight-add
  fold differs from a grouped ``(p0 + p1)`` fold by 2,048 absolute;
* the contract mirror (``solution/contract.py``) agrees with the model;
* a pure-Python replay of the kernel's ``reshape``/``split`` tree, asserting
  every extracted leaf is the intended ``head = fragment*16 + quad*4 + i``;
* static source checks that the FOLD_EPI branch has no ``tl.sum``, uses two
  separate ``total = total +`` adds, and computes the dot in ``[BN, H]``
  orientation.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
TASK_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(TASK_DIR / "solution"))

import contract  # noqa: E402
import correctness as core  # noqa: E402

KERNEL = TASK_DIR / "solution" / "candidate_scores.py"


def _adversarial_case():
    rnd = random.Random(3)
    scores = [rnd.randint(1, 2_000_000) for _ in range(32)]
    weights = [
        rnd.uniform(-1.0, 1.0) * (10.0 ** rnd.uniform(-9.0, 6.0))
        for _ in range(32)
    ]
    return scores, weights


def _sequential(partials):
    total = 0.0
    for value in partials:
        total = core.f32(total + value)
    return total


def _grouped(partials):
    total = 0.0
    for index in range(0, len(partials), 2):
        total = core.f32(
            total + core.f32(partials[index] + partials[index + 1])
        )
    return total


def _split2(value):
    """Split the last size-2 axis of a nested list, mirroring tl.split."""
    if isinstance(value[0], list):
        left, right = zip(*(_split2(item) for item in value))
        return list(left), list(right)
    return value[0], value[1]


def _reshape_q(value):
    """[n][q=0..3] -> [n][q_hi][q_lo] with q = q_hi*2 + q_lo."""
    return [
        [[row[0], row[1]], [row[2], row[3]]]
        for row in value
    ]


def _split_tree_mapping():
    grid = [
        [
            [
                [fragment * 16 + quad * 4 + i_hi * 2 + i_lo
                 for i_lo in range(2)]
                for i_hi in range(2)
            ]
            for quad in range(4)
        ]
        for fragment in range(2)
    ]
    lo0, lo1 = _split2(grid)
    i0, i2 = _split2(lo0)
    i1, i3 = _split2(lo1)
    leaves = {}
    for name, tensor in (("i0", i0), ("i1", i1), ("i2", i2), ("i3", i3)):
        reshaped = _reshape_q(tensor)
        q_lo0, q_lo1 = _split2(reshaped)
        q0, q2 = _split2(q_lo0)
        q1, q3 = _split2(q_lo1)
        for quad, pair in ((0, q0), (1, q1), (2, q2), (3, q3)):
            n0, n1 = _split2(pair)
            leaves[f"{name}q{quad}n0"] = n0
            leaves[f"{name}q{quad}n1"] = n1
    return leaves


def main() -> int:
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

    scores, weights = _adversarial_case()
    partials = core.resident_fold_partials(scores, weights)
    sequential = _sequential(partials)
    grouped = _grouped(partials)
    check("adversarial_fold_orders_differ", sequential != grouped)
    check(
        "model_uses_sequential_fold",
        core.resident_fold_total(scores, weights) == sequential,
    )
    check(
        "contract_uses_sequential_fold",
        contract.epilogue_cpu(scores, weights, 1.0)
        == core.f32(sequential),
    )

    leaves = _split_tree_mapping()
    expected = {
        "i0q0n0": 0, "i0q0n1": 16,
        "i2q0n0": 2, "i2q0n1": 18,
        "i1q0n0": 1, "i1q0n1": 17,
        "i3q0n0": 3, "i3q0n1": 19,
        "i0q3n0": 12, "i0q3n1": 28,
        "i2q3n0": 14, "i2q3n1": 30,
        "i1q3n0": 13, "i1q3n1": 29,
        "i3q3n0": 15, "i3q3n1": 31,
    }
    check("split_tree_all_leaves", len(leaves) == 32)
    check(
        "split_tree_mapping",
        all(leaves[name] == value for name, value in expected.items()),
    )
    check(
        "split_tree_covers_all_heads",
        sorted(leaves.values()) == list(range(32)),
    )

    source = KERNEL.read_text(encoding="utf-8")
    fold_start = source.index("def _resident_fold")
    fold_end = source.index("def _candidate_row", fold_start)
    fold_source = source[fold_start:fold_end]
    check("fold_helper_has_no_tl_sum", "tl.sum" not in fold_source)
    check(
        "fold_helper_sequential_p0",
        "total = total + _tf32_trunc(p0)" in fold_source,
    )
    check(
        "fold_helper_sequential_p1",
        "total = total + _tf32_trunc(p1)" in fold_source,
    )
    check("fold_helper_no_grouped_pair", "p0 + p1" not in fold_source)
    check(
        "fold_branch_calls_pinned_helper",
        "total = _resident_fold(relu, W, wrow, H, BN)" in source,
    )
    check(
        "dot_orientation_bn_h",
        "tl.dot(k, tl.trans(q)" in source,
    )
    check("kernel_has_sorted_blocks", "SB," in source and "SIDX," in source)
    check("kernel_has_bm_group", "BM: tl.constexpr" in source)
    check(
        "kernel_stores_to_original_slot",
        "tl.store(OUT + row.to(tl.int64) * width + slot, score, mask=sb_mask)"
        in source,
    )
    check(
        "kernel_masks_padding_and_slot",
        "block >= 0" in source and "tl.where(valid, score, float(\"-inf\"))" in source,
    )

    print(f"{checks - failures}/{checks} kernel-fold checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
