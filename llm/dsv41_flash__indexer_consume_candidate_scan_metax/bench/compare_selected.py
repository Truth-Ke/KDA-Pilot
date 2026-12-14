#!/usr/bin/env python3
"""Comparator core for the candidate-only consume score.

The deployed full-width score and the candidate score are compared in three
layers:

  * mask: every invalid candidate column must be exactly ``-inf`` and no cell
    may be NaN;
  * per-cell: valid cells are compared with ``atol``/``rtol`` against the
    baseline gathered at the same candidate columns;
  * multiset: the sorted finite candidate-view scores per row must match the
    baseline's within the same envelope, so a distribution-level drift cannot
    hide behind per-cell passes.

The module is stdlib-only and accepts lists or row objects exposing
``tolist()`` (the adapter passes torch rows without materializing the whole
tensor). ``--self-test`` proves the comparator can fail.
"""
from __future__ import annotations

import math
import sys


def _row_list(row) -> list[float]:
    if hasattr(row, "tolist"):
        return row.tolist()
    return list(row)


def _mask_list(row) -> list[bool]:
    if hasattr(row, "tolist"):
        return [bool(v) for v in row.tolist()]
    return [bool(v) for v in row]


def _within(value: float, reference: float, atol: float, rtol: float) -> bool:
    diff = abs(value - reference)
    if diff <= atol:
        return True
    scale = abs(reference)
    return scale > 0.0 and diff <= rtol * scale


def compare_candidate_scores(
    reference_rows,
    candidate_rows,
    valid_rows,
    *,
    atol: float,
    rtol: float,
    check_multiset: bool = True,
) -> dict:
    """Compare gathered baseline rows against candidate rows.

    Returns ``{"ok", "max_abs", "max_rel", "invalid_violations", "nan",
    "multiset_mismatches", "cells", "message"}``.
    """
    if len(reference_rows) != len(candidate_rows):
        return {
            "ok": False,
            "max_abs": math.inf,
            "max_rel": math.inf,
            "invalid_violations": 0,
            "nan": 0,
            "multiset_mismatches": 0,
            "cells": 0,
            "message": (
                f"row count mismatch: reference={len(reference_rows)} "
                f"candidate={len(candidate_rows)}"
            ),
        }

    max_abs = 0.0
    max_rel = 0.0
    invalid_violations = 0
    nan_count = 0
    cells = 0
    multiset_mismatches = 0
    tolerance_failures = 0
    messages = []

    for row_index, (ref_row, cand_row, valid_row) in enumerate(
        zip(reference_rows, candidate_rows, valid_rows)
    ):
        ref_values = _row_list(ref_row)
        cand_values = _row_list(cand_row)
        valid = _mask_list(valid_row)
        if not (len(ref_values) == len(cand_values) == len(valid)):
            return {
                "ok": False,
                "max_abs": math.inf,
                "max_rel": math.inf,
                "invalid_violations": invalid_violations,
                "nan": nan_count,
                "multiset_mismatches": multiset_mismatches,
                "cells": cells,
                "message": f"row {row_index} length mismatch",
            }

        ref_finite = []
        cand_finite = []
        for value, reference, is_valid in zip(
            cand_values, ref_values, valid
        ):
            if math.isnan(value) or math.isnan(reference):
                nan_count += 1
                continue
            if not is_valid:
                if value != float("-inf"):
                    invalid_violations += 1
                continue
            if not math.isfinite(value):
                invalid_violations += 1
                continue
            if not math.isfinite(reference):
                invalid_violations += 1
                continue
            cells += 1
            diff = abs(value - reference)
            max_abs = max(max_abs, diff)
            scale = abs(reference)
            rel = diff / scale if scale > 0.0 else diff
            max_rel = max(max_rel, rel)
            if not _within(value, reference, atol, rtol):
                tolerance_failures += 1
                if len(messages) < 4:
                    messages.append(
                        f"row {row_index} cell exceeds tolerance: "
                        f"candidate={value!r} reference={reference!r}"
                    )
            ref_finite.append(reference)
            cand_finite.append(value)

        if check_multiset:
            ref_finite.sort()
            cand_finite.sort()
            if len(ref_finite) != len(cand_finite):
                multiset_mismatches += abs(len(ref_finite) - len(cand_finite))
            else:
                for ref_value, cand_value in zip(ref_finite, cand_finite):
                    if not _within(cand_value, ref_value, atol, rtol):
                        multiset_mismatches += 1
                        break

    ok = (
        invalid_violations == 0
        and nan_count == 0
        and multiset_mismatches == 0
        and tolerance_failures == 0
    )
    if ok:
        message = "OK"
    elif messages:
        message = "; ".join(messages[:4])
    else:
        message = "comparison failed"
    return {
        "ok": ok,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "invalid_violations": invalid_violations,
        "nan": nan_count,
        "multiset_mismatches": multiset_mismatches,
        "tolerance_failures": tolerance_failures,
        "cells": cells,
        "message": message,
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def self_test() -> int:
    inf = float("-inf")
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

    exact = compare_candidate_scores(
        [[1.0, 2.0, inf]], [[1.0, 2.0, inf]], [[True, True, False]],
        atol=1e-3, rtol=1e-3,
    )
    check("exact_pass", exact["ok"])

    tolerant = compare_candidate_scores(
        [[1.0, 2.0]], [[1.05, 2.0]], [[True, True]], atol=0.1, rtol=1e-3,
    )
    check("atol_pass", tolerant["ok"])

    invalid = compare_candidate_scores(
        [[1.0, 2.0]], [[1.0, 0.5]], [[True, False]], atol=0.1, rtol=1e-3,
    )
    check("invalid_mask_fail", not invalid["ok"] and invalid["invalid_violations"] == 1)

    nan_case = compare_candidate_scores(
        [[1.0]], [[float("nan")]], [[True]], atol=0.1, rtol=1e-3,
    )
    check("nan_fail", not nan_case["ok"] and nan_case["nan"] == 1)

    multiset = compare_candidate_scores(
        [[1.0, 2.0]], [[1.0, 3.0]], [[True, True]], atol=0.1, rtol=1e-3,
    )
    check(
        "multiset_fail",
        not multiset["ok"] and multiset["multiset_mismatches"] >= 1,
    )

    poisoned = compare_candidate_scores(
        [[1.0]], [[float("nan")]], [[True]], atol=0.1, rtol=1e-3,
    )
    check("poison_detected", not poisoned["ok"])

    unequal_rows = compare_candidate_scores(
        [[1.0]], [], [], atol=0.1, rtol=1e-3,
    )
    check("row_count_fail", not unequal_rows["ok"])

    print(f"{checks - failures}/{checks} comparator checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(self_test())
    print("use --self-test; this module is a library for bench/adapter.py")
    sys.exit(0)
