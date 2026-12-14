#!/usr/bin/env python3
"""Validate and freeze the standalone benchmark workload set.

``bench/workloads.json`` is the source of truth for the standalone A/B. It is
derived from the frozen M grid in ``docs/gap0.md`` and must not drift without
deleting old results and remeasuring both sides. This validator enforces:

  * the exact 13-row id set and uniqueness;
  * the required schema (shapes, dtypes, strides, scalars, tolerance, seed);
  * the candidate-width/gate arithmetic (`2 * candidate_width <= lc` for
    candidate rows, the strict complement for fallback rows);
  * fallback/headline consistency and the conditional 2 GiB row;
  * the frozen sha256 recorded in ``docs/benchmark_method.md``.

The module is stdlib-only and CPU-only. ``--self-test`` applies deliberate
mutations and requires every one of them to be rejected.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

EXPECTED_ROWS = {
    "tail_lc131k_m1024_b512m": {
        "rows": 1024, "lc_min": 131072, "lc_max": 131072,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": True, "reduction": 8.0,
    },
    "tail_lc131k_m4096_b2g": {
        "rows": 4096, "lc_min": 131072, "lc_max": 131072,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": False, "reduction": 8.0,
    },
    "chunk_late_ramp_m1024": {
        "rows": 1024, "lc_min": 122705, "lc_max": 131072,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": True, "reduction": 7.83,
    },
    "chunk_first_elig_ramp_m1024": {
        "rows": 1024, "lc_min": 25105, "lc_max": 33472,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": True, "reduction": 1.79,
    },
    "chunk_aggregate_8k": {
        "rows": 131072, "lc_min": 1, "lc_max": 131072,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": True, "reduction": 4.19,
    },
    "boundary_lc32768_m4096": {
        "rows": 4096, "lc_min": 32768, "lc_max": 32768,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": False, "reduction": 2.0,
    },
    "boundary_below_lc32767": {
        "rows": 4096, "lc_min": 32767, "lc_max": 32767,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": True, "headline": False, "reduction": 1.0,
    },
    "fallback_lc15360": {
        "rows": 15360, "lc_min": 15360, "lc_max": 15360,
        "n_blocks": 1920, "candidate_width": 15360,
        "fallback": True, "headline": False, "reduction": 1.0,
    },
    "fallback_8k_tail_lc8384": {
        "rows": 2539, "lc_min": 8384, "lc_max": 8384,
        "n_blocks": 1048, "candidate_width": 8384,
        "fallback": True, "headline": False, "reduction": 1.0,
    },
    "edge_m1_lc131k": {
        "rows": 1, "lc_min": 131072, "lc_max": 131072,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": False, "reduction": 8.0,
    },
    "edge_short_rows_lc131k": {
        "rows": 8368, "lc_min": 1, "lc_max": 131072,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": False, "reduction": 8.0,
    },
    "edge_partial_newest_block": {
        "rows": 64, "lc_min": 131069, "lc_max": 131069,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": False, "reduction": 8.0,
    },
    "edge_padded_blocks": {
        "rows": 64, "lc_min": 4096, "lc_max": 131072,
        "n_blocks": 2048, "candidate_width": 16384,
        "fallback": False, "headline": False, "reduction": 1.0,
    },
}

EXPECTED_IDS = [
    "tail_lc131k_m1024_b512m",
    "tail_lc131k_m4096_b2g",
    "chunk_late_ramp_m1024",
    "chunk_first_elig_ramp_m1024",
    "chunk_aggregate_8k",
    "boundary_lc32768_m4096",
    "boundary_below_lc32767",
    "fallback_lc15360",
    "fallback_8k_tail_lc8384",
    "edge_m1_lc131k",
    "edge_short_rows_lc131k",
    "edge_partial_newest_block",
    "edge_padded_blocks",
]

REQUIRED_ROW_KEYS = {
    "id", "production", "headline", "function", "geometry", "aggregate",
    "fallback", "shapes", "dtypes", "strides", "scalars", "atol", "rtol",
    "seed",
}
REQUIRED_SHAPE_KEYS = {
    "rows", "lc_min", "lc_max", "heads", "dim", "topk_blocks", "block_size",
    "n_blocks", "candidate_width",
}
REQUIRED_DTYPE_KEYS = {
    "q", "k", "k_scale", "weights", "logits", "blocks", "lens",
}
REQUIRED_STRIDE_KEYS = {
    "q", "k", "k_scale", "lens", "weights", "blocks", "out",
}
REQUIRED_SCALAR_KEYS = {
    "lc", "block_size", "candidate_width", "reduction",
}

HEADLINE_FALLBACK_MESSAGE = "a fallback row must not be headline"
TWO_GIB = 2147483648
FIVE_HUNDRED_TWELVE_MIB = 536870912
EXPECTED_BUDGETS = {FIVE_HUNDRED_TWELVE_MIB, TWO_GIB}
EXPECTED_BLOCK_SIZE = 8
EXPECTED_HEADS = 32
EXPECTED_DIM = 128
EXPECTED_TOPK_BLOCKS = 2048


class WorkloadError(ValueError):
    """Raised when the workload set violates its frozen contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_sha_from_doc(doc_path: Path) -> str:
    text = doc_path.read_text(encoding="utf-8")
    match = re.search(r"Frozen workload sha256:\s*`([0-9a-f]{64})`", text)
    if not match:
        raise WorkloadError(
            f"no frozen workload sha256 line found in {doc_path}"
        )
    return match.group(1)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise WorkloadError(message)


def _check_row_shape(row: dict, where: str) -> None:
    shapes = row["shapes"]
    _require(isinstance(shapes, dict), f"{where}: shapes must be an object")
    missing = REQUIRED_SHAPE_KEYS - set(shapes)
    _require(not missing, f"{where}: shapes missing {sorted(missing)}")
    for key in REQUIRED_SHAPE_KEYS:
        _require(_is_int(shapes[key]), f"{where}: shapes.{key} must be int")
    _require(shapes["rows"] > 0, f"{where}: rows must be positive")
    _require(shapes["lc_min"] >= 1, f"{where}: lc_min must be >= 1")
    _require(
        shapes["lc_max"] >= shapes["lc_min"],
        f"{where}: lc_max must be >= lc_min",
    )
    _require(shapes["heads"] == EXPECTED_HEADS, f"{where}: heads must be 32")
    _require(shapes["dim"] == EXPECTED_DIM, f"{where}: dim must be 128")
    _require(
        shapes["topk_blocks"] == EXPECTED_TOPK_BLOCKS,
        f"{where}: topk_blocks must be 2048",
    )
    _require(
        shapes["block_size"] == EXPECTED_BLOCK_SIZE,
        f"{where}: block_size must be 8",
    )
    _require(shapes["n_blocks"] >= 1, f"{where}: n_blocks must be positive")
    _require(
        shapes["n_blocks"] <= shapes["topk_blocks"],
        f"{where}: n_blocks exceeds topk_blocks",
    )
    _require(
        shapes["candidate_width"] == shapes["n_blocks"] * shapes["block_size"],
        f"{where}: candidate_width != n_blocks * block_size",
    )
    _require(
        shapes["candidate_width"] <= EXPECTED_TOPK_BLOCKS * EXPECTED_BLOCK_SIZE,
        f"{where}: candidate_width exceeds 16384",
    )


def _check_row_dtypes(row: dict, where: str) -> None:
    dtypes = row["dtypes"]
    _require(isinstance(dtypes, dict), f"{where}: dtypes must be an object")
    missing = REQUIRED_DTYPE_KEYS - set(dtypes)
    _require(not missing, f"{where}: dtypes missing {sorted(missing)}")
    expected = {
        "q": "int8", "k": "int8", "k_scale": "float32",
        "weights": "float32", "logits": "float32",
        "blocks": "int32", "lens": "int32",
    }
    for key, value in expected.items():
        _require(
            dtypes[key] == value,
            f"{where}: dtypes.{key} must be {value}",
        )


def _check_row_strides(row: dict, where: str) -> None:
    strides = row["strides"]
    shapes = row["shapes"]
    _require(isinstance(strides, dict), f"{where}: strides must be an object")
    missing = REQUIRED_STRIDE_KEYS - set(strides)
    _require(not missing, f"{where}: strides missing {sorted(missing)}")
    expected = {
        "q": [EXPECTED_HEADS * EXPECTED_DIM, EXPECTED_DIM, 1],
        "k": [EXPECTED_DIM, 1],
        "k_scale": [1],
        "lens": [1],
        "weights": [EXPECTED_HEADS, 1],
        "blocks": [shapes["n_blocks"], 1],
        "out": [shapes["candidate_width"], 1],
    }
    for key, value in expected.items():
        _require(
            strides[key] == value,
            f"{where}: strides.{key} must be {value}",
        )


def _check_row_scalars(row: dict, where: str) -> None:
    scalars = row["scalars"]
    shapes = row["shapes"]
    _require(isinstance(scalars, dict), f"{where}: scalars must be an object")
    missing = REQUIRED_SCALAR_KEYS - set(scalars)
    _require(not missing, f"{where}: scalars missing {sorted(missing)}")
    _require(
        scalars["lc"] == shapes["lc_max"],
        f"{where}: scalars.lc must equal shapes.lc_max",
    )
    _require(
        scalars["block_size"] == EXPECTED_BLOCK_SIZE,
        f"{where}: scalars.block_size must be 8",
    )
    _require(
        scalars["candidate_width"] == shapes["candidate_width"],
        f"{where}: scalars.candidate_width mismatch",
    )
    _require(
        isinstance(scalars["reduction"], (int, float))
        and not isinstance(scalars["reduction"], bool)
        and scalars["reduction"] > 0,
        f"{where}: scalars.reduction must be positive",
    )


def _check_row_gate(row: dict, where: str) -> None:
    shapes = row["shapes"]
    eligible = 2 * shapes["candidate_width"] <= shapes["lc_max"]
    if row["fallback"]:
        _require(
            not eligible,
            f"{where}: fallback row would pass the candidate-width gate",
        )
    else:
        _require(
            eligible,
            f"{where}: candidate row fails 2 * candidate_width <= lc_max",
        )


def _check_expected_values(row: dict, where: str) -> None:
    """Pin per-id shape, flag, and reduction values independently of the hash."""
    expected = EXPECTED_ROWS.get(row["id"])
    _require(
        expected is not None,
        f"{where}: id {row['id']!r} is not in the frozen row table",
    )
    shapes = row["shapes"]
    for key in ("rows", "lc_min", "lc_max", "n_blocks", "candidate_width"):
        _require(
            shapes[key] == expected[key],
            f"{where}: shapes.{key}={shapes[key]} != frozen {expected[key]}",
        )
    for key in ("fallback", "headline"):
        _require(
            row[key] is expected[key],
            f"{where}: {key}={row[key]} != frozen {expected[key]}",
        )
    actual = float(row["scalars"]["reduction"])
    _require(
        abs(actual - float(expected["reduction"])) < 1e-9,
        f"{where}: reduction={actual} != frozen {expected['reduction']}",
    )


def _check_row(row: dict, where: str) -> None:
    _require(isinstance(row, dict), f"{where}: row must be an object")
    missing = REQUIRED_ROW_KEYS - set(row)
    _require(not missing, f"{where}: missing keys {sorted(missing)}")
    for key in ("production", "headline", "aggregate", "fallback"):
        _require(isinstance(row[key], bool), f"{where}: {key} must be bool")
    _require(
        row["function"] in {"consume_score", "consume_aggregate"},
        f"{where}: function must be consume_score or consume_aggregate",
    )
    _require(
        isinstance(row["geometry"], str) and row["geometry"],
        f"{where}: geometry must be a non-empty string",
    )
    _require(
        row["function"] == "consume_aggregate" or row["aggregate"] is False,
        f"{where}: aggregate flag does not match function",
    )
    if row["aggregate"]:
        _require(
            row["function"] == "consume_aggregate",
            f"{where}: aggregate row must use consume_aggregate",
        )
    if row["fallback"]:
        _require(
            row["headline"] is False,
            f"{where}: {HEADLINE_FALLBACK_MESSAGE}",
        )
    _check_row_shape(row, where)
    _check_row_dtypes(row, where)
    _check_row_strides(row, where)
    _check_row_scalars(row, where)
    _check_row_gate(row, where)
    _check_expected_values(row, where)

    atol = row["atol"]
    rtol = row["rtol"]
    _require(
        isinstance(atol, (int, float)) and not isinstance(atol, bool) and atol > 0,
        f"{where}: atol must be positive",
    )
    _require(
        isinstance(rtol, (int, float))
        and not isinstance(rtol, bool)
        and rtol >= 0,
        f"{where}: rtol must be non-negative",
    )
    _require(
        _is_int(row["seed"]) and row["seed"] >= 0,
        f"{where}: seed must be a non-negative int",
    )

    if "baseline_budget_bytes" in row:
        _require(
            row["baseline_budget_bytes"] in EXPECTED_BUDGETS,
            f"{where}: baseline_budget_bytes must be 512 MiB or 2 GiB",
        )


def validate_workloads(
    rows,
    *,
    expected_sha: str | None = None,
    actual_sha: str | None = None,
) -> str:
    _require(isinstance(rows, list), "workloads must be a JSON array")
    _require(
        len(rows) == len(EXPECTED_IDS),
        f"expected {len(EXPECTED_IDS)} rows, found {len(rows)}",
    )
    ids = []
    for index, row in enumerate(rows):
        where = f"row[{index}]"
        _check_row(row, where)
        ids.append(row["id"])
    _require(len(set(ids)) == len(ids), "duplicate workload ids")
    _require(
        set(ids) == set(EXPECTED_IDS),
        "workload id set differs from the frozen grid: "
        f"missing={sorted(set(EXPECTED_IDS) - set(ids))} "
        f"extra={sorted(set(ids) - set(EXPECTED_IDS))}",
    )

    by_id = {row["id"]: row for row in rows}
    two_gib = by_id["tail_lc131k_m4096_b2g"]
    _require(
        two_gib.get("baseline_budget_bytes") == TWO_GIB,
        "the 2 GiB row must declare baseline_budget_bytes = 2 GiB",
    )
    _require(
        "budget variant" in two_gib.get("note", ""),
        "the 2 GiB row must be tagged as the conditional budget variant",
    )
    _require(
        two_gib["headline"] is False,
        "the conditional 2 GiB row must not be headline",
    )
    boundary = by_id["boundary_lc32768_m4096"]
    _require(
        boundary["shapes"]["lc_max"] == 32768
        and boundary["fallback"] is False,
        "the boundary row must be eligible at lc = 32768",
    )
    below = by_id["boundary_below_lc32767"]
    _require(
        below["shapes"]["lc_max"] == 32767 and below["fallback"] is True,
        "the below-boundary row must be a fallback at lc = 32767",
    )

    if expected_sha is not None:
        _require(actual_sha is not None, "actual hash missing for hash check")
        _require(
            actual_sha == expected_sha,
            f"frozen workload hash mismatch: {actual_sha} != {expected_sha}",
        )
    return actual_sha or ""


# ---------------------------------------------------------------------------
# Negative self-tests: every mutation must be rejected.
# ---------------------------------------------------------------------------


def _roundtrip(rows):
    return copy.deepcopy(rows)


def _mutations(rows):
    clones = []

    def add(name, mutate):
        clone = _roundtrip(rows)
        mutate(clone)
        clones.append((name, clone))

    add(
        "missing_stride",
        lambda r: r[0]["strides"].pop("q"),
    )
    add(
        "candidate_width_mismatch",
        lambda r: r[0]["shapes"].__setitem__(
            "candidate_width", r[0]["shapes"]["candidate_width"] - 8
        ),
    )
    add("duplicate_id", lambda r: r[1].__setitem__("id", r[0]["id"]))
    add("unknown_id", lambda r: r[2].__setitem__("id", "unknown_row"))
    add("fallback_headline", lambda r: r[6].__setitem__("headline", True))
    add(
        "gate_mismatch",
        lambda r: r[7].__setitem__("fallback", False),
    )
    add("missing_atol", lambda r: r[3].pop("atol"))
    add(
        "bad_q_stride",
        lambda r: r[4]["strides"].__setitem__("q", [128, 1, 1]),
    )
    add(
        "bad_heads",
        lambda r: r[5]["shapes"].__setitem__("heads", 31),
    )
    add(
        "two_gib_not_conditional",
        lambda r: r[1].__setitem__("headline", True),
    )
    add(
        "rows_mutation",
        lambda r: r[0]["shapes"].__setitem__(
            "rows", r[0]["shapes"]["rows"] + 1
        ),
    )
    add(
        "lc_max_mutation",
        lambda r: r[0]["shapes"].__setitem__(
            "lc_max", r[0]["shapes"]["lc_max"] + 8
        ),
    )
    add(
        "reduction_mutation",
        lambda r: r[0]["scalars"].__setitem__("reduction", 9.0),
    )
    add(
        "headline_mutation",
        lambda r: r[2].__setitem__("headline", not r[2]["headline"]),
    )
    return clones


def self_test(rows) -> int:
    failures = 0
    checks = 0
    for name, mutated in _mutations(rows):
        checks += 1
        try:
            validate_workloads(mutated)
        except WorkloadError as exc:
            print(f"PASS reject {name}: {exc}")
        else:
            failures += 1
            print(f"FAIL {name}: mutation was accepted")
    checks += 1
    try:
        validate_workloads(rows, expected_sha="0" * 64, actual_sha="f" * 64)
    except WorkloadError as exc:
        print(f"PASS reject hash_mismatch: {exc}")
    else:
        failures += 1
        print("FAIL hash_mismatch: mutation was accepted")
    print(f"{checks - failures}/{checks} rejection checks passed")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workloads", default="bench/workloads.json", type=Path
    )
    parser.add_argument(
        "--doc", default="docs/benchmark_method.md", type=Path
    )
    parser.add_argument(
        "--expected-sha", default=None,
        help="override the frozen hash (for a deliberate re-freeze)",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="apply deliberate mutations and require rejection",
    )
    parser.add_argument(
        "--refreeze", action="store_true",
        help="validate the schema and rewrite the frozen hash line in --doc",
    )
    args = parser.parse_args(argv)

    if not args.workloads.is_file():
        print(f"ERROR: {args.workloads} not found", file=sys.stderr)
        return 2
    rows = json.loads(args.workloads.read_text(encoding="utf-8"))
    actual_sha = sha256_file(args.workloads)

    if args.refreeze:
        try:
            validate_workloads(rows)
        except WorkloadError as exc:
            print(f"FAIL refreeze refused: {exc}", file=sys.stderr)
            return 1
        if not args.doc.is_file():
            print(f"FAIL refreeze doc not found: {args.doc}", file=sys.stderr)
            return 1
        text = args.doc.read_text(encoding="utf-8")
        old_sha = expected_sha_from_doc(args.doc)
        pattern = r"(Frozen workload sha256:\s*`)[0-9a-f]{64}(`)"
        new_text, count = re.subn(
            pattern,
            lambda match: match.group(1) + actual_sha + match.group(2),
            text,
        )
        if count != 1:
            print(
                "FAIL refreeze expected exactly one frozen hash line",
                file=sys.stderr,
            )
            return 1
        args.doc.write_text(new_text, encoding="utf-8")
        print(f"REFROZEN old={old_sha} new={actual_sha}")
        return 0

    try:
        expected_sha = args.expected_sha
        if expected_sha is None:
            if not args.doc.is_file():
                raise WorkloadError(
                    f"no doc at {args.doc} and no --expected-sha given"
                )
            expected_sha = expected_sha_from_doc(args.doc)
        validate_workloads(rows, expected_sha=expected_sha, actual_sha=actual_sha)
    except WorkloadError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1

    print(
        f"PASS workloads={len(rows)} sha256={actual_sha} "
        f"expected={expected_sha}"
    )
    if args.self_test:
        return self_test(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
