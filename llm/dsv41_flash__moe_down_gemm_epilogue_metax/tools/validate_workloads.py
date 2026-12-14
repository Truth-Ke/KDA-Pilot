#!/usr/bin/env python3
"""Validate the frozen Gate 1A workload manifest.

Checks the schema, the 39 declared rows / 36 unique M values, the exact
35-row grid, the four production rows, the fixed dimensions, the traffic
formula, the overlap and missing-row declarations, the provenance hashes, the
config pointers, and the no-latency-claim rule.

This is a CPU-only specification check; it does not run a benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

GRID_35 = [
    1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16, 20, 24, 28, 32, 40, 48, 56,
    60, 64, 96, 128, 176, 256, 384, 512, 768, 1024, 2539, 2048, 4096, 8192,
    16384,
]
PRIMARY_M = [176, 2539, 8368, 16384]
TOP_K = 6
N = 5120
K = 288
EXPERTS = 384
CALLS_PER_STEP = 38
TASK_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GRID_SOURCE = TASK_ROOT / "bench" / "provenance" / "official_api_compare_shapes.txt"
DEFAULT_VALIDATION_JSON = TASK_ROOT / "bench" / "provenance" / "validate_full.json"
DEFAULT_CONFIG = TASK_ROOT / "config.toml"
DEFAULT_DOC = TASK_ROOT / "docs" / "workloads.md"
UPSTREAM_GRID_SOURCE_SHA256 = "0f97225b847ea00cbecd83eb748e1523cf9942d50ee9b64378c5c2f59bd76ac8"
UPSTREAM_VALIDATION_JSON_SHA256 = "df9b40bb8f4fd956ecccb3e1a97e667bfc07475e7ba6d1a79a437f7d8f7903e4"
DOC_TABLE_ROW = re.compile(r"^\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+) B\s*\|\s*([\d,.]+)\s*\|\s*$")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(
    payload: dict,
    config_path: Path = DEFAULT_CONFIG,
    grid_source: Path = DEFAULT_GRID_SOURCE,
    doc_path: Path = DEFAULT_DOC,
    validation_json: Path = DEFAULT_VALIDATION_JSON,
) -> list[str]:
    errors: list[str] = []

    if payload.get("schema") != "kda-workloads-v1":
        errors.append("schema must be kda-workloads-v1")
    if payload.get("frozen") is not True:
        errors.append("frozen must be true")
    if payload.get("specification_not_measurement") is not True:
        errors.append("specification_not_measurement must be true")

    fixed = payload.get("fixed", {})
    expected_fixed = {
        "topk": TOP_K,
        "n": N,
        "k": K,
        "experts_local": EXPERTS,
        "output_dtype": "bf16",
        "input_a_dtype": "int8_per_token",
        "weight_b_dtype": "int4_per_channel",
        "routed_scaling_factor": 1.5,
        "tp_size": 8,
        "ep_size": 1,
        "calls_per_step": CALLS_PER_STEP,
        "reduce_traffic_formula": "M*(topk+1)*N*2 bytes",
    }
    for key, value in expected_fixed.items():
        if fixed.get(key) != value:
            errors.append(f"fixed.{key} must be {value!r}, got {fixed.get(key)!r}")
    measured_keys = (
        "measured_production_step_us",
        "measured_reduce_us_per_step",
        "measured_reduce_share_pct",
    )
    measured_values = {}
    for key in measured_keys:
        value = fixed.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(f"fixed.{key} must be a finite numeric provenance value, got {value!r}")
        else:
            measured_values[key] = value
    if len(measured_values) == len(measured_keys):
        step = measured_values["measured_production_step_us"]
        reduce_us = measured_values["measured_reduce_us_per_step"]
        share = measured_values["measured_reduce_share_pct"]
        if step <= 0:
            errors.append("fixed.measured_production_step_us must be positive")
        elif abs(share - 100.0 * reduce_us / step) > 0.01:
            errors.append(
                "fixed.measured_reduce_share_pct must equal 100 * measured_reduce_us_per_step / "
                "measured_production_step_us within 0.01"
            )
    note = str(payload.get("note", "")).lower()
    if "reported external" not in note or "no raw trace is packaged" not in note:
        errors.append("note must state that the measured fields are reported external and that no raw trace is packaged")
    measurement_provenance = str(fixed.get("measurement_provenance", "")).lower()
    if not measurement_provenance.startswith("reported external") or "unverified" not in measurement_provenance:
        errors.append("fixed.measurement_provenance must start with 'reported external' and say 'unverified'")

    rows = payload.get("rows", [])
    if not isinstance(rows, list):
        errors.append("rows must be a list")
        return errors
    if len(rows) != 39:
        errors.append(f"rows must declare 39 entries, got {len(rows)}")
    valid_rows = []
    for row in rows:
        if not isinstance(row, dict):
            errors.append(f"row is not an object: {row!r}")
            continue
        m = row.get("m")
        if not isinstance(m, int) or isinstance(m, bool) or m < 1:
            errors.append(f"{row.get('id')}: m must be a positive integer")
            continue
        valid_rows.append(row)
    unique_m = sorted({row.get("m") for row in valid_rows})
    if len(unique_m) != 36:
        errors.append(f"rows must have 36 unique M values, got {len(unique_m)}")
    if payload.get("declared_row_count") != len(rows):
        errors.append("declared_row_count must equal len(rows)")
    if payload.get("unique_m_count") != len(unique_m):
        errors.append("unique_m_count must equal the unique M count")
    if payload.get("unique_m") != unique_m:
        errors.append("unique_m must list the sorted unique M values")

    grid_rows = [row for row in valid_rows if row.get("role") == "regression"]
    production_rows = [row for row in valid_rows if row.get("production") is True]
    if sorted(row.get("m") for row in grid_rows) != sorted(GRID_35):
        errors.append("regression rows must exactly match the 35-row grid")
    if sorted(row.get("m") for row in production_rows) != sorted(PRIMARY_M):
        errors.append("production rows must be exactly M=176/2539/8368/16384")
    if len(grid_rows) != 35:
        errors.append(f"regression row count must be 35, got {len(grid_rows)}")
    if len(production_rows) != 4:
        errors.append(f"production row count must be 4, got {len(production_rows)}")
    headline = [row for row in valid_rows if row.get("headline") is True]
    if len(headline) != 4:
        errors.append(f"headline row count must be 4, got {len(headline)}")

    ids = [row.get("id") for row in valid_rows]
    if len(set(ids)) != len(ids):
        errors.append("row ids must be unique")

    for row in valid_rows:
        row_id = row.get("id")
        for key, expected in (
            ("topk", TOP_K),
            ("n", N),
            ("k", K),
            ("experts_local", EXPERTS),
            ("output_dtype", "bf16"),
            ("input_a_dtype", "int8_per_token"),
            ("weight_b_dtype", "int4_per_channel"),
        ):
            if row.get(key) != expected:
                errors.append(f"{row_id}: {key} must be {expected}, got {row.get(key)}")
        m = row.get("m")
        expected_bytes = m * (TOP_K + 1) * N * 2
        if row.get("reduce_traffic_bytes") != expected_bytes:
            errors.append(f"{row_id}: reduce_traffic_bytes must be {expected_bytes}, got {row.get('reduce_traffic_bytes')}")
        expected_mb = round(expected_bytes / 1_000_000.0, 3)
        if row.get("reduce_traffic_mb") != expected_mb:
            errors.append(f"{row_id}: reduce_traffic_mb must be {expected_mb}, got {row.get('reduce_traffic_mb')}")
        for latency_key in ("latency_us", "measured_latency_us", "measured_latency"):
            if latency_key in row and "latency_provenance" not in row:
                errors.append(f"{row_id}: {latency_key} without latency_provenance is not allowed")
    for latency_key in ("latency_us", "measured_latency_us"):
        if latency_key in payload:
            errors.append(f"top-level {latency_key} is not allowed in a frozen specification")

    expected_overlaps = [m for m in PRIMARY_M if m in GRID_35]
    overlaps = payload.get("overlaps", [])
    overlap_items = [
        item
        for item in overlaps
        if isinstance(item, dict) and isinstance(item.get("m"), int) and not isinstance(item.get("m"), bool)
    ]
    if len(overlap_items) != len(overlaps):
        errors.append("overlaps entries must be objects with an integer m")
    overlap_m = sorted(item.get("m") for item in overlap_items)
    if overlap_m != sorted(expected_overlaps):
        errors.append(f"overlaps must declare M={expected_overlaps}, got {overlap_m}")
    for item in overlap_items:
        if item.get("grid_row") != f"grid_m_{item.get('m')}" or item.get("production_row") != f"production_m_{item.get('m')}":
            errors.append(f"overlap row names are wrong for M={item.get('m')}")
    if payload.get("missing_from_grid") != [m for m in PRIMARY_M if m not in GRID_35]:
        errors.append(f"missing_from_grid must be {[m for m in PRIMARY_M if m not in GRID_35]}, got {payload.get('missing_from_grid')}")

    provenance = payload.get("provenance", {})
    grid_source_field = str(provenance.get("grid_source", ""))
    validation_json_field = str(provenance.get("validation_json", ""))
    if not grid_source_field or Path(grid_source_field).is_absolute():
        errors.append("provenance.grid_source must be a repo-relative path")
    if not validation_json_field or Path(validation_json_field).is_absolute():
        errors.append("provenance.validation_json must be a repo-relative path")
    if provenance.get("upstream_grid_source_sha256") != UPSTREAM_GRID_SOURCE_SHA256:
        errors.append("provenance.upstream_grid_source_sha256 does not match the recorded upstream source")
    if provenance.get("upstream_validation_json_sha256") != UPSTREAM_VALIDATION_JSON_SHA256:
        errors.append("provenance.upstream_validation_json_sha256 does not match the recorded upstream evidence")
    if not grid_source.is_file():
        errors.append(f"grid source missing: {grid_source}")
    elif provenance.get("grid_source_sha256") != sha256_file(grid_source):
        errors.append("grid_source_sha256 does not match the vendored grid source")
    if provenance.get("grid_source_lines") != [72, 75]:
        errors.append("grid_source_lines must be [72, 75]")
    if not validation_json.is_file():
        errors.append(f"validation JSON missing: {validation_json}")
    elif provenance.get("validation_json_sha256") != sha256_file(validation_json):
        errors.append("validation_json_sha256 does not match the vendored validation JSON")

    if config_path.is_file():
        config = config_path.read_text(encoding="utf-8")
        if 'shape_source_json = "bench/workloads.json"' not in config:
            errors.append("config.toml shape_source_json must point to bench/workloads.json")
        if 'workloads_json = "bench/workloads.json"' not in config:
            errors.append("config.toml workloads_json must point to bench/workloads.json")
    else:
        errors.append(f"config file not found: {config_path}")

    if not doc_path.is_file():
        errors.append(f"workload doc missing: {doc_path}")
    else:
        rows_by_m = {row.get("m"): row for row in rows if isinstance(row, dict)}
        doc_rows = set()
        for line in doc_path.read_text(encoding="utf-8").splitlines():
            match = DOC_TABLE_ROW.match(line)
            if not match:
                continue
            m = int(match.group(1).replace(",", ""))
            c_rows = int(match.group(2).replace(",", ""))
            bytes_value = int(match.group(3).replace(",", ""))
            mb_value = float(match.group(4).replace(",", ""))
            row = rows_by_m.get(m)
            if row is None:
                errors.append(f"workload doc has a traffic row for undeclared M={m}")
                continue
            if c_rows != m * TOP_K:
                errors.append(f"workload doc M={m}: C rows must be {m * TOP_K}, got {c_rows}")
            expected_bytes = m * (TOP_K + 1) * N * 2
            if bytes_value != expected_bytes:
                errors.append(f"workload doc M={m}: traffic must be {expected_bytes}, got {bytes_value}")
            expected_mb = round(expected_bytes / 1_000_000.0, 3)
            if round(mb_value, 3) != expected_mb:
                errors.append(f"workload doc M={m}: MB must be {expected_mb}, got {mb_value}")
            doc_rows.add(m)
        for m in PRIMARY_M:
            if m not in doc_rows:
                errors.append(f"workload doc table is missing production row M={m}")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", type=Path, default=TASK_ROOT / "bench" / "workloads.json")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--grid-source", type=Path, default=DEFAULT_GRID_SOURCE)
    parser.add_argument("--validation-json", type=Path, default=DEFAULT_VALIDATION_JSON)
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = json.loads(args.workloads.read_text(encoding="utf-8"))
    errors = validate(payload, args.config, args.grid_source, args.doc, args.validation_json)
    result = {
        "workloads": str(args.workloads),
        "workloads_sha256": sha256_file(args.workloads),
        "workload_doc": str(args.doc),
        "workload_doc_sha256": sha256_file(args.doc) if args.doc.is_file() else None,
        "validation_json": str(args.validation_json),
        "validation_json_sha256": sha256_file(args.validation_json) if args.validation_json.is_file() else None,
        "overall": "PASS" if not errors else "FAIL",
        "errors": errors,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    sys.exit(main())
