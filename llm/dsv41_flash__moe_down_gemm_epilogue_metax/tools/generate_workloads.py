#!/usr/bin/env python3
"""Generate the frozen Gate 1A workload manifest.

The 35-row regression grid is parsed from the mhc_pre
`scripts/official_api_compare.py` default. The four production rows are the
Gate 0 primary M values. No latency is measured or claimed here; the traffic
column is a theoretical specification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parent.parent
GRID_SOURCE = TASK_ROOT / "bench" / "provenance" / "official_api_compare_shapes.txt"
VALIDATION_JSON = TASK_ROOT / "bench" / "provenance" / "validate_full.json"
DEFAULT_OUTPUT = TASK_ROOT / "bench" / "workloads.json"
UPSTREAM_GRID_SOURCE = "dsv41_flash__mhc_pre_metax/scripts/official_api_compare.py (external lineage, not read at runtime)"
UPSTREAM_GRID_SOURCE_SHA256 = "0f97225b847ea00cbecd83eb748e1523cf9942d50ee9b64378c5c2f59bd76ac8"
UPSTREAM_VALIDATION_JSON_SHA256 = "df9b40bb8f4fd956ecccb3e1a97e667bfc07475e7ba6d1a79a437f7d8f7903e4"
PRIMARY_M = [176, 2539, 8368, 16384]
TOPK = 6
N = 5120
K = 288
EXPERTS_LOCAL = 384
OUTPUT_DTYPE = "bf16"
INPUT_A_DTYPE = "int8_per_token"
WEIGHT_B_DTYPE = "int4_per_channel"
SCALING = 1.5
CALLS_PER_STEP = 38


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(TASK_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def parse_grid(source: Path) -> list[int]:
    text = source.read_text(encoding="utf-8")
    match = re.search(r'add_argument\("--shapes",\s*default=((?:\s*"[^"]*")+)\)', text)
    if not match:
        raise SystemExit(f"could not find the --shapes default in {source}")
    parts = re.findall(r'"([^"]*)"', match.group(1))
    values = [int(part) for part in ",".join(parts).split(",") if part]
    if len(values) != 35:
        raise SystemExit(f"expected 35 grid values, got {len(values)}: {values}")
    return values


def traffic_bytes(m: int) -> int:
    return m * (TOPK + 1) * N * 2


def row(row_id: str, m: int, role: str, production: bool, headline: bool, regression: bool) -> dict:
    return {
        "id": row_id,
        "m": m,
        "topk": TOPK,
        "n": N,
        "k": K,
        "experts_local": EXPERTS_LOCAL,
        "output_dtype": OUTPUT_DTYPE,
        "input_a_dtype": INPUT_A_DTYPE,
        "weight_b_dtype": WEIGHT_B_DTYPE,
        "role": role,
        "production": production,
        "headline": headline,
        "regression": regression,
        "reduce_traffic_bytes": traffic_bytes(m),
        "reduce_traffic_mb": round(traffic_bytes(m) / 1_000_000.0, 3),
        "source": "mhc_pre_35_grid" if role == "regression" else "gate0_primary",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-source", type=Path, default=GRID_SOURCE)
    parser.add_argument("--validation-json", type=Path, default=VALIDATION_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    grid = parse_grid(args.grid_source)
    grid_set = set(grid)
    rows = [row(f"grid_m_{m}", m, "regression", False, False, True) for m in grid]
    rows.extend(
        row(
            f"production_m_{m}",
            m,
            "production",
            True,
            True,
            m in grid_set,
        )
        for m in PRIMARY_M
    )
    unique_m = sorted({item["m"] for item in rows})
    overlaps = [
        {
            "m": m,
            "grid_row": f"grid_m_{m}",
            "production_row": f"production_m_{m}",
        }
        for m in PRIMARY_M
        if m in grid_set
    ]
    payload = {
        "schema": "kda-workloads-v1",
        "task": "dsv41_flash__moe_down_gemm_epilogue_metax",
        "frozen": True,
        "specification_not_measurement": True,
        "note": "Frozen shape/traffic specification for Gate 2. No latency was measured or claimed in Gate 1A; the fixed.measured_* values are reported external provenance (kda-router2), not re-verified here, and no raw trace is packaged.",
        "fixed": {
            "topk": TOPK,
            "n": N,
            "k": K,
            "experts_local": EXPERTS_LOCAL,
            "output_dtype": OUTPUT_DTYPE,
            "input_a_dtype": INPUT_A_DTYPE,
            "weight_b_dtype": WEIGHT_B_DTYPE,
            "routed_scaling_factor": SCALING,
            "tp_size": 8,
            "ep_size": 1,
            "calls_per_step": CALLS_PER_STEP,
            "reduce_traffic_formula": "M*(topk+1)*N*2 bytes",
            "measured_production_step_us": 432100.0,
            "measured_reduce_us_per_step": 5042.9,
            "measured_reduce_share_pct": 1.17,
            "measurement_provenance": "reported external (kda-router2/docs/gate0.md), unverified in Gate 1A; no raw trace packaged: M=2539 production EXTEND window, 38 calls/step, 132.7 us/call, 1372 GB/s",
        },
        "routing": {
            "layout": "standard_moe_align_block_size",
            "sorted_token_ids": True,
            "expert_ids": True,
            "num_tokens_post_padded": True,
            "sentinel_token_id": -1,
        },
        "scale": {
            "a_scale": "int8 per-token",
            "b_scale": "int4 per-channel (group_size=null)",
            "routed_scaling_factor": SCALING,
            "weight_application": "inside C (mul_routed_weight=True)",
        },
        "provenance": {
            "grid_source": repo_relative(args.grid_source),
            "grid_source_sha256": sha256_file(args.grid_source),
            "grid_source_lines": [72, 75],
            "validation_json": repo_relative(args.validation_json),
            "validation_json_sha256": sha256_file(args.validation_json) if args.validation_json.is_file() else None,
            "upstream_grid_source": UPSTREAM_GRID_SOURCE,
            "upstream_grid_source_sha256": UPSTREAM_GRID_SOURCE_SHA256,
            "upstream_validation_json_sha256": UPSTREAM_VALIDATION_JSON_SHA256,
            "primary_m_source": "Gate 0 handover (176/2539/8368/16384)",
            "grid_note": "35-row mHC/MoE regression grid; 4 production rows; 39 declared rows, 36 unique M values",
        },
        "rows": rows,
        "declared_row_count": len(rows),
        "unique_m_count": len(unique_m),
        "unique_m": unique_m,
        "overlaps": overlaps,
        "missing_from_grid": [m for m in PRIMARY_M if m not in grid_set],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: {len(rows)} rows, {len(unique_m)} unique M")
    return 0


if __name__ == "__main__":
    sys.exit(main())
