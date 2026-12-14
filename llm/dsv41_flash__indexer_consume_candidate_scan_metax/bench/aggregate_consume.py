#!/usr/bin/env python3
"""Chunked aggregate model for the 128K prefill consume pass.

The production prefill arrives in 8,368-token chunks. For a from-scratch
131,072-row request, chunk ``c`` covers rows ``[start, end)`` and every row in
the chunk sees a causal window ending at the chunk end; the request-level gate
``2 * candidate_width <= lc_max`` is applied per chunk (``lc_max = end``).
Early chunks are ineligible and keep the full-width score; later chunks take
the candidate path.

The model reports the full-width work ``Σ rows × lc_row``, the candidate work
``Σ rows × 16,384`` on eligible chunks, the aggregate work reduction, and the
work-weighted aggregate speedup for a per-call operator speedup ``S``. It also
reports the minimum ``S`` needed to reach the 1.5x aggregate gate. Synthetic
timings can be supplied to check the weighting; no measurement is produced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import result_schema  # noqa: E402  (stdlib-only, same directory)

TOTAL_ROWS = 131_072
CHUNK_ROWS = 8_368
CANDIDATE_WIDTH = 16_384
GATE_FACTOR = 2
TARGET_AGGREGATE_SPEEDUP = 1.5
TOPK_BLOCKS = 2_048
BLOCK_SIZE = 8
HEADS = 32
DIM = 128


def chunks(total_rows: int = TOTAL_ROWS, chunk_rows: int = CHUNK_ROWS):
    if total_rows <= 0 or chunk_rows <= 0:
        raise ValueError("total_rows and chunk_rows must be positive")
    out = []
    start = 0
    while start < total_rows:
        end = min(start + chunk_rows, total_rows)
        out.append((start, end))
        start = end
    return out


def chunk_full_work(start: int, end: int) -> int:
    """Σ rows × lc_row for rows in [start, end) with lc_row = start+1..end."""
    rows = end - start
    return rows * (start + 1 + end) // 2


def chunk_eligible(end: int) -> bool:
    return GATE_FACTOR * CANDIDATE_WIDTH <= end


def model(operator_speedup: float, total_rows: int = TOTAL_ROWS, chunk_rows: int = CHUNK_ROWS):
    if operator_speedup <= 0:
        raise ValueError("operator_speedup must be positive")
    table = []
    full_work = 0
    candidate_work = 0
    ineligible_work = 0
    eligible_work = 0
    eligible_chunks = 0
    for start, end in chunks(total_rows, chunk_rows):
        rows = end - start
        work = chunk_full_work(start, end)
        eligible = chunk_eligible(end)
        chunk_candidate_work = rows * CANDIDATE_WIDTH if eligible else work
        full_work += work
        candidate_work += chunk_candidate_work
        if eligible:
            eligible_chunks += 1
            eligible_work += work
        else:
            ineligible_work += work
        table.append(
            {
                "chunk": len(table),
                "start": start,
                "end": end,
                "rows": rows,
                "lc_max": end,
                "eligible": eligible,
                "full_work": work,
                "candidate_work": chunk_candidate_work,
                "reduction": work / chunk_candidate_work,
            }
        )
    if candidate_work <= 0:
        raise ValueError("candidate work is zero")
    aggregate_reduction = full_work / candidate_work
    aggregate_speedup = full_work / (
        ineligible_work + eligible_work / operator_speedup
    )
    required = required_speedup_for_target(full_work, ineligible_work, eligible_work)
    return {
        "chunks": table,
        "chunk_count": len(table),
        "eligible_chunks": eligible_chunks,
        "eligible_rows": sum(row["rows"] for row in table if row["eligible"]),
        "full_work": full_work,
        "candidate_work": candidate_work,
        "ineligible_work": ineligible_work,
        "eligible_work": eligible_work,
        "aggregate_reduction": aggregate_reduction,
        "operator_speedup": operator_speedup,
        "aggregate_speedup": aggregate_speedup,
        "target": TARGET_AGGREGATE_SPEEDUP,
        "meets_target": aggregate_speedup >= TARGET_AGGREGATE_SPEEDUP,
        "required_operator_speedup": required,
    }


def required_speedup_for_target(
    full_work: float, ineligible_work: float, eligible_work: float,
    target: float = TARGET_AGGREGATE_SPEEDUP,
) -> float:
    """Minimum per-call S such that full / (ineligible + eligible/S) >= target."""
    if eligible_work <= 0:
        return math.inf
    budget = full_work / target
    remaining = budget - ineligible_work
    if remaining <= 0:
        return math.inf
    return eligible_work / remaining


def aggregate_from_times(baseline_us: list[float], candidate_us: list[float]) -> dict:
    """Work-weighted aggregate from synthetic per-chunk times (no measurement)."""
    if len(baseline_us) != len(candidate_us) or not baseline_us:
        raise ValueError("times must be non-empty and equal length")
    if any(value <= 0 for value in baseline_us + candidate_us):
        raise ValueError("times must be positive")
    total_baseline = sum(baseline_us)
    total_candidate = sum(candidate_us)
    return {
        "total_baseline_us": total_baseline,
        "total_candidate_us": total_candidate,
        "aggregate_speedup": total_baseline / total_candidate,
    }


def chunk_workloads(
    total_rows: int = TOTAL_ROWS,
    chunk_rows: int = CHUNK_ROWS,
    min_lc: int | None = None,
) -> list[dict]:
    """The 16 production-geometry chunk workloads for the measured aggregate.

    Each row is a standalone benchmark workload in the frozen schema: rows in
    ``[start, end)`` with ``lc`` running over ``[start+1, end]`` (the causal
    window of a from-scratch prefill chunk), the request-level gate applied per
    chunk at ``lc_max = end``, and ``n_blocks`` capped by the deployed top-k.
    Early ineligible chunks are fallback rows; they must not be headline.
    """
    table = []
    for chunk_index, (start, end) in enumerate(chunks(total_rows, chunk_rows)):
        rows = end - start
        n_blocks = min(TOPK_BLOCKS, math.ceil(end / BLOCK_SIZE))
        candidate_width = n_blocks * BLOCK_SIZE
        eligible = chunk_eligible(end)
        dispatched = eligible and (min_lc is None or end >= min_lc)
        full_work = chunk_full_work(start, end)
        reduction = (
            full_work / (rows * CANDIDATE_WIDTH) if dispatched else 1.0
        )
        table.append(
            {
                "id": f"chunk8k_c{chunk_index:02d}_lc{end}",
                "production": True,
                "headline": False,
                "function": "consume_score",
                "geometry": (
                    f"aggregate chunk {chunk_index} [{start}, {end}); "
                    f"lc ramp {start + 1}..{end}"
                ),
                "aggregate": False,
                "fallback": not dispatched,
                "aggregate_chunk": True,
                "chunk_index": chunk_index,
                "start": start,
                "end": end,
                "shapes": {
                    "rows": rows,
                    "lc_min": start + 1,
                    "lc_max": end,
                    "heads": HEADS,
                    "dim": DIM,
                    "topk_blocks": TOPK_BLOCKS,
                    "block_size": BLOCK_SIZE,
                    "n_blocks": n_blocks,
                    "candidate_width": candidate_width,
                },
                "dtypes": {
                    "q": "int8", "k": "int8", "k_scale": "float32",
                    "weights": "float32", "logits": "float32",
                    "blocks": "int32", "lens": "int32",
                },
                "strides": {
                    "q": [HEADS * DIM, DIM, 1],
                    "k": [DIM, 1],
                    "k_scale": [1],
                    "lens": [1],
                    "weights": [HEADS, 1],
                    "blocks": [n_blocks, 1],
                    "out": [candidate_width, 1],
                },
                "scalars": {
                    "lc": end,
                    "block_size": BLOCK_SIZE,
                    "candidate_width": candidate_width,
                    "reduction": reduction,
                },
                "atol": 0.15,
                "rtol": 0.001,
                "seed": 0,
                "note": (
                    "generated by bench/aggregate_consume.py --plan; "
                    "production chunk geometry"
                ),
            }
        )
    return table


def write_plan(path: Path, min_lc: int | None = None) -> dict:
    rows = chunk_workloads(min_lc=min_lc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "chunk_count": len(rows),
        "total_rows": sum(row["shapes"]["rows"] for row in rows),
        "eligible_chunks": sum(not row["fallback"] for row in rows),
        "dispatch_min_lc": min_lc,
    }


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}: record is not an object")
            records.append(value)
    return records


def _read_plan(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: plan must be a JSON array of objects")
    return rows


def _chunk_measurement(plan_row: dict, chunk_out: Path) -> dict:
    records = _read_jsonl(chunk_out)
    events = {record.get("event") for record in records}
    if not {"provenance", "result", "summary"} <= events:
        raise ValueError(f"{chunk_out}: missing provenance/result/summary record")
    provenance = next(r for r in records if r.get("event") == "provenance")
    result = next(r for r in records if r.get("event") == "result")
    summary = next(r for r in records if r.get("event") == "summary")
    if result.get("status") != "PASSED":
        raise RuntimeError(
            f"chunk {plan_row['id']} failed: {result.get('status')} "
            f"{result.get('error') or result.get('correctness')}"
        )
    if result.get("id") != plan_row["id"]:
        raise ValueError(
            f"{chunk_out}: result id {result.get('id')!r} != {plan_row['id']!r}"
        )
    baseline_wall = result.get("baseline_wall_us") or []
    candidate_wall = result.get("candidate_wall_us") or []
    if not baseline_wall or not candidate_wall:
        raise ValueError(f"{chunk_out}: missing wall samples")
    schedule_median_us = float(result.get("schedule_median_us", 0.0))
    kernel_median_us = float(result["candidate"]["median_us"])
    effective_median_us = float(
        result.get(
            "candidate_effective_median_us",
            kernel_median_us + schedule_median_us,
        )
    )
    candidate_wall_median_us = statistics.median(
        float(value) for value in candidate_wall
    ) + schedule_median_us
    return {
        "chunk_index": plan_row["chunk_index"],
        "id": plan_row["id"],
        "start": plan_row["start"],
        "end": plan_row["end"],
        "lc_max": int(plan_row["shapes"].get("lc_max", plan_row["end"])),
        "rows": plan_row["shapes"]["rows"],
        "eligible": not plan_row["fallback"],
        "status": result["status"],
        "baseline_median_us": float(result["baseline"]["median_us"]),
        "candidate_median_us": kernel_median_us,
        "candidate_effective_median_us": effective_median_us,
        "schedule_median_us": schedule_median_us,
        "candidate_bm": int(result.get("candidate_bm", 0)),
        "candidate_bn": int(result.get("candidate_bn", 0)),
        "candidate_schedule": str(result.get("candidate_schedule", "none")),
        "candidate_row_tile": int(result.get("candidate_row_tile", 0)),
        "candidate_dot_m": int(result.get("candidate_dot_m", 0)),
        "candidate_fill_us": float(result.get("candidate_fill_us", 0.0)),
        "candidate_entries": int(result.get("candidate_entries", 0)),
        "candidate_segments": int(result.get("candidate_segments", 0)),
        "candidate_k_unique_bytes": int(
            result.get("candidate_k_unique_bytes", 0)
        ),
        "candidate_bucket_shift": int(result.get("candidate_bucket_shift", -1)),
        "candidate_n_tiles": int(result.get("candidate_n_tiles", 0)),
        "candidate_k_window_bytes": int(
            result.get("candidate_k_window_bytes", 0)
        ),
        "candidate_bn_k_bytes": int(result.get("candidate_bn_k_bytes", 0)),
        "candidate_bucket_k_bytes": int(
            result.get("candidate_bucket_k_bytes", 0)
        ),
        "candidate_permute_bytes": int(
            result.get("candidate_permute_bytes", 0)
        ),
        "candidate_width": int(result.get("candidate_width", 0)),
        "candidate_dispatch_path": str(
            result.get("candidate_dispatch_path", "unknown")
        ),
        "candidate_dispatch_min_lc": int(
            result.get("candidate_dispatch_min_lc", 0)
        ),
        "candidate_hard_eligible": bool(
            result.get("candidate_hard_eligible", False)
        ),
        "speedup": float(result["speedup"]),
        "baseline_wall_median_us": statistics.median(
            float(value) for value in baseline_wall
        ),
        "candidate_wall_median_us": candidate_wall_median_us,
        "correctness_rows": int(result.get("correctness_rows", 0)),
        "correctness_policy": str(result.get("correctness_policy", "all")),
        "rows": int(result.get("rows", plan_row["shapes"]["rows"])),
        "run_id": provenance.get("run_id"),
        "provenance": provenance,
        "summary": summary,
    }


CHUNK_IDENTITY_KEYS = (
    "physical_gpu_id",
    "pci_bus_id",
    "gpu_uuid",
    "task_code_sha256",
    "host",
    "hostname",
)


def _check_same_device(measurements: list[dict]) -> None:
    """Refuse to aggregate chunks from different machines or code versions.

    ``run_id`` is deliberately NOT compared: every chunk is a fresh
    ``bench/benchmark.py`` subprocess and ``metax_gate.run_identity`` mints a
    new uuid4 per process. The run ids are recorded per chunk instead; the
    identity that must match is the physical device, the code hash, and the
    host.
    """
    first = measurements[0]["provenance"]
    missing = [key for key in CHUNK_IDENTITY_KEYS if first.get(key) in (None, "")]
    if missing:
        raise RuntimeError(
            f"chunk {measurements[0]['id']}: provenance missing identity {missing}"
        )
    for measurement in measurements[1:]:
        provenance = measurement["provenance"]
        for key in CHUNK_IDENTITY_KEYS:
            if provenance.get(key) != first.get(key):
                raise RuntimeError(
                    f"chunk {measurement['id']}: {key} differs from the first "
                    "chunk; the aggregate would mix machines or code versions"
                )


def _window_traffic(measurements: list[dict]) -> dict | None:
    """Model the bucket-window q/K traffic across measured chunks.

    q is loaded once per row per BN window. Each row is sorted into bucket
    order independently, so K reuse is exact only when every row's bucket
    occupancy aligns; for independent synthetic tables the overlap is partial
    (measured mean Jaccard 0.5622 at 1,024 rows, 0.5452 at 64 rows). The
    modeled K HBM term is therefore an optimistic lower bound: it assumes
    the bucket region is swept once and shared by every row, while actual K
    HBM traffic is higher when bucket occupancy does not align. The
    permutation moves each block column's eight scores from the sorted buffer
    to candidate order.
    """
    window_measurements = [
        m
        for m in measurements
        if m["candidate_schedule"] == "window" and m["candidate_entries"] > 0
    ]
    if not window_measurements:
        return None
    bucket_shifts = {m["candidate_bucket_shift"] for m in window_measurements}
    if len(bucket_shifts) > 1:
        raise ValueError(
            f"aggregate mixes window bucket shifts: {sorted(bucket_shifts)}"
        )
    q_logical = sum(
        m["rows"] * m["candidate_n_tiles"] * 32 * 128
        for m in window_measurements
    )
    q_table = sum(m["rows"] * 32 * 128 for m in window_measurements)
    q_hbm = 0
    k_hbm = 0
    permute = 0
    for m in window_measurements:
        table = m["rows"] * 32 * 128
        q_hbm += table if table <= 8 * 1024 * 1024 else table * m["candidate_n_tiles"]
        window_bytes = m["candidate_bucket_k_bytes"]
        if window_bytes > 0:
            buckets = (m["candidate_k_unique_bytes"] + window_bytes - 1) // window_bytes
            k_hbm += min(m["candidate_k_unique_bytes"], buckets * window_bytes)
        else:
            # No finite bucket (raw block sort): each block is its own window.
            k_hbm += m["candidate_k_unique_bytes"]
        permute += m["candidate_permute_bytes"]
    return {
        "entries": sum(m["candidate_entries"] for m in window_measurements),
        "q_bytes_per_row_tile": 32 * 128,
        "q_logical_bytes_total": q_logical,
        "q_tile_bytes": 32 * 128 * max(
            1, max((m["candidate_bm"] for m in window_measurements), default=1)
        ),
        "q_table_bytes": q_table,
        "q_table_fits_l2": q_table <= 8 * 1024 * 1024,
        "q_hbm_modeled_bytes": q_hbm,
        "q_hbm_model": "q_table_per_tile",
        "bucket_shift": next(iter(bucket_shifts), -1),
        "k_window_bytes": sorted(
            {m["candidate_bucket_k_bytes"] for m in window_measurements}
        ),
        "bucket_k_bytes": sorted(
            {m["candidate_bucket_k_bytes"] for m in window_measurements}
        ),
        "bn_k_bytes": sorted(
            {m["candidate_bn_k_bytes"] for m in window_measurements}
        ),
        "k_logical_bytes_total": sum(
            m["candidate_entries"] * 8 * 128 for m in window_measurements
        ),
        "k_hbm_modeled_bytes": k_hbm,
        "k_unique_bytes": sum(
            m["candidate_k_unique_bytes"] for m in window_measurements
        ),
        "permute_bytes_total": permute,
        "sorted_store_bytes_total": permute // 2,
        "modeled_from_schedule": True,
    }


def run_plan(
    plan_path: Path,
    out_path: Path,
    *,
    timeout_seconds: int = 3600,
    correctness_rows: int = 256,
    correctness_stratified: bool = False,
    num_trials: int = 7,
    benchmark: Path | None = None,
) -> dict:
    """Measure every chunk with the standalone harness and aggregate the times.

    One ``bench/benchmark.py --only <chunk-id>`` subprocess runs per chunk, so
    the timing policy, correctness gate, device identity, and idle checks are
    exactly the single-workload harness. The aggregate is the ratio of summed
    chunk medians (event) and summed wall medians, i.e. the production request
    executed chunk by chunk.
    """
    benchmark = benchmark or BENCH_DIR / "benchmark.py"
    rows = _read_plan(plan_path)
    if not rows:
        raise ValueError(f"{plan_path}: empty plan")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir = out_path.parent / f"{out_path.stem}.chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    measurements = []
    for plan_row in rows:
        chunk_out = chunk_dir / f"chunk-{int(plan_row['chunk_index']):02d}.jsonl"
        command = [
            sys.executable,
            str(benchmark),
            "--workloads",
            str(plan_path),
            "--only",
            plan_row["id"],
            "--out",
            str(chunk_out),
            "--correctness-rows",
            str(correctness_rows),
            "--num-trials",
            str(num_trials),
        ]
        if correctness_stratified:
            command.append("--correctness-stratified")
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=dict(os.environ),
        )
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip()[-2000:]
            raise RuntimeError(
                f"chunk {plan_row['id']} benchmark exited "
                f"{completed.returncode}: {tail}"
            )
        measurements.append(_chunk_measurement(plan_row, chunk_out))

    return _aggregate_measurements(
        rows,
        measurements,
        plan_path,
        out_path,
        correctness_rows=correctness_rows,
        correctness_stratified=correctness_stratified,
        num_trials=num_trials,
    )


def reaggregate_plan(
    plan_path: Path,
    chunks_dir: Path,
    out_path: Path,
    *,
    correctness_rows: int = 256,
    correctness_stratified: bool = False,
    num_trials: int = 7,
) -> dict:
    """Rebuild the aggregate metadata from existing per-chunk records.

    No timing is re-measured: every chunk JSONL is the original measured
    record, and the run ids are preserved. This is used when only the
    aggregate's derived metadata/linter contract changes.
    """
    rows = _read_plan(plan_path)
    if not rows:
        raise ValueError(f"{plan_path}: empty plan")
    measurements = []
    for plan_row in rows:
        chunk_out = chunks_dir / f"chunk-{int(plan_row['chunk_index']):02d}.jsonl"
        if not chunk_out.is_file():
            raise ValueError(f"{chunk_out}: missing chunk record")
        measurements.append(_chunk_measurement(plan_row, chunk_out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return _aggregate_measurements(
        rows,
        measurements,
        plan_path,
        out_path,
        correctness_rows=correctness_rows,
        correctness_stratified=correctness_stratified,
        num_trials=num_trials,
    )


def _aggregate_measurements(
    rows,
    measurements,
    plan_path: Path,
    out_path: Path,
    *,
    correctness_rows: int,
    correctness_stratified: bool,
    num_trials: int,
) -> dict:
    """Assemble the aggregate record from already-measured chunk records."""
    _check_same_device(measurements)
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    for measurement in measurements:
        chunk_sha = measurement["provenance"].get("workloads_sha256")
        if chunk_sha and chunk_sha != plan_sha:
            raise ValueError(
                f"chunk {measurement['id']} was measured with plan {chunk_sha}, "
                f"not {plan_sha}"
            )
    total_baseline_us = sum(m["baseline_median_us"] for m in measurements)
    total_candidate_us = sum(
        m["candidate_effective_median_us"] for m in measurements
    )
    total_baseline_wall_us = sum(
        m["baseline_wall_median_us"] for m in measurements
    )
    total_candidate_wall_us = sum(
        m["candidate_wall_median_us"] for m in measurements
    )
    event_speedup = total_baseline_us / total_candidate_us
    wall_speedup = total_baseline_wall_us / total_candidate_wall_us
    # Derive the work model from the measured plan, not the hard-gate table:
    # a production lc-threshold dispatch marks more chunks fallback.
    plan_full_work = sum(chunk_full_work(row["start"], row["end"]) for row in rows)
    plan_eligible_rows = sum(
        int(row["shapes"]["rows"]) for row in rows if not row["fallback"]
    )
    plan_eligible_work = sum(
        chunk_full_work(row["start"], row["end"])
        for row in rows
        if not row["fallback"]
    )
    plan_candidate_work = plan_eligible_rows * TOPK_BLOCKS * BLOCK_SIZE
    plan_ineligible_work = plan_full_work - plan_eligible_work
    plan_reduction = plan_full_work / (plan_candidate_work + plan_ineligible_work)
    target_denominator = (
        plan_full_work / TARGET_AGGREGATE_SPEEDUP - plan_ineligible_work
    )
    work_model = {
        "chunk_count": len(rows),
        "eligible_chunks": sum(1 for row in rows if not row["fallback"]),
        "eligible_rows": plan_eligible_rows,
        "full_work": plan_full_work,
        "candidate_work": plan_candidate_work,
        "ineligible_work": plan_ineligible_work,
        "eligible_work": plan_eligible_work,
        "aggregate_reduction": plan_reduction,
        "required_operator_speedup": (
            plan_eligible_work / target_denominator
            if target_denominator > 0
            else float("inf")
        ),
    }
    work_model["target"] = TARGET_AGGREGATE_SPEEDUP
    work_model["measured_chunk_count"] = len(measurements)
    total_entries = sum(m["candidate_entries"] for m in measurements)
    total_segments = sum(m["candidate_segments"] for m in measurements)
    block_rows = sum(
        m["rows"] for m in measurements if m["candidate_entries"] > 0
    )
    row_tiles = {
        m["candidate_row_tile"]
        for m in measurements
        if m["candidate_entries"] > 0 and m["candidate_row_tile"] > 0
    }
    if len(row_tiles) > 1:
        raise ValueError(f"aggregate mixes candidate row tiles: {sorted(row_tiles)}")
    row_tile = next(iter(row_tiles), 0)
    q_tile_bytes = row_tile * 32 * 128
    q_table_bytes = block_rows * 32 * 128
    q_tile_fits_l2 = bool(row_tile and q_tile_bytes <= 8 * 1024 * 1024)
    q_hbm_modeled_bytes = (
        0
        if not row_tile
        else q_table_bytes
        if q_tile_fits_l2
        else q_table_bytes
        * max(1, (max((m["rows"] for m in measurements), default=1) + row_tile - 1) // row_tile)
    )
    if row_tile:
        work_model["block_major_traffic"] = {
            "entries": total_entries,
            "segments": total_segments,
            "row_tile": row_tile,
            "q_bytes_per_entry": 32 * 128,
            "q_logical_bytes_total": total_entries * 32 * 128,
            "q_bytes_total": total_entries * 32 * 128,
            "q_tile_bytes": q_tile_bytes,
            "q_table_bytes": q_table_bytes,
            "q_tile_fits_l2": q_tile_fits_l2,
            "q_table_fits_l2": bool(row_tile and q_table_bytes <= 8 * 1024 * 1024),
            "q_hbm_modeled_bytes": q_hbm_modeled_bytes,
            "q_hbm_model": "q_table_once" if q_tile_fits_l2 else "q_table_per_tile",
            "k_bytes_total": total_segments * 8 * 128,
            "k_unique_bytes": sum(
                m["candidate_k_unique_bytes"] for m in measurements
            ),
            "store_bytes_total": total_entries * 8 * 4,
            "modeled_from_schedule": True,
        }
    window_traffic = _window_traffic(measurements)
    if window_traffic is not None:
        work_model["window_traffic"] = window_traffic
    work_model["l2_bytes"] = 8 * 1024 * 1024

    provenance = measurements[0]["provenance"]
    provenance = {key: value for key, value in provenance.items() if key != "event"}
    last_summary = measurements[-1]["summary"]
    total_rows = sum(int(row["shapes"]["rows"]) for row in rows)
    eligible_rows = sum(
        int(row["shapes"]["rows"]) for row in rows if not row["fallback"]
    )
    eligible_chunks = sum(1 for row in rows if not row["fallback"])
    dispatch_min_lc_values = sorted(
        {int(m["candidate_dispatch_min_lc"]) for m in measurements}
    )
    if len(dispatch_min_lc_values) > 1:
        raise ValueError(
            f"aggregate mixes dispatch min_lc values: {dispatch_min_lc_values}"
        )
    dispatch_min_lc = (
        dispatch_min_lc_values[0] if dispatch_min_lc_values else 0
    )
    plan_meta = {
        "path": str(plan_path),
        "sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "chunk_count": len(rows),
        "total_rows": total_rows,
        "eligible_chunks": eligible_chunks,
        "eligible_rows": eligible_rows,
        "production": len(rows) == 16 and total_rows == TOTAL_ROWS,
        "hard_gate_plan": (
            eligible_chunks == 13 and eligible_rows == 105_968
        ),
        "dispatch_min_lc": dispatch_min_lc,
        "correctness_rows": correctness_rows,
        "correctness_policy": (
            "stratified_first_last" if correctness_stratified else "prefix"
        ),
        "num_trials": num_trials,
    }
    record = result_schema.aggregate_record(
        provenance,
        chunks=[
            {
                key: value
                for key, value in measurement.items()
                if key not in ("provenance", "summary")
            }
            for measurement in measurements
        ],
        aggregate_speedup_event=event_speedup,
        aggregate_speedup_wall=wall_speedup,
        target=TARGET_AGGREGATE_SPEEDUP,
        # Wall latency is the judging metric (plan AC-9); the event speedup is
        # reported alongside as the explanatory, dispatch-free view.
        meets_target=wall_speedup >= TARGET_AGGREGATE_SPEEDUP,
        work_model=work_model,
        idle_after=last_summary.get("idle_after", {}),
        plan=plan_meta,
    )
    record["chunk_run_ids"] = [measurement["run_id"] for measurement in measurements]
    out_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return record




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

    chunk_list = chunks()
    check("chunk_count", len(chunk_list) == 16)
    check("chunk_rows_sum", sum(end - start for start, end in chunk_list) == TOTAL_ROWS)
    check(
        "chunk_contiguous",
        all(chunk_list[i][1] == chunk_list[i + 1][0] for i in range(len(chunk_list) - 1)),
    )
    check(
        "first_three_ineligible",
        all(not chunk_eligible(end) for _, end in chunk_list[:3]),
    )
    check("fourth_eligible", chunk_eligible(chunk_list[3][1]))
    result = model(operator_speedup=2.0)
    check("eligible_chunks_13", result["eligible_chunks"] == 13)
    check("eligible_rows_105968", result["eligible_rows"] == 105_968)
    check(
        "full_work_triangular",
        result["full_work"] == TOTAL_ROWS * (TOTAL_ROWS + 1) // 2,
    )
    check("aggregate_reduction_band", 4.0 <= result["aggregate_reduction"] <= 4.3)
    check("speedup_at_1_is_1", abs(model(1.0)["aggregate_speedup"] - 1.0) < 1e-12)
    check(
        "speedup_monotonic",
        model(3.0)["aggregate_speedup"] > model(2.0)["aggregate_speedup"],
    )
    check("meets_at_2", model(2.0)["meets_target"] is True)
    check("fails_at_1p2", model(1.2)["meets_target"] is False)
    check(
        "required_speedup_consistent",
        abs(
            model(model(2.0)["required_operator_speedup"])["aggregate_speedup"]
            - TARGET_AGGREGATE_SPEEDUP
        )
        < 1e-9,
    )
    synthetic = aggregate_from_times([10.0, 10.0], [10.0, 5.0])
    check(
        "synthetic_time_weighting",
        abs(synthetic["aggregate_speedup"] - 20.0 / 15.0) < 1e-12,
    )

    plan = chunk_workloads()
    check("plan_chunk_count_16", len(plan) == 16)
    check("plan_ids_unique", len({row["id"] for row in plan}) == 16)
    check(
        "plan_chunk_indices_sequential",
        [row["chunk_index"] for row in plan] == list(range(16)),
    )
    check(
        "plan_rows_cover_total",
        sum(row["shapes"]["rows"] for row in plan) == TOTAL_ROWS
        and plan[-1]["shapes"]["rows"] == 5_552
        and all(
            row["shapes"]["rows"] == CHUNK_ROWS for row in plan[:-1]
        ),
    )
    check(
        "plan_gate_matches_model",
        all(
            (not row["fallback"]) == chunk_eligible(row["end"])
            for row in plan
        ),
    )
    check(
        "plan_first_three_fallback_rest_eligible",
        all(row["fallback"] for row in plan[:3])
        and all(not row["fallback"] for row in plan[3:]),
    )
    check(
        "plan_eligible_rows_105968",
        sum(
            row["shapes"]["rows"] for row in plan if not row["fallback"]
        )
        == 105_968,
    )
    check(
        "plan_lc_window",
        all(
            row["shapes"]["lc_min"] == row["start"] + 1
            and row["shapes"]["lc_max"] == row["end"]
            and row["scalars"]["lc"] == row["end"]
            for row in plan
        ),
    )
    check(
        "plan_width_and_topk_cap",
        all(
            row["shapes"]["candidate_width"]
            == row["shapes"]["n_blocks"] * BLOCK_SIZE
            and row["shapes"]["candidate_width"] <= row["end"]
            and row["shapes"]["n_blocks"] <= TOPK_BLOCKS
            for row in plan
        ),
    )
    check(
        "plan_work_matches_model",
        sum(chunk_full_work(row["start"], row["end"]) for row in plan)
        == model(1.0)["full_work"],
    )
    check(
        "plan_eligible_work_matches_model",
        sum(
            chunk_full_work(row["start"], row["end"])
            for row in plan
            if not row["fallback"]
        )
        == model(1.0)["eligible_work"],
    )
    check("plan_json_roundtrip", json.loads(json.dumps(plan)) == plan)
    dispatch_plan = chunk_workloads(min_lc=70_000)
    check(
        "dispatch_plan_eligible_chunks_8",
        sum(not row["fallback"] for row in dispatch_plan) == 8,
    )
    check(
        "dispatch_plan_eligible_rows_64128",
        sum(
            row["shapes"]["rows"] for row in dispatch_plan if not row["fallback"]
        )
        == 64_128,
    )
    check(
        "dispatch_plan_threshold_boundary",
        all(row["fallback"] for row in dispatch_plan[:8])
        and all(not row["fallback"] for row in dispatch_plan[8:]),
    )
    check(
        "plan_public_workload_keeps_chunk_fields",
        all(
            result_schema.public_workload(row).get("aggregate_chunk") is True
            and result_schema.public_workload(row).get("chunk_index")
            == row["chunk_index"]
            and result_schema.public_workload(row).get("start") == row["start"]
            and result_schema.public_workload(row).get("end") == row["end"]
            for row in plan
        ),
    )
    fake_window = [
        {
            "candidate_schedule": "window",
            "candidate_entries": 1_000,
            "candidate_bucket_shift": 8,
            "candidate_n_tiles": 64,
            "candidate_k_window_bytes": 256 * 1024,
            "candidate_bn_k_bytes": 256 * 128,
            "candidate_bucket_k_bytes": 256 * 1024,
            "candidate_k_unique_bytes": 2 * 1024 * 1024,
            "candidate_permute_bytes": 2 * 8_368 * 16_384 * 4,
            "candidate_bm": 4,
            "rows": 8_368,
        }
    ]
    traffic = _window_traffic(fake_window)
    check(
        "window_q_logical_once_per_row_tile",
        traffic["q_logical_bytes_total"] == 8_368 * 64 * 32 * 128,
    )
    check(
        "window_q_hbm_per_tile_when_table_exceeds_l2",
        traffic["q_hbm_modeled_bytes"] == 8_368 * 32 * 128 * 64,
    )
    check(
        "window_k_hbm_one_bucket_sweep",
        traffic["k_hbm_modeled_bytes"] == 2 * 1024 * 1024,
    )
    check(
        "window_bn_and_bucket_bytes_separate",
        traffic["bn_k_bytes"] == [256 * 128]
        and traffic["bucket_k_bytes"] == [256 * 1024],
    )
    check(
        "window_k_logical",
        traffic["k_logical_bytes_total"] == 1_000 * 8 * 128,
    )
    check(
        "window_permute_bytes",
        traffic["permute_bytes_total"] == 2 * 8_368 * 16_384 * 4,
    )
    check(
        "window_traffic_absent_for_per_row",
        _window_traffic([{"candidate_schedule": "per_row_identity", "candidate_entries": 1}])
        is None,
    )
    print(f"{checks - failures}/{checks} aggregate checks passed")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator-speedup", type=float, default=2.0)
    parser.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="write the 16 production chunk workloads to this JSON path",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="measure the plan with bench/benchmark.py and write the aggregate",
    )
    parser.add_argument(
        "--reaggregate",
        type=Path,
        default=None,
        metavar="CHUNKS_DIR",
        help=(
            "rebuild the aggregate metadata from existing per-chunk JSONLs "
            "(no timing is re-measured; run ids are preserved)"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="aggregate JSONL path for --run (default: beside the plan)",
    )
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument(
        "--correctness-rows",
        type=int,
        default=256,
        help=(
            "rows per chunk compared by the CPU correctness gate; timing "
            "covers all 8,368 production rows"
        ),
    )
    parser.add_argument(
        "--correctness-stratified",
        action="store_true",
        help=(
            "compare the first N/2 and last N/2 chunk rows instead of a "
            "prefix; recorded in the aggregate plan metadata"
        ),
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=7,
        help="timing trials per chunk (the production performance run uses 7)",
    )
    parser.add_argument(
        "--dispatch-min-lc",
        type=int,
        default=None,
        help=(
            "when writing the plan, mark chunks with lc_max below this value "
            "fallback (production performance dispatch)"
        ),
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()

    if args.reaggregate is not None:
        if args.plan is None:
            parser.error("--reaggregate requires --plan PATH")
        out = args.out or args.plan.with_name("aggregate.jsonl")
        record = reaggregate_plan(
            args.plan,
            args.reaggregate,
            out,
            correctness_rows=args.correctness_rows,
            correctness_stratified=args.correctness_stratified,
            num_trials=args.num_trials,
        )
        print(
            f"AGGREGATE chunks={len(record['chunks'])} "
            f"event_speedup={record['aggregate_speedup_event']:.4f} "
            f"wall_speedup={record['aggregate_speedup_wall']:.4f} "
            f"target={record['target']} meets={record['meets_target']} "
            f"evidence={record.get('evidence_class')} "
            f"gpu_arch={record.get('gpu_arch')} out={out}"
        )
        return 0 if record["meets_target"] else 1

    if args.plan is not None:
        info = write_plan(args.plan, min_lc=args.dispatch_min_lc)
        print(
            f"PLAN {info['path']} chunks={info['chunk_count']} "
            f"rows={info['total_rows']} eligible={info['eligible_chunks']} "
            f"sha256={info['sha256']}"
        )
        if not args.run:
            return 0
    if args.run:
        if args.plan is None:
            parser.error("--run requires --plan PATH")
        out = args.out or args.plan.with_name("aggregate.jsonl")
        record = run_plan(
            args.plan,
            out,
            timeout_seconds=args.timeout_seconds,
            correctness_rows=args.correctness_rows,
            correctness_stratified=args.correctness_stratified,
            num_trials=args.num_trials,
        )
        print(
            f"AGGREGATE chunks={len(record['chunks'])} "
            f"event_speedup={record['aggregate_speedup_event']:.4f} "
            f"wall_speedup={record['aggregate_speedup_wall']:.4f} "
            f"target={record['target']} meets={record['meets_target']} "
            f"evidence={record.get('evidence_class')} "
            f"gpu_arch={record.get('gpu_arch')} out={out}"
        )
        return 0 if record["meets_target"] else 1

    result = model(args.operator_speedup)
    print(
        "chunk start end rows lc_max eligible full_work candidate_work reduction"
    )
    for row in result["chunks"]:
        print(
            f"{row['chunk']:>2} {row['start']:>6} {row['end']:>6} {row['rows']:>5} "
            f"{row['lc_max']:>6} {str(row['eligible']):>8} {row['full_work']:>12} "
            f"{row['candidate_work']:>14} {row['reduction']:.3f}"
        )
    print(
        f"chunks={result['chunk_count']} eligible={result['eligible_chunks']} "
        f"eligible_rows={result['eligible_rows']}"
    )
    print(
        f"full_work={result['full_work']} candidate_work={result['candidate_work']} "
        f"aggregate_reduction={result['aggregate_reduction']:.4f}"
    )
    print(
        f"operator_speedup={result['operator_speedup']:.3f} "
        f"aggregate_speedup={result['aggregate_speedup']:.4f} "
        f"target={result['target']} meets={result['meets_target']}"
    )
    print(
        f"required_operator_speedup_for_{result['target']}x="
        f"{result['required_operator_speedup']:.4f}"
    )
    return 0 if result["meets_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
