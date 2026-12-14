#!/usr/bin/env python3
"""C500 NON-DEPLOY performance roofline for the candidate-only scorer.

This is a diagnostic, not a gate record. MACA exposes no hardware counters, so
the roofline uses a measured copy bandwidth, a K-load-only Triton kernel, the
schedule construction cost, and ``torch.profiler`` per-kernel device time. It
writes one JSON object with ``evidence_class=non_deploy`` and
``gpu_arch=C500``; it never claims C550 evidence.

Usage:
    KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=5 REMOTE_GPU_ID=5 \
      CUDA_VISIBLE_DEVICES=5 MACA_VISIBLE_DEVICES=5 \
      KDA_EVIDENCE_CLASS=non_deploy \
      python -I scripts/perf_roofline.py --out /tmp/perf_roofline.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent.parent / "bench"
TASK_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(TASK_DIR / "solution"))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

import adapter  # noqa: E402
import metax_gate  # noqa: E402
import result_schema  # noqa: E402
from candidate_scores import (  # noqa: E402
    build_block_major_schedule,
    build_block_major_schedule_with_timing,
    build_candidate_schedule,
    build_schedule_with_timing,
    build_window_schedule_with_timing,
    make_candidate_launcher,
)

DEFAULT_WORKLOAD = "tail_lc131k_m1024_b512m"
BLOCK_MAJOR_ROW_TILE = 512
BLOCK_MAJOR_DOT_M = 16
WINDOW_BUCKET_SHIFT = 8
WINDOW_BM = 8
WINDOW_BN = 256
L2_BYTES = 8 * 1024 * 1024


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except (PackageNotFoundError, ValueError, OSError):
        return "unavailable"


def _smi_versions() -> dict[str, str]:
    try:
        output = subprocess.check_output(
            ["mx-smi"], text=True, stderr=subprocess.STDOUT, timeout=15
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"maca": f"unavailable: {exc}", "driver": "unavailable"}
    found = {}
    import re

    for key, pattern in (
        ("maca", r"MACA Version:\s*(\S+)"),
        ("driver", r"Kernel Mode Driver Version:\s*(\S+)"),
        ("mx_smi", r"MX-SMI\s+(\d+(?:\.\d+)*)"),
    ):
        match = re.search(pattern, output)
        found[key] = match.group(1) if match else "unavailable"
    return found


def _pci_bus_id(physical_id: int) -> str:
    listing = subprocess.check_output(
        ["mx-smi", "-L"], text=True, stderr=subprocess.STDOUT, timeout=15
    )
    return result_schema.pci_bus_id_from_listing(listing, physical_id)


def _gpu_uuid(physical_id: int) -> str:
    props = torch.cuda.get_device_properties(0)
    text = str(getattr(props, "uuid", ""))
    if result_schema.UUID_RE.match(text):
        return text
    listing = subprocess.check_output(
        ["mx-smi", "-L"], text=True, stderr=subprocess.STDOUT, timeout=15
    )
    return result_schema.uuid_from_listing(listing, physical_id)


@triton.jit
def _load_only(
    KP, SB, SIDX, LENS, OUT,
    width, n, lc, kcols, rows,
    D: tl.constexpr, BLOCK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
):
    row_base = tl.program_id(0) * BM
    rank = tl.program_id(1) * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    in_range = rank < width
    off = rank % BLOCK
    for bi in tl.static_range(0, BM):
        row = row_base + bi
        rowmask = row < rows
        sb_mask = rowmask & in_range
        block_idx = rank // BLOCK
        block = tl.load(SB + row * n + block_idx, mask=sb_mask, other=-1)
        slot_index = tl.load(SIDX + row * n + block_idx, mask=sb_mask, other=0)
        slot = slot_index * BLOCK + off
        pos = block * BLOCK + off
        length = tl.load(LENS + row, mask=rowmask, other=0)
        valid = (
            sb_mask
            & (block >= 0)
            & (pos < length)
            & (pos < lc)
            & (pos < kcols)
        )
        k = tl.load(KP + pos[:, None] * D + d[None, :], mask=valid[:, None], other=0)
        summed = tl.sum(k.to(tl.int32), axis=1)
        tl.store(OUT + row * width + slot, summed.to(tl.float32), mask=sb_mask)


def _time_us(fn, *, inner=2, reps=3) -> float:
    fn()
    fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        torch.cuda.synchronize()
        values.append(start.elapsed_time(end) * 1000.0 / inner)
    return statistics.median(values)


def _copy_bandwidth_us(size_bytes: int) -> tuple[float, float]:
    count = max(1, size_bytes // 2)
    src = torch.empty(count, dtype=torch.int8, device="cuda")
    dst = torch.empty_like(src)
    us = _time_us(lambda: dst.copy_(src), inner=1, reps=5)
    gbps = 2.0 * count / us / 1e3  # read + write
    return us, gbps


def _profiler_summary(launch, iterations: int = 3) -> list[dict]:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iterations):
            launch()
        torch.cuda.synchronize()
    rows = []
    for event in prof.key_averages():
        device_us = getattr(event, "self_device_time_total", 0.0)
        if device_us <= 0:
            continue
        rows.append(
            {
                "name": event.key,
                "self_device_us": float(device_us),
                "calls": int(getattr(event, "count", 0)),
            }
        )
    rows.sort(key=lambda row: row["self_device_us"], reverse=True)
    return rows[:12]


def _profiler_kernel_us(rows: list[dict], name: str) -> float:
    """Per-call self device time for one profiler entry, or 0 if absent."""
    for row in rows or []:
        if row.get("name") == name:
            calls = max(1, int(row.get("calls", 1)))
            return float(row.get("self_device_us", 0.0)) / calls
    return 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=DEFAULT_WORKLOAD)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    physical_id = metax_gate.assert_device_identity()
    run_identity_info = metax_gate.run_identity(TASK_DIR)
    idle_before = metax_gate.assert_idle(physical_id, "before")
    listing_pci = _pci_bus_id(physical_id)
    listing_uuid = _gpu_uuid(physical_id)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    workloads = json.loads((BENCH_DIR / "workloads.json").read_text(encoding="utf-8"))
    workload = next(
        (row for row in workloads if row.get("id") == args.only), None
    )
    if workload is None:
        raise SystemExit(f"unknown workload {args.only!r}")

    case = adapter.make_case(workload, device=device, seed=1234)
    inputs = case["inputs"]
    rows, n_blocks = inputs["blocks"].shape
    candidate_width = n_blocks * int(workload["shapes"]["block_size"])
    k_columns = int(inputs["k_payload"].shape[0])
    width = candidate_width
    identity = torch.arange(
        n_blocks, device=device, dtype=torch.int32
    ).expand(rows, n_blocks).contiguous()
    sorted_blocks, slot_index = build_candidate_schedule(inputs["blocks"])
    original_schedule = (inputs["blocks"].to(torch.int32).contiguous(), identity)
    sorted_contiguous = (sorted_blocks, identity)
    sorted_scatter = (sorted_blocks, slot_index)

    schedule_built, schedule_us = build_schedule_with_timing(inputs["blocks"])
    del schedule_built
    schedule_median = _time_us(
        lambda: build_candidate_schedule(inputs["blocks"]), inner=1, reps=5
    )

    block_schedule, block_schedule_us = build_block_major_schedule_with_timing(
        inputs["blocks"], BLOCK_MAJOR_ROW_TILE
    )
    block_entries = int(block_schedule["entries"])
    block_segments = int(block_schedule["n_segments"])
    block_launch = make_candidate_launcher(
        inputs["q"],
        inputs["w"],
        inputs["k_payload"],
        inputs["k_scale"],
        inputs["blocks"],
        inputs["lens"],
        inputs["lc"],
        case["candidate_outputs"],
        schedule_mode="block_major",
        block_schedule=block_schedule,
        row_tile=BLOCK_MAJOR_ROW_TILE,
        dot_m=BLOCK_MAJOR_DOT_M,
    )
    block_kernel_us = _time_us(block_launch, inner=2, reps=3)
    block_profiler = _profiler_summary(block_launch)
    block_traffic = {
        "entries": block_entries,
        "segments": block_segments,
        "q_bytes_per_entry": 32 * 128,
        "q_logical_bytes_total": block_entries * 32 * 128,
        "q_bytes_total": block_entries * 32 * 128,
        "q_tile_bytes": BLOCK_MAJOR_ROW_TILE * 32 * 128,
        "q_table_bytes": rows * 32 * 128,
        "q_tile_fits_l2": BLOCK_MAJOR_ROW_TILE * 32 * 128 <= L2_BYTES,
        "q_table_fits_l2": rows * 32 * 128 <= L2_BYTES,
        "q_hbm_modeled_bytes": (
            rows * 32 * 128
            if BLOCK_MAJOR_ROW_TILE * 32 * 128 <= L2_BYTES
            else rows * 32 * 128
            * ((rows + BLOCK_MAJOR_ROW_TILE - 1) // BLOCK_MAJOR_ROW_TILE)
        ),
        "q_hbm_model": (
            "q_table_once"
            if BLOCK_MAJOR_ROW_TILE * 32 * 128 <= L2_BYTES
            else "q_table_per_tile"
        ),
        "k_bytes_per_segment": 8 * 128,
        "k_bytes_total": block_segments * 8 * 128,
        "k_unique_bytes": k_columns * 128,
        "store_bytes_total": block_entries * 8 * 4,
        "prefill_bytes_total": rows * width * 4,
        "entry_index_bytes_total": block_entries * 2 * 4,
    }

    window, window_schedule_us = build_window_schedule_with_timing(
        inputs["blocks"], WINDOW_BUCKET_SHIFT
    )
    window_sorted_output = torch.empty_like(case["candidate_outputs"])
    window_launch = make_candidate_launcher(
        inputs["q"],
        inputs["w"],
        inputs["k_payload"],
        inputs["k_scale"],
        inputs["blocks"],
        inputs["lens"],
        inputs["lc"],
        case["candidate_outputs"],
        schedule=window["schedule"],
        schedule_mode="window",
        bm=WINDOW_BM,
        bn=WINDOW_BN,
        num_warps=4,
        num_stages=1,
        out_sorted=True,
        rank_of_col=window["rank_of_col"],
        sorted_output=window_sorted_output,
    )
    window_kernel_us = _time_us(window_launch, inner=2, reps=3)
    window_profiler = _profiler_summary(window_launch)
    window_entries = int((inputs["blocks"] >= 0).sum().item())
    window_n_tiles = (candidate_width + WINDOW_BN - 1) // WINDOW_BN
    window_bn_bytes = WINDOW_BN * 128
    window_bytes = (1 << WINDOW_BUCKET_SHIFT) * 8 * 128
    window_buckets = (k_columns + window_bytes // 128 - 1) // (window_bytes // 128)
    window_traffic = {
        "entries": window_entries,
        "q_bytes_per_row_tile": 32 * 128,
        "q_logical_bytes_total": rows * window_n_tiles * 32 * 128,
        "q_tile_bytes": WINDOW_BM * 32 * 128,
        "q_table_bytes": rows * 32 * 128,
        "q_table_fits_l2": rows * 32 * 128 <= L2_BYTES,
        "q_hbm_modeled_bytes": (
            rows * 32 * 128
            if rows * 32 * 128 <= L2_BYTES
            else rows * 32 * 128 * window_n_tiles
        ),
        "q_hbm_model": "q_table_per_tile",
        "bucket_shift": WINDOW_BUCKET_SHIFT,
        "k_window_bytes": window_bytes,
        "bucket_k_bytes": window_bytes,
        "bn_k_bytes": window_bn_bytes,
        "k_logical_bytes_total": window_entries * 8 * 128,
        "k_hbm_modeled_bytes": min(k_columns * 128, window_buckets * window_bytes),
        "k_unique_bytes": k_columns * 128,
        "permute_bytes_total": 2 * rows * candidate_width * 4,
        "sorted_store_bytes_total": rows * candidate_width * 4,
        "modeled_from_schedule": True,
    }

    copy_us, copy_gbps = _copy_bandwidth_us(1024 * 1024 * 1024)
    baseline_fn = lambda: adapter.call_baseline(
        workload, inputs, case["baseline_outputs"]
    )
    baseline_us = _time_us(baseline_fn, inner=1, reps=5)
    block_effective_us = block_kernel_us + block_schedule_us
    block_speedup = (
        baseline_us / block_effective_us if block_effective_us > 0 else float("inf")
    )
    window_effective_us = window_kernel_us + window_schedule_us
    window_speedup = (
        baseline_us / window_effective_us
        if window_effective_us > 0
        else float("inf")
    )

    kernel_rows = []
    for label, schedule, schedule_cost_us in (
        ("original", original_schedule, 0.0),
        ("sorted_contiguous", sorted_contiguous, schedule_median),
        ("sorted_scatter", sorted_scatter, schedule_median),
    ):
        for bm, bn, warps in (
            (1, 128, 4),
            (1, 256, 4),
            (2, 256, 4),
            (4, 128, 4),
            (4, 256, 4),
            (8, 256, 4),
            (4, 256, 8),
        ):
            try:
                launch = make_candidate_launcher(
                    inputs["q"],
                    inputs["w"],
                    inputs["k_payload"],
                    inputs["k_scale"],
                    inputs["blocks"],
                    inputs["lens"],
                    inputs["lc"],
                    case["candidate_outputs"],
                    schedule=schedule,
                    bm=bm,
                    bn=bn,
                    num_warps=warps,
                )
                kernel_us = _time_us(launch, inner=2, reps=3)
            except Exception as exc:  # noqa: BLE001 - record the failure
                kernel_rows.append(
                    {
                        "schedule": label,
                        "bm": bm,
                        "bn": bn,
                        "warps": warps,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            effective_us = kernel_us + schedule_cost_us
            kernel_rows.append(
                {
                    "schedule": label,
                    "bm": bm,
                    "bn": bn,
                    "warps": warps,
                    "kernel_us": kernel_us,
                    "schedule_us": schedule_cost_us,
                    "effective_us": effective_us,
                    "speedup_vs_baseline": baseline_us / effective_us,
                }
            )

    # K-load-only floor with the sorted-contiguous schedule and BM=4/BN=256.
    load_only_us = None
    try:
        grid = (triton.cdiv(rows, 4), triton.cdiv(width, 256))
        load_launch = lambda: _load_only[grid](
            inputs["k_payload"],
            sorted_blocks,
            identity,
            inputs["lens"],
            case["candidate_outputs"],
            width,
            n_blocks,
            inputs["lc"],
            inputs["k_payload"].shape[0],
            rows,
            D=128,
            BLOCK=8,
            BN=256,
            BM=4,
            num_warps=4,
        )
        load_only_us = _time_us(load_launch, inner=2, reps=3)
    except Exception as exc:  # noqa: BLE001
        load_only_us = f"{type(exc).__name__}: {exc}"

    best = min(
        (
            row
            for row in kernel_rows
            if "effective_us" in row and row["schedule_us"] >= 0
        ),
        key=lambda row: row["effective_us"],
        default=None,
    )
    profiler = []
    profiler_error = None
    if best is not None:
        schedule = (
            original_schedule
            if best["schedule"] == "original"
            else sorted_contiguous
            if best["schedule"] == "sorted_contiguous"
            else sorted_scatter
        )
        launch = make_candidate_launcher(
            inputs["q"],
            inputs["w"],
            inputs["k_payload"],
            inputs["k_scale"],
            inputs["blocks"],
            inputs["lens"],
            inputs["lc"],
            case["candidate_outputs"],
            schedule=schedule,
            bm=int(best["bm"]),
            bn=int(best["bn"]),
            num_warps=int(best["warps"]),
        )
        try:
            profiler = _profiler_summary(launch)
        except Exception as exc:  # noqa: BLE001 - profiler is diagnostic
            profiler_error = f"{type(exc).__name__}: {exc}"

    # Drop every large live tensor before the post-run idle probe. The
    # profiler and the baseline/kernel cases hold several GiB of outputs; the
    # probe must see the device as the next caller will, not our retained
    # measurement buffers.
    del (
        block_launch,
        block_schedule,
        window_launch,
        window,
        window_sorted_output,
        baseline_fn,
        inputs,
        case,
    )
    if best is not None:
        del launch
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    time.sleep(2.0)
    idle_after = metax_gate.assert_idle(physical_id, "after")

    command = " ".join(sys.argv)
    env_prefix = " ".join(
        f"{key}={os.environ.get(key, '')}"
        for key in (
            "KDA_GPU_SLOT_ASSIGNED",
            "KDA_GPU_ID",
            "REMOTE_GPU_ID",
            "CUDA_VISIBLE_DEVICES",
            "MACA_VISIBLE_DEVICES",
            "KDA_EVIDENCE_CLASS",
        )
    )
    report = {
        "event": "perf_roofline",
        "measurement_status": "gpu_measured",
        "gate_status": "PARTIAL",
        "task": "dsv41_flash__indexer_consume_candidate_scan_metax",
        "evidence_class": os.environ.get("KDA_EVIDENCE_CLASS", "non_deploy"),
        "gpu_arch": "C500",
        "workload": args.only,
        "gpu": torch.cuda.get_device_name(device),
        "host": platform.node(),
        "hostname": platform.node(),
        "command": f"{env_prefix} {command}".strip(),
        "run_id": run_identity_info.get("run_id"),
        "task_code_sha256": run_identity_info.get("task_code_sha256"),
        "physical_gpu_id": physical_id,
        "pci_bus_id": listing_pci,
        "gpu_uuid": listing_uuid,
        "idle_before": idle_before,
        "idle_after": idle_after,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "triton": triton.__version__,
            "deep_gemm": _pkg_version("deep_gemm"),
            **_smi_versions(),
            "task_code_sha256": run_identity_info.get("task_code_sha256"),
        },
        "shape": {
            "rows": rows,
            "n_blocks": n_blocks,
            "candidate_width": candidate_width,
            "k_columns": k_columns,
        },
        "copy_bandwidth": {
            "bytes_per_direction": 1024 * 1024 * 1024,
            "copy_us": copy_us,
            "gbps_read_plus_write": copy_gbps,
        },
        "schedule": {
            "stable_sort_us": schedule_median,
            "one_shot_us": schedule_us,
            "block_major_us": block_schedule_us,
            "window_us": window_schedule_us,
        },
        "baseline_us": baseline_us,
        "load_only_us": load_only_us,
        "block_major": {
            "row_tile": BLOCK_MAJOR_ROW_TILE,
            "dot_m": BLOCK_MAJOR_DOT_M,
            "schedule_us": block_schedule_us,
            "kernel_us": block_kernel_us,
            "effective_us": block_effective_us,
            "speedup_vs_baseline": block_speedup,
            "traffic_modeled_from_schedule": block_traffic,
            "profiler": block_profiler,
            "measured_on": "C500 NON-DEPLOY; modeled counts, no hardware counters",
        },
        "window": {
            "bucket_shift": WINDOW_BUCKET_SHIFT,
            "bm": WINDOW_BM,
            "bn": WINDOW_BN,
            "schedule_us": window_schedule_us,
            "closure_us": window_kernel_us,
            "compute_us": _profiler_kernel_us(window_profiler, "_candidate_kernel"),
            "permute_us": _profiler_kernel_us(window_profiler, "_permute_candidate"),
            "effective_us": window_effective_us,
            "speedup_vs_baseline": window_speedup,
            "traffic_modeled_from_schedule": window_traffic,
            "profiler": window_profiler,
            "measured_on": "C500 NON-DEPLOY; modeled counts, no hardware counters",
        },
        "l2_working_set": {
            "l2_bytes": L2_BYTES,
            "q_tile_bytes": BLOCK_MAJOR_ROW_TILE * 32 * 128,
            "q_table_bytes": rows * 32 * 128,
            "k_unique_bytes": k_columns * 128,
            "q_tile_fits_l2": BLOCK_MAJOR_ROW_TILE * 32 * 128 <= L2_BYTES,
            "q_table_fits_l2": rows * 32 * 128 <= L2_BYTES,
            "k_unique_fits_l2": k_columns * 128 <= L2_BYTES,
            "window_q_tile_bytes": WINDOW_BM * 32 * 128,
            "window_q_table_bytes": rows * 32 * 128,
            "window_q_table_fits_l2": rows * 32 * 128 <= L2_BYTES,
            "window_k_window_bytes": window_bytes,
            "window_bucket_k_bytes": window_bytes,
            "window_bn_k_bytes": window_bn_bytes,
            "window_k_window_fits_l2": window_bytes <= L2_BYTES,
        },
        "kernels": kernel_rows,
        "best": best,
        "profiler": profiler,
        "profiler_error": profiler_error,
        "target_speedup": 2.0,
        "no_go": bool(
            (best is not None and best["speedup_vs_baseline"] < 2.0)
            or block_speedup < 2.0
            or window_speedup < 2.0
        ),
        "note": (
            "copy bandwidth and torch.profiler are measured; schedule traffic "
            "counts are modeled from entries/segments because MACA exposes no "
            "hardware counters. This is NON-DEPLOY C500 diagnostic evidence."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
