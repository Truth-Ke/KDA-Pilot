#!/usr/bin/env python3
"""C500 calibration for the window schedule and candidate-order permutation.

Measures, on the frozen 131K tail with a task-local mcTriton scatter kernel:

  * bucket-schedule build (total, and the inverse-permutation alternatives);
  * the gather permutation versus a segment scatter;
  * the window closure split into ``_candidate_kernel`` and
    ``_permute_candidate`` device time via ``torch.profiler``.

This is diagnostic NON-DEPLOY evidence, not a gate record. It records the
task code hash, physical GPU identity, idle before/after, and versions.

Usage:
    KDA_GPU_SLOT_ASSIGNED=1 KDA_GPU_ID=5 REMOTE_GPU_ID=5 \
      CUDA_VISIBLE_DEVICES=5 MACA_VISIBLE_DEVICES=5 \
      KDA_EVIDENCE_CLASS=non_deploy \
      python -I scripts/window_calibration.py --out /tmp/window_calibration.json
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
    _permute_candidate,
    build_window_schedule_with_timing,
    make_candidate_launcher,
    validate_window_schedule,
)

DEFAULT_WORKLOAD = "tail_lc131k_m1024_b512m"
BUCKET_SHIFT = 8
WINDOW_BM = 8
WINDOW_BN = 256


@triton.jit
def _segment_scatter(
    SORTED, ORDER, OUT,
    width, n_blocks,
    BLOCK: tl.constexpr, BC: tl.constexpr,
):
    """Control: scatter 8-score segments to candidate order via rank->col."""
    row = tl.program_id(0)
    ranks = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = ranks < n_blocks
    col = tl.load(ORDER + row * n_blocks + ranks, mask=mask, other=0)
    offs = tl.arange(0, BLOCK)
    src = (
        row.to(tl.int64) * width
        + ranks[:, None].to(tl.int64) * BLOCK
        + offs[None, :]
    )
    dst = (
        row.to(tl.int64) * width
        + col[:, None].to(tl.int64) * BLOCK
        + offs[None, :]
    )
    values = tl.load(SORTED + src, mask=mask[:, None], other=float("-inf"))
    tl.store(OUT + dst, values, mask=mask[:, None])


def _time_us(fn, *, inner: int = 2, reps: int = 5) -> float:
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


def _profiler_us(rows: list[dict], name: str) -> float:
    for row in rows:
        if row.get("name") == name:
            calls = max(1, int(row.get("calls", 1)))
            return float(row.get("self_device_us", 0.0)) / calls
    return 0.0


def _profile(launch) -> list[dict]:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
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
    import re

    found = {}
    for key, pattern in (
        ("maca", r"MACA Version:\s*(\S+)"),
        ("driver", r"Kernel Mode Driver Version:\s*(\S+)"),
        ("mx_smi", r"MX-SMI\s+(\d+(?:\.\d+)*)"),
    ):
        match = re.search(pattern, output)
        found[key] = match.group(1) if match else "unavailable"
    return found


def _pci_uuid(physical_id: int) -> tuple[str, str]:
    listing = subprocess.check_output(
        ["mx-smi", "-L"], text=True, stderr=subprocess.STDOUT, timeout=15
    )
    return (
        result_schema.pci_bus_id_from_listing(listing, physical_id),
        result_schema.uuid_from_listing(listing, physical_id),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=DEFAULT_WORKLOAD)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    physical_id = metax_gate.assert_device_identity()
    run_identity_info = metax_gate.run_identity(TASK_DIR)
    idle_before = metax_gate.assert_idle(physical_id, "before")
    pci, uuid = _pci_uuid(physical_id)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)

    workloads = json.loads((BENCH_DIR / "workloads.json").read_text(encoding="utf-8"))
    workload = next((row for row in workloads if row.get("id") == args.only), None)
    if workload is None:
        raise SystemExit(f"unknown workload {args.only!r}")
    case = adapter.make_case(workload, device=device, seed=1234)
    inputs = case["inputs"]
    blocks = inputs["blocks"]
    rows, n_blocks = blocks.shape
    width = n_blocks * int(workload["shapes"]["block_size"])

    window, schedule_us = build_window_schedule_with_timing(blocks, BUCKET_SHIFT)
    window = validate_window_schedule(blocks, window)
    sorted_blocks, order = window["schedule"]
    rank = window["rank_of_col"]
    sorted_out = torch.empty_like(case["candidate_outputs"])
    out = case["candidate_outputs"]

    arange = (
        torch.arange(n_blocks, dtype=torch.int32, device=device)
        .expand(rows, n_blocks)
        .contiguous()
    )
    scatter_rank = torch.empty_like(rank)
    schedule_alternatives = {
        "scatter_inverse_us": _time_us(
            lambda: scatter_rank.scatter_(1, order.to(torch.int64), arange),
            inner=1,
        ),
        "argsort_inverse_us": _time_us(
            lambda: torch.argsort(order, dim=1).to(torch.int32), inner=1
        ),
        "sort_blocks_us": _time_us(
            lambda: torch.sort(blocks, dim=1, stable=True), inner=1
        ),
    }

    permute_grid = (rows, triton.cdiv(n_blocks, 32))
    gather_us = _time_us(
        lambda: _permute_candidate[permute_grid](
            sorted_out, rank, out, width, n_blocks,
            BLOCK=8, BC=32, num_warps=4,
        )
    )
    scatter_us = _time_us(
        lambda: _segment_scatter[permute_grid](
            sorted_out, order, out, width, n_blocks,
            BLOCK=8, BC=32, num_warps=4,
        )
    )

    launch = make_candidate_launcher(
        inputs["q"],
        inputs["w"],
        inputs["k_payload"],
        inputs["k_scale"],
        blocks,
        inputs["lens"],
        inputs["lc"],
        out,
        schedule=window["schedule"],
        schedule_mode="window",
        bm=WINDOW_BM,
        bn=WINDOW_BN,
        num_warps=4,
        num_stages=1,
        out_sorted=True,
        rank_of_col=rank,
        sorted_output=sorted_out,
    )
    closure_us = _time_us(launch, inner=2, reps=5)
    profiler = _profile(launch)

    del (
        case,
        inputs,
        blocks,
        window,
        sorted_blocks,
        order,
        rank,
        sorted_out,
        out,
        arange,
        scatter_rank,
        launch,
    )
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    time.sleep(2.0)
    idle_after = metax_gate.assert_idle(physical_id, "after")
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
        "event": "window_calibration",
        "measurement_status": "gpu_measured",
        "gate_status": "PARTIAL",
        "task": "dsv41_flash__indexer_consume_candidate_scan_metax",
        "evidence_class": os.environ.get("KDA_EVIDENCE_CLASS", "non_deploy"),
        "gpu_arch": "C500",
        "workload": args.only,
        "gpu": torch.cuda.get_device_name(device),
        "host": platform.node(),
        "hostname": platform.node(),
        "command": f"{env_prefix} {' '.join(sys.argv)}".strip(),
        "run_id": run_identity_info.get("run_id"),
        "task_code_sha256": run_identity_info.get("task_code_sha256"),
        "physical_gpu_id": physical_id,
        "pci_bus_id": pci,
        "gpu_uuid": uuid,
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
            "candidate_width": width,
            "bucket_shift": BUCKET_SHIFT,
            "bm": WINDOW_BM,
            "bn": WINDOW_BN,
        },
        "schedule_us": schedule_us,
        "schedule_alternatives": schedule_alternatives,
        "permutation": {
            "gather_rank_us": gather_us,
            "segment_scatter_us": scatter_us,
        },
        "window": {
            "closure_us": closure_us,
            "compute_us": _profiler_us(profiler, "_candidate_kernel"),
            "permute_us": _profiler_us(profiler, "_permute_candidate"),
            "profiler": profiler,
        },
        "note": (
            "NON-DEPLOY C500 diagnostic. Event timings; probe outputs are "
            "not used as correctness evidence."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
