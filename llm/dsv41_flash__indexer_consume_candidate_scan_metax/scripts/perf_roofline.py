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
import json
import platform
import statistics
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent.parent / "bench"
TASK_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(TASK_DIR / "solution"))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

import adapter  # noqa: E402
from candidate_scores import (  # noqa: E402
    build_candidate_schedule,
    build_schedule_with_timing,
    make_candidate_launcher,
)

DEFAULT_WORKLOAD = "tail_lc131k_m1024_b512m"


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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=DEFAULT_WORKLOAD)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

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
    width = n_blocks * int(workload["shapes"]["block_size"])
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

    copy_us, copy_gbps = _copy_bandwidth_us(1024 * 1024 * 1024)
    baseline_fn = lambda: adapter.call_baseline(
        workload, inputs, case["baseline_outputs"]
    )
    baseline_us = _time_us(baseline_fn, inner=1, reps=5)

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

    report = {
        "event": "perf_roofline",
        "measurement_status": "gpu_measured",
        "gate_status": "PARTIAL",
        "task": "dsv41_flash__indexer_consume_candidate_scan_metax",
        "evidence_class": "non_deploy",
        "gpu_arch": "C500",
        "workload": args.only,
        "gpu": torch.cuda.get_device_name(device),
        "host": platform.node(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "triton": triton.__version__,
        },
        "shape": {"rows": rows, "n_blocks": n_blocks, "width": width},
        "copy_bandwidth": {
            "bytes_per_direction": 1024 * 1024 * 1024,
            "copy_us": copy_us,
            "gbps_read_plus_write": copy_gbps,
        },
        "schedule": {
            "stable_sort_us": schedule_median,
            "one_shot_us": schedule_us,
        },
        "baseline_us": baseline_us,
        "load_only_us": load_only_us,
        "kernels": kernel_rows,
        "best": best,
        "profiler": profiler,
        "profiler_error": profiler_error,
        "no_go": bool(best is not None and best["speedup_vs_baseline"] < 2.0),
        "note": (
            "copy bandwidth and torch.profiler are measured; MACA exposes no "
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
