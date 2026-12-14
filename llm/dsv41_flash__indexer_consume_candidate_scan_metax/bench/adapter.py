#!/usr/bin/env python3
"""Task-local adapter for the standalone MetaX benchmark template.

The adapter owns tensor creation, the deployed baseline call, the candidate
call, and the candidate-only comparison. It is imported by
``bench/benchmark.py`` through the template's adapter hook.

Baseline: the deployed ``deep_gemm.int8_mqa_logits`` (binary/API baseline).
The API allocates its own full-width output, so ``call_baseline`` copies that
result into the preallocated buffer; the copy is part of the baseline call and
is documented as an allocation/copy cost. The candidate writes into its
preallocated buffer with no allocation in the timed path.

The generated block tables are synthetic (random with replacement plus the
newest visible block) because production tables require a service capture.
Gate 1 must replace them with production tables when the coordinator window
exists; the mask and multiset tests are independent of the distribution.
"""
from __future__ import annotations

import inspect
import math
import os
import sys
from pathlib import Path

import torch

BENCH_DIR = Path(__file__).resolve().parent
TASK_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(TASK_DIR / "solution"))

import candidate_index  # noqa: E402
import compare_selected  # noqa: E402
from candidate_launch import make_correctness_launch, make_timed_launch  # noqa: E402
from contract import candidate_eligible  # noqa: E402
from dispatch_policy import dispatch_decision, min_lc_from_env  # noqa: E402
from candidate_scores import (  # noqa: E402
    build_block_major_schedule_with_timing,
    build_schedule_with_timing,
    build_window_schedule_with_timing,
    make_candidate_launcher,
    measure_fill_with_timing,
    validate_window_schedule,
)

GENERATED_KEY = "_generated_case"
CHUNK_ROWS = 256
WIDTH_ALIGN = 64  # FLAT_LOGITS_WIDTH_ALIGN in the deployed index_logits.py

_CALL_COUNTS = {"eligible": 0, "fallback": 0, "dispatch_fallback": 0}


def reset_call_counts() -> None:
    _CALL_COUNTS["eligible"] = 0
    _CALL_COUNTS["fallback"] = 0
    _CALL_COUNTS["dispatch_fallback"] = 0


def call_counts() -> dict:
    return dict(_CALL_COUNTS)


def _ramp_lens(rows: int, lc_min: int, lc_max: int) -> list[int]:
    if rows <= 0:
        return []
    if lc_max <= lc_min:
        return [lc_max] * rows
    if rows == 1:
        return [lc_max]
    return [
        lc_min + round((lc_max - lc_min) * row / (rows - 1))
        for row in range(rows)
    ]


def _make_blocks(lens: torch.Tensor, n_blocks: int, block_size: int, lc_max: int, seed: int) -> torch.Tensor:
    rows = lens.shape[0]
    high = max(1, (lc_max + block_size - 1) // block_size)
    generator = torch.Generator()
    generator.manual_seed(seed)
    blocks = torch.randint(
        0, high, (rows, n_blocks), generator=generator
    ).to(torch.int32)
    max_blocks = ((lens + block_size - 1) // block_size).clamp(min=1)
    blocks = torch.where(
        blocks < max_blocks.unsqueeze(1),
        blocks,
        torch.full_like(blocks, -1),
    )
    newest = ((lens - 1).clamp(min=0)) // block_size
    blocks[:, n_blocks - 1] = newest.to(torch.int32)
    return blocks


def _bind_deployed(inputs, width: int, target):
    """Bind the deployed API once; the returned closure is the timed call.

    ``inspect.signature`` and the module import happen here, never per launch.
    The deployed API allocates its own output; copying that result into the
    preallocated buffer is part of the baseline call and is measured on both
    sides of the A/B.
    """
    import deep_gemm

    kwargs = {"clean_logits": False}
    try:
        params = inspect.signature(deep_gemm.int8_mqa_logits).parameters
    except (TypeError, ValueError):
        params = {}
    if "max_seqlen_k" in params:
        kwargs["max_seqlen_k"] = width
    # Capture the operand tensors as locals, not the ``inputs`` dict. The
    # dict stores this closure, so capturing it would create a reference
    # cycle that keeps every trial's multi-GiB buffers alive until a gc pass
    # (measured: 8.45 GiB per trial accumulated to the 59 GiB OOM on the
    # production 8,368-row chunks).
    q = inputs["q"]
    kv = (inputs["k_payload"], inputs["k_scale"])
    weights = inputs["w"]
    starts = inputs["starts"]
    ends = inputs["ends"]
    rows = int(q.shape[0])

    def launch() -> None:
        output = deep_gemm.int8_mqa_logits(
            q,
            kv,
            weights,
            starts,
            ends,
            **kwargs,
        )
        shape = tuple(int(dim) for dim in output.shape)
        if len(shape) != 2 or shape[0] != rows or shape[1] < width:
            raise RuntimeError(
                f"deployed output shape {shape} cannot supply [{rows}, {width}]; "
                "the installed wheel's compact-output width is below "
                "ceil_align(lc_max, 64)"
            )
        target.copy_(output[:, :width])

    return launch


def make_case(workload: dict, *, device: torch.device, seed: int):
    shapes = workload["shapes"]
    rows = int(shapes["rows"])
    lc_min = int(shapes["lc_min"])
    lc_max = int(shapes["lc_max"])
    heads = int(shapes["heads"])
    dim = int(shapes["dim"])
    n_blocks = int(shapes["n_blocks"])
    block_size = int(shapes["block_size"])
    candidate_width = int(shapes["candidate_width"])

    if workload.get("function") == "consume_aggregate":
        raise NotImplementedError(
            "consume_aggregate is a composite row: run the per-chunk rows "
            "instead and aggregate the results outside the single-call harness"
        )
    if heads != 32 or dim != 128:
        raise ValueError(f"unsupported geometry: heads={heads}, dim={dim}")
    if candidate_width != n_blocks * block_size:
        raise ValueError("candidate_width must equal n_blocks * block_size")

    width = candidate_index.align_up(lc_max, WIDTH_ALIGN)
    q = torch.randint(-128, 128, (rows, heads, dim), device=device).to(torch.int8)
    w = torch.rand((rows, heads), dtype=torch.float32, device=device) * 2.0 - 1.0
    k_payload = torch.randint(
        -128, 128, (width, dim), device=device
    ).to(torch.int8)
    k_scale = torch.rand((width,), dtype=torch.float32, device=device) * 1.95 + 0.05
    lens_list = _ramp_lens(rows, lc_min, lc_max)
    starts_list, ends_list = candidate_index.window_vectors(lens_list)
    lens = torch.tensor(lens_list, dtype=torch.int32)
    blocks = _make_blocks(lens, n_blocks, block_size, lc_max, seed).to(device)
    lens = lens.to(device)

    hard_eligible = candidate_eligible(lc_max, block_size, n_blocks, 1)
    min_lc = min_lc_from_env()
    decision = dispatch_decision(
        int(lc_max),
        min_lc=min_lc,
        hard_eligible=bool(hard_eligible),
        plan_fallback=bool(workload.get("fallback", False)),
    )
    eligible = decision["candidate"]
    baseline_outputs = torch.empty((rows, width), dtype=torch.float32, device=device)
    candidate_outputs = torch.empty(
        (rows, candidate_width), dtype=torch.float32, device=device
    )
    scratch_full = torch.empty((rows, width), dtype=torch.float32, device=device)

    workload[GENERATED_KEY] = {
        "blocks": blocks.detach().cpu(),
        "lens": lens.detach().cpu(),
        "lc_max": lc_max,
        "columns": width,
        "width": width,
        "block_size": block_size,
        "eligible": eligible,
        "hard_eligible": bool(hard_eligible),
        "dispatch_path": decision["path"],
        "dispatch_min_lc": min_lc,
    }
    reset_call_counts()
    inputs = {
        "q": q,
        "w": w,
        "k_payload": k_payload,
        "k_scale": k_scale,
        "blocks": blocks,
        "lens": lens,
        "lc": lc_max,
        "starts": torch.tensor(starts_list, dtype=torch.int32, device=device),
        "ends": torch.tensor(ends_list, dtype=torch.int32, device=device),
        "scratch_full": scratch_full,
        "eligible": eligible,
    }
    # Bind both sides once. The timed loop calls these closures; no import,
    # signature inspection, or operand validation runs per launch.
    inputs["baseline_launch"] = _bind_deployed(inputs, width, baseline_outputs)
    bm = 0
    bn = 0
    schedule_us = 0.0
    schedule_mode = "none"
    row_tile = 0
    dot_m = 0
    fill_us = 0.0
    block_entries = 0
    block_segments = 0
    block_k_unique_bytes = 0
    block_schedule = None
    bucket_shift = -1
    n_tiles = 0
    k_window_bytes = 0
    bn_k_bytes = 0
    bucket_k_bytes = 0
    permute_bytes = 0
    if eligible:
        schedule_mode = os.environ.get(
            "KDA_CANDIDATE_SCHEDULE", "per_row"
        ).strip().lower()
        if schedule_mode == "block_major":
            row_tile = int(os.environ.get("KDA_CANDIDATE_ROW_TILE", "1024"))
            dot_m = int(os.environ.get("KDA_CANDIDATE_DOT_M", "16"))
            block_schedule, schedule_us = build_block_major_schedule_with_timing(
                blocks, row_tile
            )
            block_entries = int(block_schedule["entries"])
            block_segments = int(block_schedule["n_segments"])
            block_k_unique_bytes = int(k_payload.shape[0]) * 128
            kernel_launch = make_candidate_launcher(
                q,
                w,
                k_payload,
                k_scale,
                blocks,
                lens,
                lc_max,
                candidate_outputs,
                schedule_mode="block_major",
                block_schedule=block_schedule,
                row_tile=row_tile,
                dot_m=dot_m,
            )
            fill_us = measure_fill_with_timing(candidate_outputs)
        elif schedule_mode == "window":
            bucket_shift = int(
                os.environ.get("KDA_CANDIDATE_BUCKET_SHIFT", "8")
            )
            bm = int(os.environ.get("KDA_CANDIDATE_BM", "4"))
            bn = int(os.environ.get("KDA_CANDIDATE_BN", "256"))
            warps = int(os.environ.get("KDA_CANDIDATE_WARPS", "4"))
            stages = int(os.environ.get("KDA_CANDIDATE_STAGES", "1"))
            window, schedule_us = build_window_schedule_with_timing(
                blocks, bucket_shift if bucket_shift >= 0 else None
            )
            window = validate_window_schedule(blocks, window)
            bucket_shift = int(window["bucket_shift"])
            sorted_output = torch.empty_like(candidate_outputs)
            kernel_launch = make_candidate_launcher(
                q,
                w,
                k_payload,
                k_scale,
                blocks,
                lens,
                lc_max,
                candidate_outputs,
                schedule=window["schedule"],
                schedule_mode="window",
                bm=bm,
                bn=bn,
                num_warps=warps,
                num_stages=stages,
                out_sorted=True,
                rank_of_col=window["rank_of_col"],
                sorted_output=sorted_output,
            )
            block_entries = int((blocks >= 0).sum().item())
            block_k_unique_bytes = int(k_payload.shape[0]) * 128
            n_tiles = (candidate_width + bn - 1) // bn
            bn_k_bytes = bn * 128
            bucket_k_bytes = (
                int(window["bucket_blocks"]) * block_size * 128
                if int(window["bucket_blocks"])
                else 0
            )
            k_window_bytes = bucket_k_bytes
            permute_bytes = 2 * rows * candidate_width * 4
            fill_us = 0.0
        elif schedule_mode == "per_row":
            sorted_env = os.environ.get("KDA_CANDIDATE_SORTED", "0").strip()
            if sorted_env == "0":
                rows, n_blocks = blocks.shape
                identity = torch.arange(
                    n_blocks, device=blocks.device, dtype=torch.int32
                ).expand(rows, n_blocks).contiguous()
                schedule = (blocks.to(torch.int32).contiguous(), identity)
                schedule_us = 0.0
                schedule_mode = "per_row_identity"
            else:
                schedule, schedule_us = build_schedule_with_timing(blocks)
                schedule_mode = "per_row_sorted"
            bm = int(os.environ.get("KDA_CANDIDATE_BM", "4"))
            bn = int(os.environ.get("KDA_CANDIDATE_BN", "256"))
            warps = int(os.environ.get("KDA_CANDIDATE_WARPS", "4"))
            stages = int(os.environ.get("KDA_CANDIDATE_STAGES", "1"))
            kernel_launch = make_candidate_launcher(
                q,
                w,
                k_payload,
                k_scale,
                blocks,
                lens,
                lc_max,
                candidate_outputs,
                schedule=schedule,
                schedule_mode="per_row",
                bm=bm,
                bn=bn,
                num_warps=warps,
                num_stages=stages,
            )
        else:
            raise ValueError(
                "KDA_CANDIDATE_SCHEDULE must be per_row, block_major, or window, got "
                f"{schedule_mode!r}"
            )

        def _count_eligible() -> None:
            _CALL_COUNTS["eligible"] += 1

        candidate_correctness_launch = make_timed_launch(
            kernel_launch, on_call=_count_eligible
        )
        candidate_timed_launch = candidate_correctness_launch

    else:
        fallback_deployed = _bind_deployed(inputs, width, scratch_full)
        fallback_meta = workload[GENERATED_KEY]

        def _count_fallback() -> None:
            _CALL_COUNTS["fallback"] += 1
            if decision["path"] == "fallback_dispatch":
                _CALL_COUNTS["dispatch_fallback"] += 1

        candidate_correctness_launch = make_correctness_launch(
            fallback_deployed,
            lambda: _fill_candidate_from_baseline(
                fallback_meta, scratch_full, candidate_outputs
            ),
            on_call=_count_fallback,
        )
        candidate_timed_launch = make_timed_launch(
            fallback_deployed, on_call=_count_fallback
        )

    inputs["candidate_correctness_launch"] = candidate_correctness_launch
    inputs["candidate_timed_launch"] = candidate_timed_launch
    # Compatibility alias for callers that still read the old key. The
    # benchmark's timed path uses candidate_timed_launch explicitly.
    inputs["candidate_launch"] = candidate_correctness_launch
    return {
        "inputs": inputs,
        "baseline_outputs": baseline_outputs,
        "candidate_outputs": candidate_outputs,
        "schedule_us": schedule_us,
        "candidate_bm": bm,
        "candidate_bn": bn,
        "candidate_schedule": schedule_mode,
        "candidate_row_tile": row_tile,
        "candidate_dot_m": dot_m,
        "candidate_fill_us": fill_us,
        "candidate_entries": block_entries,
        "candidate_segments": block_segments,
        "candidate_k_unique_bytes": block_k_unique_bytes,
        "candidate_bucket_shift": bucket_shift,
        "candidate_n_tiles": n_tiles,
        "candidate_k_window_bytes": k_window_bytes,
        "candidate_bn_k_bytes": bn_k_bytes,
        "candidate_bucket_k_bytes": bucket_k_bytes,
        "candidate_permute_bytes": permute_bytes,
        "candidate_width": candidate_width,
        "candidate_dispatch_path": decision["path"],
        "candidate_dispatch_min_lc": min_lc,
        "candidate_hard_eligible": bool(hard_eligible),
        "tolerance": {
            "atol": float(workload.get("atol", 0.15)),
            "rtol": float(workload.get("rtol", 1e-3)),
        },
    }


def call_baseline(workload: dict, inputs, outputs) -> None:
    inputs["baseline_launch"]()


def _gather_reference_chunk(
    meta, baseline, row_start: int, row_end: int, row_indices=None
):
    if row_indices is None:
        blocks = meta["blocks"][row_start:row_end]
        lens = meta["lens"][row_start:row_end]
    else:
        selected = row_indices[row_start:row_end]
        blocks = meta["blocks"][selected]
        lens = meta["lens"][selected]
    blocks = blocks.to(baseline.device)
    lens = lens.to(baseline.device)
    block_size = int(meta["block_size"])
    lc = int(meta["lc_max"])
    columns = int(meta["columns"])
    width = blocks.shape[1] * block_size
    idx = torch.arange(width, device=baseline.device)
    block_ids = blocks[:, idx // block_size]
    pos = block_ids * block_size + (idx % block_size)
    # Same validity rule as candidate_index.valid_slot:
    # block >= 0, pos < lens, pos < lc, pos < columns.
    valid = (
        (block_ids >= 0)
        & (pos < lens[:, None])
        & (pos < lc)
        & (pos < columns)
    )
    safe = pos.clamp_(0, columns - 1)
    gathered = torch.gather(baseline[row_start:row_end], 1, safe.long())
    gathered = torch.where(
        valid, gathered, torch.full_like(gathered, float("-inf"))
    )
    return gathered, valid


def _fill_candidate_from_baseline(meta, baseline, out) -> None:
    rows = out.shape[0]
    for start in range(0, rows, CHUNK_ROWS):
        end = min(rows, start + CHUNK_ROWS)
        gathered, _ = _gather_reference_chunk(meta, baseline, start, end)
        out[start:end].copy_(gathered)


def call_candidate(workload: dict, inputs, outputs) -> None:
    # Correctness closure: eligible rows launch the candidate kernel; fallback
    # rows run the deployed path and gather the candidate columns for the
    # bit-identity comparison. Timing uses call_candidate_timed.
    inputs["candidate_correctness_launch"]()


def call_candidate_timed(workload: dict, inputs, outputs) -> None:
    # Production timed closure: eligible rows launch the candidate kernel;
    # fallback rows run only the deployed call (no correctness gather).
    inputs["candidate_timed_launch"]()


def _merge_verdict(aggregate: dict, verdict: dict) -> None:
    aggregate["ok"] = aggregate["ok"] and verdict["ok"]
    aggregate["max_abs"] = max(aggregate["max_abs"], verdict["max_abs"])
    aggregate["max_rel"] = max(aggregate["max_rel"], verdict["max_rel"])
    for key in (
        "invalid_violations",
        "nan",
        "multiset_mismatches",
        "tolerance_failures",
        "cells",
    ):
        aggregate[key] += int(verdict.get(key, 0))
    if not verdict["ok"] and aggregate["message"] == "OK":
        aggregate["message"] = verdict.get("message", "comparison failed")


def compare_outputs(
    workload: dict,
    baseline_outputs,
    candidate_outputs,
    tolerance: dict,
    *,
    row_indices=None,
) -> dict:
    meta = workload.get(GENERATED_KEY)
    if meta is None:
        return {
            "ok": False,
            "max_abs": math.inf,
            "max_rel": math.inf,
            "message": "make_case did not record the generated block/lens metadata",
        }
    rows = baseline_outputs.shape[0]
    if row_indices is not None and len(row_indices) != rows:
        raise ValueError(
            f"row_indices length {len(row_indices)} != selected rows {rows}"
        )
    counts = call_counts()
    aggregate = {
        "ok": True,
        "max_abs": 0.0,
        "max_rel": 0.0,
        "invalid_violations": 0,
        "nan": 0,
        "multiset_mismatches": 0,
        "tolerance_failures": 0,
        "cells": 0,
        "candidate_calls": counts,
        "message": "OK",
    }
    if meta["eligible"] and counts["eligible"] == 0:
        aggregate["ok"] = False
        aggregate["message"] = "eligible row dispatched zero candidate calls"
        return aggregate
    if meta["eligible"] and counts["fallback"] != 0:
        aggregate["ok"] = False
        aggregate["message"] = "eligible row dispatched the fallback path"
        return aggregate
    if (not meta["eligible"]) and counts["fallback"] == 0:
        aggregate["ok"] = False
        aggregate["message"] = "fallback row dispatched zero fallback calls"
        return aggregate
    if (not meta["eligible"]) and counts["eligible"] != 0:
        aggregate["ok"] = False
        aggregate["message"] = "fallback row dispatched the candidate path"
        return aggregate
    atol = float(tolerance.get("atol", 0.15))
    rtol = float(tolerance.get("rtol", 1e-3))
    for start in range(0, rows, CHUNK_ROWS):
        end = min(rows, start + CHUNK_ROWS)
        gathered, valid = _gather_reference_chunk(
            meta, baseline_outputs, start, end, row_indices=row_indices
        )
        verdict = compare_selected.compare_candidate_scores(
            gathered.cpu(),
            candidate_outputs[start:end].cpu(),
            valid.cpu(),
            atol=atol,
            rtol=rtol,
            check_multiset=True,
        )
        _merge_verdict(aggregate, verdict)
        if not aggregate["ok"]:
            break
    return aggregate


def dispatch_table(workload: dict) -> dict:
    """Cheap dispatch description used by the CPU dry-run.

    Applies the same host-side performance policy as the measured path
    (``KDA_CANDIDATE_MIN_LC`` over the scalar ``lc_max``), so the table
    shows the chosen kernel, not just the hard legality gate.
    """
    shapes = workload["shapes"]
    min_lc = min_lc_from_env()
    hard_eligible = candidate_eligible(
        int(shapes["lc_max"]),
        int(shapes["block_size"]),
        int(shapes["n_blocks"]),
        1,
    )
    decision = dispatch_decision(
        int(shapes["lc_max"]),
        min_lc=min_lc,
        hard_eligible=bool(hard_eligible),
    )
    return {
        "id": workload["id"],
        "candidate": decision["candidate"],
        "fallback": not decision["candidate"],
        "hard_eligible": bool(hard_eligible),
        "path": decision["path"],
        "aggregate": workload.get("function") == "consume_aggregate",
        "lc_max": int(shapes["lc_max"]),
        "n_blocks": int(shapes["n_blocks"]),
        "min_lc": min_lc,
    }
