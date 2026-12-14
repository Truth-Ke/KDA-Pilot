#!/usr/bin/env python3
"""Standard standalone LLM kernel benchmark template.

Copy this file to ``bench/benchmark.py`` for an LLM kernel task, then implement
``bench/adapter.py`` in the same directory. The adapter is intentionally small
so the benchmark policy stays fixed while each task owns its tensor creation and
kernel calls.

Required adapter API:

    make_case(workload: dict, *, device: torch.device, seed: int) -> Case
        Return an object with:
          inputs: tuple/list/dict of CUDA tensors and scalar args
          baseline_outputs: preallocated CUDA output tensors
          candidate_outputs: preallocated CUDA output tensors
          tolerance: {"atol": float, "rtol": float}

    call_baseline(workload: dict, inputs, outputs) -> None
    call_candidate(workload: dict, inputs, outputs) -> None
        Launch the local copied baseline and candidate through the same ABI.
        These functions must not allocate output tensors.

Optional adapter API:

    compare_outputs(workload, baseline_outputs, candidate_outputs, tolerance)
        Return {"ok": bool, "max_abs": float, "max_rel": float, "message": str}
        If absent, the default tensor comparison below is used.

Workload file shape:

    [
      {
        "id": "rmsnorm_m1095_n2048_bf16",
        "production": true,
        "function": "rmsnorm",
        "shapes": {...},
        "dtypes": {...},
        "strides": {...},
        "scalars": {...},
        "atol": 5e-2,
        "rtol": 5e-2,
        "seed": 0
      }
    ]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import platform
import queue
import random
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable

# --- MetaX CPU preflight (stdlib-only; runs before any torch import) ---
_PRE_BENCH_DIR = Path(__file__).resolve().parent
_PRE_TASK_DIR = _PRE_BENCH_DIR.parent
_PRE_DEFAULT_WORKLOADS = _PRE_BENCH_DIR / "workloads.json"
_PRE_DEFAULT_OUTPUT = _PRE_BENCH_DIR / "results.jsonl"


def _pre_sha256(path: Path):
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pre_load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pre_dispatch_table(rows):
    contract = _pre_load_module(
        "bench_contract", _PRE_TASK_DIR / "solution" / "contract.py"
    )
    policy = _pre_load_module(
        "bench_dispatch_policy", _PRE_TASK_DIR / "bench" / "dispatch_policy.py"
    )
    min_lc = policy.min_lc_from_env()
    table = []
    for row in rows:
        shapes = row["shapes"]
        hard_eligible = contract.candidate_eligible(
            int(shapes["lc_max"]),
            int(shapes["block_size"]),
            int(shapes["n_blocks"]),
            1,
        )
        decision = policy.dispatch_decision(
            int(shapes["lc_max"]),
            min_lc=min_lc,
            hard_eligible=bool(hard_eligible),
        )
        table.append(
            {
                "id": row["id"],
                "candidate": decision["candidate"],
                "fallback": not decision["candidate"],
                "hard_eligible": bool(hard_eligible),
                "path": decision["path"],
                "aggregate": row.get("function") == "consume_aggregate",
                "lc_max": int(shapes["lc_max"]),
                "n_blocks": int(shapes["n_blocks"]),
                "min_lc": min_lc,
            }
        )
    return table


def _pre_lens_ramp(rows: int, lc_min: int, lc_max: int) -> list[int]:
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


def _pre_window_contract(rows):
    index = _pre_load_module(
        "bench_candidate_index", _PRE_BENCH_DIR / "candidate_index.py"
    )
    table = []
    for row in rows:
        shapes = row["shapes"]
        lens = _pre_lens_ramp(
            int(shapes["rows"]), int(shapes["lc_min"]), int(shapes["lc_max"])
        )
        starts, ends = index.window_vectors(lens)
        if not (len(starts) == len(ends) == len(lens)):
            raise ValueError(
                f"window vector length mismatch for {row['id']}: "
                f"rows={len(lens)} starts={len(starts)} ends={len(ends)}"
            )
        table.append(
            {
                "id": row["id"],
                "rows": len(lens),
                "len_starts": len(starts),
                "len_ends": len(ends),
                "starts_all_zero": all(value == 0 for value in starts),
                "ends_min": min(ends) if ends else 0,
                "ends_max": max(ends) if ends else 0,
                "width": index.align_up(int(shapes["lc_max"]), 64),
            }
        )
    return table


def _pre_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--workloads", type=Path, default=_PRE_DEFAULT_WORKLOADS)
    parser.add_argument("--out", type=Path, default=_PRE_DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args, _ = parser.parse_known_args()
    return args


def _pre_record(args, *, measurement_status, missing_item, error=None):
    record = {
        "event": "dry_run" if measurement_status == "cpu_only" else "blocked",
        "measurement_status": measurement_status,
        "gate_status": "BLOCKED",
        "missing_item": missing_item,
        "task": "dsv41_flash__indexer_consume_candidate_scan_metax",
        "host": platform.node(),
        "command": " ".join(sys.argv),
        "versions": {
            "python": platform.python_version(),
            "torch": "not_imported_preflight",
            "triton": "not_imported_preflight",
            "torch_available": importlib.util.find_spec("torch") is not None,
            "triton_available": importlib.util.find_spec("triton") is not None,
        },
        "workloads_path": str(args.workloads),
        "workloads_sha256": _pre_sha256(args.workloads),
        "artifact_hashes": {
            "bench/correctness.py": _pre_sha256(_PRE_BENCH_DIR / "correctness.py"),
            "bench/adapter.py": _pre_sha256(_PRE_BENCH_DIR / "adapter.py"),
            "bench/candidate_index.py": _pre_sha256(
                _PRE_BENCH_DIR / "candidate_index.py"
            ),
            "bench/aggregate_consume.py": _pre_sha256(
                _PRE_BENCH_DIR / "aggregate_consume.py"
            ),
            "bench/compare_selected.py": _pre_sha256(
                _PRE_BENCH_DIR / "compare_selected.py"
            ),
            "solution/contract.py": _pre_sha256(
                _PRE_TASK_DIR / "solution" / "contract.py"
            ),
            "solution/candidate_scores.py": _pre_sha256(
                _PRE_TASK_DIR / "solution" / "candidate_scores.py"
            ),
            "docs/gap0.md": _pre_sha256(_PRE_TASK_DIR / "docs" / "gap0.md"),
        },
        "bench_assets": {
            "benchmark_source": (
                "/home/tk/work_new/data/KDA-Pilot/llm/docs/"
                "standalone_metax_benchmark_template.py"
            ),
            "source_commit": "9d37021",
            "metax_gate_source": (
                "/home/tk/work_new/data/KDA-Pilot/llm/docs/"
                "metax_bench_common/metax_gate.py"
            ),
        },
        "note": "no timing, no speedup; GPU timing blocked",
    }
    try:
        rows = json.loads(args.workloads.read_text(encoding="utf-8"))
        validator = _pre_load_module(
            "bench_validate_workloads", _PRE_BENCH_DIR / "validate_workloads.py"
        )
        expected = validator.expected_sha_from_doc(
            _PRE_TASK_DIR / "docs" / "benchmark_method.md"
        )
        actual = _pre_sha256(args.workloads)
        validator.validate_workloads(
            rows, expected_sha=expected, actual_sha=actual
        )
        record["workload_count"] = len(rows)
        record["workloads_expected_sha256"] = expected
        record["dispatch_table"] = _pre_dispatch_table(rows)
        record["adapter_window_contract"] = _pre_window_contract(rows)
        record["ok"] = True
    except Exception as exc:  # noqa: BLE001 - record the failure
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"
    if error is not None:
        record["ok"] = False
        record["error"] = error
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def _pre_block(args, missing_item: str, error: str) -> int:
    _pre_record(
        args,
        measurement_status="blocked",
        missing_item=missing_item,
        error=error,
    )
    return 2


def _preflight():
    args = _pre_args()
    if args.dry_run:
        record = _pre_record(
            args,
            measurement_status="cpu_only",
            missing_item=(
                "coordinator GPU recovery and physical slot; "
                "128K long1 trace/counter"
            ),
        )
        return 0 if record["ok"] else 1

    kda_id = os.environ.get("KDA_GPU_ID")
    if os.environ.get("KDA_GPU_SLOT_ASSIGNED") != "1" or not kda_id:
        return _pre_block(
            args,
            "coordinator GPU slot not assigned "
            "(KDA_GPU_SLOT_ASSIGNED/KDA_GPU_ID)",
            "GPU slot not assigned",
        )

    # Enforce the same identity contract as metax_gate.assert_device_identity
    # before importing torch or allocating any benchmark tensor.
    remote = os.environ.get("REMOTE_GPU_ID")
    if not remote:
        return _pre_block(
            args,
            "REMOTE_GPU_ID must equal KDA_GPU_ID and the single visible device",
            "REMOTE_GPU_ID missing",
        )
    if remote != kda_id:
        return _pre_block(
            args,
            f"REMOTE_GPU_ID={remote} must equal KDA_GPU_ID={kda_id}",
            "REMOTE_GPU_ID mismatch",
        )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible != remote:
        return _pre_block(
            args,
            "CUDA_VISIBLE_DEVICES must be the single id equal to REMOTE_GPU_ID",
            f"CUDA_VISIBLE_DEVICES={visible!r} does not match REMOTE_GPU_ID={remote}",
        )
    maca_visible = os.environ.get("MACA_VISIBLE_DEVICES", "").strip()
    if maca_visible and maca_visible != remote:
        return _pre_block(
            args,
            "MACA_VISIBLE_DEVICES, when set, must equal REMOTE_GPU_ID",
            f"MACA_VISIBLE_DEVICES={maca_visible!r} does not match "
            f"REMOTE_GPU_ID={remote}",
        )

    if importlib.util.find_spec("torch") is None:
        return _pre_block(
            args,
            "torch is unavailable on this host; GPU timing blocked",
            "torch unavailable",
        )

    gate = _pre_load_module("bench_metax_gate", _PRE_BENCH_DIR / "metax_gate.py")
    try:
        gate.assert_device_identity()
    except SystemExit as exc:
        return _pre_block(
            args,
            "device identity rejected by metax_gate",
            f"metax_gate: {exc}",
        )
    return None


_PREFLIGHT = _preflight()
if _PREFLIGHT is not None:
    raise SystemExit(_PREFLIGHT)

try:
    import torch
except BaseException as _torch_import_exc:  # noqa: BLE001 - record the failure
    _torch_args = _pre_args()
    _pre_record(
        _torch_args,
        measurement_status="blocked",
        missing_item="torch import probe (MACA stack)",
        error=f"{type(_torch_import_exc).__name__}: {_torch_import_exc}",
    )
    raise SystemExit(2)


ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_WORKLOADS = BENCH_DIR / "workloads.json"
DEFAULT_OUTPUT = BENCH_DIR / "results.jsonl"


@dataclass
class Stats:
    median_us: float
    mean_us: float
    std_us: float
    min_us: float
    p10_us: float
    p90_us: float
    samples_us: list[float]
    inner_iterations: int


def _load_adapter():
    path = BENCH_DIR / "adapter.py"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Implement the adapter API documented at the "
            "top of bench/benchmark.py."
        )
    spec = importlib.util.spec_from_file_location("bench_adapter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import adapter from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("make_case", "call_baseline", "call_candidate"):
        if not hasattr(module, name):
            raise AttributeError(f"bench/adapter.py must define {name}()")
    return module


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, dict):
        return list(value.values())
    return [value]


def _case_get(case: Any, name: str) -> Any:
    if isinstance(case, dict):
        return case[name]
    return getattr(case, name)


def _case_get_optional(case: Any, name: str, default: Any = None) -> Any:
    if isinstance(case, dict):
        return case.get(name, default)
    return getattr(case, name, default)


def _stable_u16(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:2], "little")


# --- MetaX additions (see docs/benchmark_method.md for the full delta) ---
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metax_gate  # noqa: E402
import result_schema  # noqa: E402


def _poison_self_test() -> None:
    """Prove the poison check can actually catch a skipped launch.

    A comparator that cannot fail is not a gate. Fill a buffer with NaN, do
    NOT launch, and require the default compare to reject it.
    """
    a = torch.zeros(4, device="cuda", dtype=torch.bfloat16)
    b = torch.full((4,), float("nan"), device="cuda", dtype=torch.bfloat16)
    verdict = _default_compare({}, (a,), (b,), {"atol": 1e-2, "rtol": 1e-2})
    if verdict["ok"]:
        raise SystemExit("poison self-test FAILED: NaN output accepted by comparator")


def _poison_outputs(outputs: Any) -> None:
    for out in _as_list(outputs):
        if torch.is_tensor(out):
            if out.is_floating_point() or out.is_complex():
                out.fill_(float("nan"))
            else:
                out.fill_(-17)


def _default_compare(
    _workload: dict[str, Any],
    baseline_outputs: Any,
    candidate_outputs: Any,
    tolerance: dict[str, float],
) -> dict[str, Any]:
    base = _as_list(baseline_outputs)
    cand = _as_list(candidate_outputs)
    if len(base) != len(cand):
        return {
            "ok": False,
            "max_abs": math.inf,
            "max_rel": math.inf,
            "message": f"output count mismatch: baseline={len(base)} candidate={len(cand)}",
        }

    atol = float(tolerance.get("atol", 1e-2))
    rtol = float(tolerance.get("rtol", 1e-2))
    max_abs = 0.0
    max_rel = 0.0

    for idx, (lhs, rhs) in enumerate(zip(base, cand)):
        if not torch.is_tensor(lhs) or not torch.is_tensor(rhs):
            if lhs != rhs:
                return {
                    "ok": False,
                    "max_abs": math.inf,
                    "max_rel": math.inf,
                    "message": f"non-tensor output {idx} differs",
                }
            continue
        if lhs.shape != rhs.shape:
            return {
                "ok": False,
                "max_abs": math.inf,
                "max_rel": math.inf,
                "message": f"output {idx} shape mismatch: {tuple(lhs.shape)} vs {tuple(rhs.shape)}",
            }
        if lhs.dtype != rhs.dtype:
            return {
                "ok": False,
                "max_abs": math.inf,
                "max_rel": math.inf,
                "message": f"output {idx} dtype mismatch: {lhs.dtype} vs {rhs.dtype}",
            }

        lhs_f = lhs.detach().float()
        rhs_f = rhs.detach().float()
        if torch.isnan(rhs_f).any() or torch.isinf(rhs_f).any():
            return {
                "ok": False,
                "max_abs": math.inf,
                "max_rel": math.inf,
                "message": f"output {idx} has NaN or Inf",
            }
        diff = (lhs_f - rhs_f).abs()
        denom = lhs_f.abs().clamp_min(1e-12)
        rel = diff / denom
        max_abs = max(max_abs, float(diff.max().item()) if diff.numel() else 0.0)
        max_rel = max(max_rel, float(rel.max().item()) if rel.numel() else 0.0)
        ok = torch.all(diff <= (atol + rtol * lhs_f.abs()))
        if not bool(ok.item()):
            return {
                "ok": False,
                "max_abs": max_abs,
                "max_rel": max_rel,
                "message": f"output {idx} exceeds tolerance atol={atol} rtol={rtol}",
            }

    return {"ok": True, "max_abs": max_abs, "max_rel": max_rel, "message": ""}


def _call_many(fn: Callable[[], None], inner_iterations: int) -> None:
    for _ in range(inner_iterations):
        fn()


def _cuda_event_time_us(fn: Callable[[], None], inner_iterations: int) -> tuple[float, float]:
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall_start = time.perf_counter()
    start.record()
    _call_many(fn, inner_iterations)
    end.record()
    end.synchronize()
    wall_end = time.perf_counter()
    elapsed_us = start.elapsed_time(end) * 1000.0 / inner_iterations
    wall_us = (wall_end - wall_start) * 1_000_000.0 / inner_iterations
    return elapsed_us, wall_us


def _compare_accepts_row_indices(compare) -> bool:
    try:
        return "row_indices" in inspect.signature(compare).parameters
    except (TypeError, ValueError):
        return False


def _calibrate_inner(
    fn: Callable[[], None],
    *,
    inner_min: int,
    inner_max: int,
    target_sample_us: float,
) -> int:
    inner = max(1, inner_min)
    while True:
        elapsed_us, _ = _cuda_event_time_us(fn, inner)
        if elapsed_us * inner >= target_sample_us or inner >= inner_max:
            return inner
        inner = min(inner * 2, inner_max)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return math.nan
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _stats(samples_us: list[float], inner_iterations: int) -> Stats:
    return Stats(
        median_us=statistics.median(samples_us),
        mean_us=statistics.mean(samples_us),
        std_us=statistics.stdev(samples_us) if len(samples_us) > 1 else 0.0,
        min_us=min(samples_us),
        p10_us=_percentile(samples_us, 0.10),
        p90_us=_percentile(samples_us, 0.90),
        samples_us=samples_us,
        inner_iterations=inner_iterations,
    )


def _stats_dict(stats: Stats) -> dict[str, Any]:
    return {
        "median_us": stats.median_us,
        "mean_us": stats.mean_us,
        "std_us": stats.std_us,
        "min_us": stats.min_us,
        "p10_us": stats.p10_us,
        "p90_us": stats.p90_us,
        "samples_us": stats.samples_us,
        "inner_iterations": stats.inner_iterations,
    }


def _run_one_workload(workload: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    adapter = _load_adapter()
    metax_gate.assert_no_banned_imports()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)

    baseline_samples: list[float] = []
    candidate_samples: list[float] = []
    baseline_wall_samples: list[float] = []
    candidate_wall_samples: list[float] = []
    schedule_samples: list[float] = []
    baseline_inner = args.inner_iterations_min
    candidate_inner = args.inner_iterations_min

    compare = getattr(adapter, "compare_outputs", _default_compare)
    compare_accepts_rows = _compare_accepts_row_indices(compare)
    timed_candidate = getattr(
        adapter, "call_candidate_timed", adapter.call_candidate
    )
    reset_counts = getattr(adapter, "reset_call_counts", None)
    workload_id = str(workload.get("id") or workload.get("name") or workload.get("function"))
    if not workload_id:
        raise ValueError("each workload needs an id/name/function field")

    for trial in range(args.num_trials):
        seed = args.seed + trial * 1_000_003 + _stable_u16(workload_id)
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        case = adapter.make_case(workload, device=device, seed=seed)
        inputs = _case_get(case, "inputs")
        baseline_outputs = _case_get(case, "baseline_outputs")
        candidate_outputs = _case_get(case, "candidate_outputs")
        schedule_us = float(_case_get_optional(case, "schedule_us") or 0.0)
        candidate_bm = int(_case_get_optional(case, "candidate_bm") or 0)
        candidate_bn = int(_case_get_optional(case, "candidate_bn") or 0)
        candidate_row_tile = int(
            _case_get_optional(case, "candidate_row_tile") or 0
        )
        candidate_dot_m = int(_case_get_optional(case, "candidate_dot_m") or 0)
        candidate_fill_us = float(
            _case_get_optional(case, "candidate_fill_us") or 0.0
        )
        candidate_entries = int(
            _case_get_optional(case, "candidate_entries") or 0
        )
        candidate_segments = int(
            _case_get_optional(case, "candidate_segments") or 0
        )
        candidate_k_unique_bytes = int(
            _case_get_optional(case, "candidate_k_unique_bytes") or 0
        )
        bucket_shift_value = _case_get_optional(case, "candidate_bucket_shift")
        candidate_bucket_shift = (
            -1 if bucket_shift_value is None else int(bucket_shift_value)
        )
        candidate_n_tiles = int(
            _case_get_optional(case, "candidate_n_tiles") or 0
        )
        candidate_k_window_bytes = int(
            _case_get_optional(case, "candidate_k_window_bytes") or 0
        )
        candidate_bn_k_bytes = int(
            _case_get_optional(case, "candidate_bn_k_bytes") or 0
        )
        candidate_bucket_k_bytes = int(
            _case_get_optional(case, "candidate_bucket_k_bytes") or 0
        )
        candidate_permute_bytes = int(
            _case_get_optional(case, "candidate_permute_bytes") or 0
        )
        candidate_dispatch_path = str(
            _case_get_optional(case, "candidate_dispatch_path") or "unknown"
        )
        candidate_dispatch_min_lc = int(
            _case_get_optional(case, "candidate_dispatch_min_lc") or 0
        )
        candidate_hard_eligible = bool(
            _case_get_optional(case, "candidate_hard_eligible")
        )
        candidate_width = int(
            _case_get_optional(case, "candidate_width") or 0
        )
        candidate_schedule = str(
            _case_get_optional(case, "candidate_schedule") or "none"
        )
        tolerance = _case_get_optional(case, "tolerance") or {
            "atol": float(workload.get("atol", args.atol)),
            "rtol": float(workload.get("rtol", args.rtol)),
        }

        baseline_fn = lambda: adapter.call_baseline(
            workload, inputs, baseline_outputs
        )
        candidate_correctness_fn = lambda: adapter.call_candidate(
            workload, inputs, candidate_outputs
        )
        candidate_timed_fn = lambda: timed_candidate(
            workload, inputs, candidate_outputs
        )

        _poison_outputs(baseline_outputs)
        _poison_outputs(candidate_outputs)
        baseline_fn()
        candidate_correctness_fn()
        torch.cuda.synchronize()
        total_rows = int(baseline_outputs.shape[0])
        compare_rows = total_rows if args.correctness_rows <= 0 else min(
            total_rows, args.correctness_rows
        )
        compare_indices = None
        correctness_policy = "all"
        if compare_rows < total_rows:
            if args.correctness_stratified:
                first = compare_rows // 2
                last = compare_rows - first
                compare_indices = list(range(first)) + list(
                    range(total_rows - last, total_rows)
                )
                correctness_policy = "stratified_first_last"
            else:
                compare_indices = list(range(compare_rows))
                correctness_policy = "prefix"
            compare_baseline = baseline_outputs[compare_indices]
            compare_candidate = candidate_outputs[compare_indices]
        else:
            compare_baseline = baseline_outputs
            compare_candidate = candidate_outputs
        compare_kwargs = {}
        if compare_indices is not None:
            if not compare_accepts_rows:
                raise RuntimeError(
                    "adapter compare_outputs must accept row_indices for a "
                    "non-full correctness sample"
                )
            compare_kwargs["row_indices"] = compare_indices
        correctness = compare(
            workload,
            compare_baseline,
            compare_candidate,
            tolerance,
            **compare_kwargs,
        )
        if not correctness.get("ok", False):
            return {
                "id": workload_id,
                "status": "INCORRECT",
                "production": bool(workload.get("production", True)),
                "headline": bool(workload.get("headline", False)),
                "fallback": bool(workload.get("fallback", False)),
                "workload": result_schema.public_workload(workload),
                "correctness": correctness,
                "correctness_rows": compare_rows,
                "correctness_policy": correctness_policy,
                "rows": total_rows,
            }

        # The correctness closure increments the dispatch counters; the timed
        # closure must not add to the already-checked comparison counts.
        if reset_counts is not None:
            reset_counts()

        for _ in range(args.warmup_runs):
            baseline_fn()
            candidate_timed_fn()
        torch.cuda.synchronize()

        if trial == 0:
            baseline_inner = _calibrate_inner(
                baseline_fn,
                inner_min=args.inner_iterations_min,
                inner_max=args.inner_iterations_max,
                target_sample_us=args.target_sample_us,
            )
            candidate_inner = _calibrate_inner(
                candidate_timed_fn,
                inner_min=args.inner_iterations_min,
                inner_max=args.inner_iterations_max,
                target_sample_us=args.target_sample_us,
            )
            # MetaX rule (plan section 10.1): both sides use ONE common inner
            # count. The shared template calibrates each side independently,
            # which lets the faster side run a shorter timing window. Taking
            # the max keeps the faster side's window at least as long as the
            # slower side's, so the two are measured under the same conditions.
            baseline_inner = candidate_inner = max(baseline_inner, candidate_inner)

        # A per-row randomized starting order, followed by strict alternation.
        order = ("baseline", "candidate")
        if (_stable_u16(workload_id) + args.seed + trial) % 2:
            order = ("candidate", "baseline")

        trial_values: dict[str, tuple[float, float]] = {}
        for side in order:
            if side == "baseline":
                trial_values[side] = _cuda_event_time_us(baseline_fn, baseline_inner)
            else:
                trial_values[side] = _cuda_event_time_us(
                    candidate_timed_fn, candidate_inner
                )

        metax_gate.assert_no_banned_imports()
        base_us, base_wall_us = trial_values["baseline"]
        cand_us, cand_wall_us = trial_values["candidate"]
        baseline_samples.append(base_us)
        candidate_samples.append(cand_us)
        baseline_wall_samples.append(base_wall_us)
        candidate_wall_samples.append(cand_wall_us)
        schedule_samples.append(schedule_us)

    baseline = _stats(baseline_samples, baseline_inner)
    candidate = _stats(candidate_samples, candidate_inner)
    baseline_wall = _stats(baseline_wall_samples, baseline_inner)
    candidate_wall = _stats(candidate_wall_samples, candidate_inner)
    schedule_median_us = (
        statistics.median(schedule_samples) if schedule_samples else 0.0
    )
    candidate_effective_median_us = candidate.median_us + schedule_median_us
    speedup = (
        baseline.median_us / candidate_effective_median_us
        if candidate_effective_median_us > 0
        else math.inf
    )
    candidate_effective_wall_us = candidate_wall.median_us + schedule_median_us
    wall_speedup = (
        baseline_wall.median_us / candidate_effective_wall_us
        if candidate_effective_wall_us > 0
        else math.inf
    )
    return {
        "id": workload_id,
        "status": "PASSED",
        "production": bool(workload.get("production", True)),
        "headline": bool(workload.get("headline", False)),
        "fallback": bool(workload.get("fallback", False)),
        "workload": result_schema.public_workload(workload),
        "baseline": _stats_dict(baseline),
        "candidate": _stats_dict(candidate),
        "baseline_wall": _stats_dict(baseline_wall),
        "candidate_wall": _stats_dict(candidate_wall),
        "baseline_wall_us": baseline_wall_samples,
        "candidate_wall_us": candidate_wall_samples,
        "speedup": speedup,
        "wall_speedup": wall_speedup,
        "correctness": correctness,
        "correctness_rows": compare_rows,
        "correctness_policy": correctness_policy,
        "schedule_us": schedule_samples,
        "schedule_median_us": schedule_median_us,
        "candidate_kernel_median_us": candidate.median_us,
        "candidate_effective_median_us": candidate_effective_median_us,
        "candidate_effective_wall_us": candidate_effective_wall_us,
        "candidate_bm": candidate_bm,
        "candidate_bn": candidate_bn,
        "candidate_schedule": candidate_schedule,
        "candidate_row_tile": candidate_row_tile,
        "candidate_dot_m": candidate_dot_m,
        "candidate_fill_us": candidate_fill_us,
        "candidate_entries": candidate_entries,
        "candidate_segments": candidate_segments,
        "candidate_k_unique_bytes": candidate_k_unique_bytes,
        "candidate_bucket_shift": candidate_bucket_shift,
        "candidate_n_tiles": candidate_n_tiles,
        "candidate_k_window_bytes": candidate_k_window_bytes,
        "candidate_bn_k_bytes": candidate_bn_k_bytes,
        "candidate_bucket_k_bytes": candidate_bucket_k_bytes,
        "candidate_permute_bytes": candidate_permute_bytes,
        "candidate_width": candidate_width,
        "candidate_dispatch_path": candidate_dispatch_path,
        "candidate_dispatch_min_lc": candidate_dispatch_min_lc,
        "candidate_hard_eligible": candidate_hard_eligible,
        "rows": total_rows,
    }


def _worker_main(
    workload: dict[str, Any],
    args_dict: dict[str, Any],
    result_queue: Any,
) -> None:
    try:
        ns = argparse.Namespace(**args_dict)
        result_queue.put(_run_one_workload(workload, ns))
    except BaseException:
        result_queue.put(
            {
                "id": workload.get("id") or workload.get("name") or "<unknown>",
                "status": "ERROR",
                "production": bool(workload.get("production", True)),
                "headline": bool(workload.get("headline", False)),
                "fallback": bool(workload.get("fallback", False)),
                "workload": result_schema.public_workload(workload),
                "error": traceback.format_exc(),
            }
        )


def _run_isolated(workload: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    ctx = get_context("spawn")
    result_queue = ctx.Queue()
    proc = ctx.Process(target=_worker_main, args=(workload, vars(args), result_queue))
    proc.start()
    workload_id = workload.get("id") or workload.get("name") or "<unknown>"
    # Read the queue before joining: a worker cannot exit until its feeder
    # thread flushes, and joining first can deadlock on a large payload.
    try:
        result = result_queue.get(timeout=args.timeout_seconds)
    except queue.Empty:
        proc.terminate()
        proc.join(10)
        return {
            "id": workload_id,
            "status": "TIMEOUT",
            "production": bool(workload.get("production", True)),
            "headline": bool(workload.get("headline", False)),
            "fallback": bool(workload.get("fallback", False)),
            "workload": result_schema.public_workload(workload),
            "timeout_seconds": args.timeout_seconds,
        }
    proc.join(10)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
    return result


def _gpu_name() -> str:
    if not torch.cuda.is_available():
        return "cuda-unavailable"
    return torch.cuda.get_device_name(torch.cuda.current_device())


def _device_smi() -> str:
    try:
        return subprocess.check_output(
            ["mx-smi"], text=True, stderr=subprocess.STDOUT, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version
        return version(name)
    except (PackageNotFoundError, ValueError, OSError):
        return "unavailable"


def _smi_versions() -> dict[str, str]:
    """Read MACA, kernel-driver, and mx-smi versions from the platform tool."""
    import re

    try:
        output = subprocess.check_output(
            ["mx-smi"], text=True, stderr=subprocess.STDOUT, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "maca": f"unavailable: {exc}",
            "driver": "unavailable",
            "mx_smi": "unavailable",
        }
    found = {}
    for key, pattern in (
        ("maca", r"MACA Version:\s*(\S+)"),
        ("driver", r"Kernel Mode Driver Version:\s*(\S+)"),
        ("mx_smi", r"MX-SMI\s+(\d+(?:\.\d+)*)"),
    ):
        match = re.search(pattern, output)
        found[key] = match.group(1) if match else "unavailable"
    return found


def _smi_listing() -> str:
    try:
        return subprocess.check_output(
            ["mx-smi", "-L"], text=True, stderr=subprocess.STDOUT, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"mx-smi -L failed: {exc}") from exc


def _probe_pci_bus_id(physical_id: int, listing: str) -> str:
    return result_schema.pci_bus_id_from_listing(listing, physical_id)


def _probe_gpu_uuid(physical_id: int, listing: str) -> str:
    """Prefer the torch-reported UUID; fall back to the platform listing.

    Both are read from the machine; nothing is synthesized. If neither source
    yields exactly one well-formed UUID for the assigned device, the run is
    blocked rather than guessed.
    """
    props = torch.cuda.get_device_properties(0)
    text = str(getattr(props, "uuid", ""))
    if result_schema.UUID_RE.match(text):
        return text
    return result_schema.uuid_from_listing(listing, physical_id)


def _evidence_class(gpu_name: str) -> str:
    override = os.environ.get("KDA_EVIDENCE_CLASS")
    if override:
        return override
    upper = (gpu_name or "").upper()
    if "C550" in upper:
        return "deploy"
    if "C500" in upper:
        return "non_deploy"
    return "unknown"


def _gpu_arch(gpu_name: str) -> str:
    upper = (gpu_name or "").upper()
    if "C550" in upper:
        return "C550"
    if "C500" in upper:
        return "C500"
    return "unknown"


def _provenance(
    args: argparse.Namespace,
    workloads: list[dict[str, Any]],
    *,
    all_workloads: list[dict[str, Any]],
    skipped_composite: list[str] | None = None,
) -> dict[str, Any]:
    identity = metax_gate.run_identity(ROOT)
    gpu_name = _gpu_name()
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": _pkg_version("triton"),
        "deep_gemm": _pkg_version("deep_gemm"),
        **_smi_versions(),
        "task_code_sha256": identity.get("task_code_sha256"),
    }
    return {
        **identity,
        "measurement_status": "gpu_measured",
        "gate_status": "PARTIAL",
        "task": result_schema.TASK,
        "host": platform.node(),
        "command": " ".join(sys.argv),
        "versions": versions,
        "gpu_arch": _gpu_arch(gpu_name),
        "evidence_class": _evidence_class(gpu_name),
        "task_dir": str(ROOT),
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu_name,
        "smi_tool": "mx-smi",
        "device_smi_before": _device_smi(),
        "workload_count": len(workloads),
        "workloads_total": len(all_workloads),
        "selected_workload_ids": [
            str(w.get("id") or w.get("name") or w.get("function"))
            for w in workloads
        ],
        "workloads_path": str(args.workloads),
        "workloads_sha256": _pre_sha256(args.workloads),
        "skipped_composite": list(skipped_composite or []),
        "sampling_policy": "common inner, alternating order",
        "settings": {
            "seed": args.seed,
            "atol": args.atol,
            "rtol": args.rtol,
            "warmup_runs": args.warmup_runs,
            "num_trials": args.num_trials,
            "inner_iterations_min": args.inner_iterations_min,
            "inner_iterations_max": args.inner_iterations_max,
            "target_sample_us": args.target_sample_us,
            "timeout_seconds": args.timeout_seconds,
            "isolated": args.isolated,
            "correctness_rows": args.correctness_rows,
        },
    }


def _headline(results: list[dict[str, Any]]) -> dict[str, Any]:
    passed = [r for r in results if r.get("status") == "PASSED"]
    headline_rows = [r for r in passed if r.get("headline") is True]
    if not headline_rows:
        headline_rows = [
            r for r in passed
            if r.get("production", True) and r.get("fallback") is not True
        ]
    speedups = [float(r["speedup"]) for r in headline_rows if float(r["speedup"]) > 0]
    if not speedups:
        return {"headline_workloads": len(headline_rows), "geomean_speedup": None}
    log_mean = sum(math.log(x) for x in speedups) / len(speedups)
    return {
        "headline_workloads": len(headline_rows),
        "geomean_speedup": math.exp(log_mean),
        "arithmetic_mean_speedup": statistics.mean(speedups),
        "min_speedup": min(speedups),
        "max_speedup": max(speedups),
    }


def _load_workloads(path: Path, only: list[str] | None) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    if not only:
        return data
    selected = set(only)
    return [
        w for w in data
        if str(w.get("id") or w.get("name") or w.get("function")) in selected
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workloads", type=Path, default=DEFAULT_WORKLOADS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--only", nargs="*", help="run only workload ids listed here")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--num-trials", type=int, default=7)
    parser.add_argument("--inner-iterations-min", type=int, default=1)
    parser.add_argument("--inner-iterations-max", type=int, default=4096)
    parser.add_argument("--target-sample-us", type=float, default=1000.0)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument(
        "--correctness-rows",
        type=int,
        default=0,
        help=(
            "compare only N rows per trial (0 = all rows); timing always "
            "covers every row. Used by the aggregate driver, whose 8,368-row "
            "chunks would otherwise exceed the CPU comparator budget."
        ),
    )
    parser.add_argument(
        "--correctness-stratified",
        action="store_true",
        help=(
            "when --correctness-rows bounds the sample, compare the first "
            "N/2 and last N/2 rows instead of a row prefix; the policy is "
            "recorded in the result and aggregate records"
        ),
    )
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--no-isolated", dest="isolated", action="store_false")
    parser.set_defaults(isolated=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        cuda_available = torch.cuda.is_available()
    except BaseException as exc:  # noqa: BLE001 - a broken stack must block
        _pre_record(
            args,
            measurement_status="blocked",
            missing_item="torch CUDA probe (MACA stack)",
            error=f"{type(exc).__name__}: {exc}",
        )
        return 2
    if not cuda_available:
        _pre_record(
            args,
            measurement_status="blocked",
            missing_item="torch reports CUDA unavailable",
            error="CUDA is required for this benchmark",
        )
        return 2
    all_workloads = _load_workloads(args.workloads, None)
    selected = _load_workloads(args.workloads, args.only)
    if not selected:
        raise SystemExit(f"no workloads selected from {args.workloads}")
    composite = [
        w for w in selected if w.get("function") == "consume_aggregate"
    ]
    if composite:
        names = [
            str(w.get("id") or w.get("name") or w.get("function"))
            for w in composite
        ]
        if args.only:
            raise SystemExit(
                f"composite workload(s) {names} cannot run in the single-call "
                "harness; use bench/aggregate_consume.py --plan/--run"
            )
        skipped_composite = names
        workloads = [
            w for w in selected if w.get("function") != "consume_aggregate"
        ]
        print(
            f"skipping composite workload(s) {names}; "
            "use bench/aggregate_consume.py --run for the chunk aggregate",
            flush=True,
        )
        if not workloads:
            raise SystemExit("no single-call workloads selected")
    else:
        skipped_composite = []
        workloads = selected

    physical_id = metax_gate.assert_device_identity()
    if torch.cuda.device_count() != 1 or torch.device(args.device) != torch.device("cuda:0"):
        raise SystemExit("Pin one physical GPU and run the MetaX benchmark on logical cuda:0")
    try:
        listing = _smi_listing()
        pci_bus_id = _probe_pci_bus_id(physical_id, listing)
    except ValueError as exc:
        _pre_record(
            args,
            measurement_status="blocked",
            missing_item="PCI bus id probe (mx-smi -L)",
            error=str(exc),
        )
        return 2
    try:
        gpu_uuid = _probe_gpu_uuid(physical_id, listing)
    except ValueError as exc:
        _pre_record(
            args,
            measurement_status="blocked",
            missing_item="GPU UUID probe (torch device properties or mx-smi -L)",
            error=str(exc),
        )
        return 2
    idle_before = metax_gate.assert_idle(physical_id, "start")
    _poison_self_test()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance = _provenance(
        args,
        workloads,
        all_workloads=all_workloads,
        skipped_composite=skipped_composite,
    )
    provenance["physical_gpu_id"] = physical_id
    provenance["pci_bus_id"] = pci_bus_id
    provenance["gpu_uuid"] = gpu_uuid
    provenance["idle_before"] = idle_before
    results: list[dict[str, Any]] = []
    with args.out.open("w") as f:
        f.write(json.dumps(result_schema.provenance_record(provenance)) + "\n")
        for workload in workloads:
            workload_id = workload.get("id") or workload.get("name") or workload.get("function")
            print(f"== workload {workload_id} ==", flush=True)
            result = _run_isolated(workload, args) if args.isolated else _run_one_workload(workload, args)
            results.append(result)
            f.write(json.dumps(result_schema.result_record(provenance, result)) + "\n")
            f.flush()
            if result.get("status") == "PASSED":
                print(
                    f"PASSED speedup={result['speedup']:.4f} "
                    f"baseline={result['baseline']['median_us']:.3f}us "
                    f"candidate={result['candidate']['median_us']:.3f}us",
                    flush=True,
                )
            else:
                print(f"{result.get('status')} {result.get('error') or result.get('correctness')}", flush=True)

        idle_after = metax_gate.assert_idle(physical_id, "end")
        eligible_passed = sum(
            1
            for result in results
            if result.get("status") == "PASSED"
            and result.get("fallback") is not True
        )
        summary = result_schema.summary_record(
            provenance,
            headline=_headline(results),
            passed=sum(r.get("status") == "PASSED" for r in results),
            total=len(results),
            eligible_passed=eligible_passed,
            idle_after=idle_after,
        )
        summary["device_smi_after"] = _device_smi()
        f.write(json.dumps(summary) + "\n")

    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
