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

    prepare_baseline(workload, inputs, n) / prepare_candidate(workload, inputs, n)
        IN-PLACE CONTRACT DELTA (metax_kernel_optimization_rules.md §8: "For
        in-place operators, each timed call needs its own initial state,
        prepared outside the timed region on both sides"). When present, the
        harness calls prepare_<side>(n) BEFORE every window of n calls
        (correctness call, warmup, each calibration probe, each timed window),
        outside the event/wall window, and the adapter's call_<side> consumes
        one prepared fresh state per call. When absent, behavior is exactly
        the shared template. See docs/benchmark_method.md for the full delta.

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

import torch


ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_WORKLOADS = BENCH_DIR / "workloads.json"
DEFAULT_OUTPUT = BENCH_DIR / "results.jsonl"

# Evidence provenance attests the measured inputs: source, harness, workload
# contract and config. Generated evidence (docs/, results jsonl, logs) is
# excluded so a run's own outputs do not make the next stage look dirty.
EVIDENCE_PATHS = (
    "solution",
    "baseline",
    "tests",
    "config.toml",
    "bench/adapter.py",
    "bench/benchmark.py",
    "bench/correctness.py",
    "bench/summarize_results.py",
    "bench/metax_gate.py",
    "bench/derive_floor.py",
    "bench/validate_workloads.py",
    "bench/workloads.json",
    "bench/workload_manifest.json",
)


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


def _inplace_skip_self_test() -> None:
    """In-place counterpart of _poison_self_test.

    For an in-place operator the output buffers ARE the input buffers, so they
    cannot be NaN-poisoned without destroying the fresh initial state. A
    skipped launch instead leaves the buffer holding its raw input state.
    Prove the default compare rejects raw input state against correctly
    mutated buffers -- a comparator that cannot fail is not a gate.
    """
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    r = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(64, device="cuda", dtype=torch.bfloat16, generator=g)
    s = x.float() + r.float()
    mutated = [
        (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16),
        s.to(torch.bfloat16),
    ]
    verdict = _default_compare({}, mutated, [x, r], {"atol": 7e-2, "rtol": 2e-2})
    if verdict["ok"]:
        raise SystemExit("in-place skip self-test FAILED: unmutated input state accepted as output")


def _cuda_event_time_us(
    fn: Callable[[], None],
    inner_iterations: int,
    prepare: Callable[[int], None] | None = None,
) -> tuple[float, float]:
    torch.cuda.synchronize()
    if prepare is not None:
        # In-place delta: fresh per-call initial states, prepared and synced
        # OUTSIDE the event/wall window (rules §8; data restore is excluded
        # from timing per standalone_llm_benchmark.md).
        prepare(inner_iterations)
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


def _calibrate_inner(
    fn: Callable[[], None],
    *,
    inner_min: int,
    inner_max: int,
    target_sample_us: float,
    prepare: Callable[[int], None] | None = None,
) -> int:
    inner = max(1, inner_min)
    while True:
        elapsed_us, _ = _cuda_event_time_us(fn, inner, prepare)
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
    # Isolation gate AFTER the adapter import: if sgl_kernel/flashinfer pulled
    # in sglang, this is the point where it becomes visible.
    metax_gate.assert_no_banned_imports()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    physical_id = metax_gate.assert_device_identity()
    metax_gate.assert_runtime_device(physical_id)
    versions_fn = getattr(adapter, "assert_versions", None)
    if versions_fn is not None:
        versions_fn()
    callable_fn = getattr(adapter, "assert_baseline_callable", None)
    if callable_fn is not None:
        callable_fn()
    assert_binary_fn = getattr(adapter, "assert_loaded_binary", None)

    # In-place delta: optional per-side fresh-state preparation hooks.
    prep_b = getattr(adapter, "prepare_baseline", None)
    prep_c = getattr(adapter, "prepare_candidate", None)
    if prep_b is not None or prep_c is not None:
        _inplace_skip_self_test()

    baseline_samples: list[float] = []
    candidate_samples: list[float] = []
    baseline_wall_samples: list[float] = []
    candidate_wall_samples: list[float] = []
    baseline_inner = args.inner_iterations_min
    candidate_inner = args.inner_iterations_min
    first_call = None

    compare = getattr(adapter, "compare_outputs", _default_compare)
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
        tolerance = _case_get_optional(case, "tolerance") or {
            "atol": float(workload.get("atol", args.atol)),
            "rtol": float(workload.get("rtol", args.rtol)),
        }

        baseline_fn = lambda: adapter.call_baseline(
            workload, inputs, baseline_outputs
        )
        candidate_fn = lambda: adapter.call_candidate(
            workload, inputs, candidate_outputs
        )
        prep_b_fn = (lambda n: prep_b(workload, inputs, n)) if prep_b else None
        prep_c_fn = (lambda n: prep_c(workload, inputs, n)) if prep_c else None

        _poison_outputs(baseline_outputs)
        _poison_outputs(candidate_outputs)
        # In-place delta: for in-place contracts the output buffers are the
        # input buffers; prepare overwrites the NaN poison with the fresh
        # initial state the call must start from. Skipped-launch detection is
        # covered by _inplace_skip_self_test + the mutation checks in
        # bench/correctness.py instead of NaN poisoning.
        if prep_b_fn is not None:
            prep_b_fn(1)
        if prep_c_fn is not None:
            prep_c_fn(1)
        t_first_b = time.perf_counter()
        baseline_fn()
        torch.cuda.synchronize()
        baseline_first_us = (time.perf_counter() - t_first_b) * 1e6
        t_first_c = time.perf_counter()
        candidate_fn()
        torch.cuda.synchronize()
        candidate_first_us = (time.perf_counter() - t_first_c) * 1e6
        if trial == 0:
            first_call = {"baseline": baseline_first_us,
                          "candidate": candidate_first_us}
        if trial == 0 and assert_binary_fn is not None:
            # The baseline AOT module loads on its first live call; pin its
            # path and sha256 before any timing window.
            assert_binary_fn()
        correctness = compare(
            workload, baseline_outputs, candidate_outputs, tolerance
        )
        if not correctness.get("ok", False):
            return {
                "id": workload_id,
                "status": "INCORRECT",
                "workload": workload,
                "correctness": correctness,
            }

        if prep_b_fn is not None:
            prep_b_fn(args.warmup_runs)
        if prep_c_fn is not None:
            prep_c_fn(args.warmup_runs)
        for _ in range(args.warmup_runs):
            baseline_fn()
            candidate_fn()
        torch.cuda.synchronize()

        if trial == 0:
            baseline_inner = _calibrate_inner(
                baseline_fn,
                inner_min=args.inner_iterations_min,
                inner_max=args.inner_iterations_max,
                target_sample_us=args.target_sample_us,
                prepare=prep_b_fn,
            )
            candidate_inner = _calibrate_inner(
                candidate_fn,
                inner_min=args.inner_iterations_min,
                inner_max=args.inner_iterations_max,
                target_sample_us=args.target_sample_us,
                prepare=prep_c_fn,
            )
            # Both sides must use one common inner count so the timing windows
            # are comparable. The shared template calibrates each side
            # independently, which lets the faster side run a shorter window;
            # taking the max keeps the faster side's window at least as long
            # as the slower side's.
            baseline_inner = candidate_inner = max(baseline_inner, candidate_inner)

        order = ("baseline", "candidate")
        if random.Random(seed).randint(0, 1):
            order = ("candidate", "baseline")

        trial_values: dict[str, tuple[float, float]] = {}
        for side in order:
            if side == "baseline":
                trial_values[side] = _cuda_event_time_us(baseline_fn, baseline_inner, prep_b_fn)
            else:
                trial_values[side] = _cuda_event_time_us(candidate_fn, candidate_inner, prep_c_fn)

        base_us, base_wall_us = trial_values["baseline"]
        cand_us, cand_wall_us = trial_values["candidate"]
        baseline_samples.append(base_us)
        candidate_samples.append(cand_us)
        baseline_wall_samples.append(base_wall_us)
        candidate_wall_samples.append(cand_wall_us)

    baseline = _stats(baseline_samples, baseline_inner)
    candidate = _stats(candidate_samples, candidate_inner)
    speedup = baseline.median_us / candidate.median_us if candidate.median_us > 0 else math.inf

    route = candidate_meta = binary_path = binary_sha = None
    route_fn = getattr(adapter, "candidate_route", None)
    if route_fn is not None:
        try:
            route = route_fn(inputs)
        except Exception:
            route = None
    meta_fn = getattr(adapter, "candidate_metadata", None)
    if meta_fn is not None:
        try:
            candidate_meta = meta_fn()
        except Exception:
            candidate_meta = None
    binary_fn = getattr(adapter, "loaded_binary_path", None)
    if binary_fn is not None:
        try:
            binary_path = binary_fn()
            binary_sha = _sha256_file(Path(binary_path))
        except Exception:
            pass

    return {
        "id": workload_id,
        "status": "PASSED",
        "production": bool(workload.get("production", True)),
        "workload": workload,
        "route": route,
        "first_call_us": first_call,
        "candidate_metadata": candidate_meta,
        "baseline_binary": binary_path,
        "baseline_binary_sha256": binary_sha,
        "baseline": _stats_dict(baseline),
        "candidate": _stats_dict(candidate),
        "baseline_wall_us": baseline_wall_samples,
        "candidate_wall_us": candidate_wall_samples,
        "speedup": speedup,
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
                "workload": workload,
                "error": traceback.format_exc(),
            }
        )


def _run_isolated(workload: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    ctx = get_context("spawn")
    result_queue = ctx.Queue()
    proc = ctx.Process(target=_worker_main, args=(workload, vars(args), result_queue))
    proc.start()
    proc.join(args.timeout_seconds)
    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        return {
            "id": workload.get("id") or workload.get("name") or "<unknown>",
            "status": "TIMEOUT",
            "workload": workload,
            "timeout_seconds": args.timeout_seconds,
        }
    try:
        return result_queue.get_nowait()
    except queue.Empty:
        return {
            "id": workload.get("id") or workload.get("name") or "<unknown>",
            "status": "ERROR",
            "workload": workload,
            "error": f"worker exited with code {proc.exitcode} and returned no result",
        }


def _gpu_name() -> str:
    if not torch.cuda.is_available():
        return "cuda-unavailable"
    return torch.cuda.get_device_name(torch.cuda.current_device())


def _smi_tool() -> str:
    """MetaX patch: pick the device tool that matches the actual hardware.

    Together with the metax_gate hooks, the poison self-test and the in-place
    prepare hooks (documented in docs/benchmark_method.md), this is the full
    delta from llm/docs/standalone_llm_benchmark_template.py. The event/wall
    window itself, calibration, A/B ordering, isolation and statistics are
    untouched. MACA exposes torch.cuda.* through the MetaX PyTorch port, so
    the event timer needs no change; only the NVIDIA device-information call
    does.
    """
    try:
        if "MetaX" in torch.cuda.get_device_name(torch.cuda.current_device()):
            return "mx-smi"
    except Exception:
        pass
    return "nvidia-smi"


def _nvidia_smi() -> str:
    tool = _smi_tool()
    command = (
        [tool]
        if tool == "mx-smi"
        else [
            tool,
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader",
        ]
    )
    try:
        return subprocess.check_output(
            command, text=True, stderr=subprocess.STDOUT, timeout=10,
        ).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], text=True,
            stderr=subprocess.DEVNULL, timeout=30,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _package_version(name: str) -> str | None:
    try:
        import importlib.metadata as metadata

        return metadata.version(name)
    except Exception:
        return None


def _module_version(name: str) -> str | None:
    """Fallback for packages that ship no importlib metadata (sgl_kernel)."""
    try:
        module = __import__(name)
        return getattr(module, "__version__", None)
    except Exception:
        return None


def _maca_version() -> str | None:
    try:
        text = subprocess.check_output(["mx-smi"], text=True, timeout=30)
        for line in text.splitlines():
            if "MACA Version:" in line:
                return line.split("MACA Version:", 1)[1].strip().split()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _triton_cache_dir() -> str | None:
    env = os.environ.get("TRITON_CACHE_DIR")
    if env:
        return env
    try:
        import triton.runtime.cache as triton_cache

        getter = getattr(triton_cache, "default_cache_dir", None)
        if callable(getter):
            return str(getter())
    except Exception:
        pass
    for candidate in (os.path.expanduser("~/.triton/cache"), "/tmp/triton_cache"):
        if os.path.isdir(candidate):
            return candidate
    return None


def _provenance(args: argparse.Namespace, workloads: list[dict[str, Any]]) -> dict[str, Any]:
    candidate_source = ROOT / "solution" / "fused_add_rmsnorm_mctriton.py"
    workloads_path = BENCH_DIR / "workloads.json"
    capture_path = os.environ.get(
        "KDA_CAPTURE_PATH", "/tmp/kda-metax/capture/all-calls.jsonl")
    capture_file = Path(capture_path)
    dirty = _git_value("status", "--porcelain", "--", *EVIDENCE_PATHS)
    dirty_all = _git_value("status", "--porcelain", "--", ".")
    allow_unverified = bool(getattr(args, "allow_unverified_git", False))
    env_commit = os.environ.get("KDA_GIT_COMMIT")
    env_dirty = os.environ.get("KDA_GIT_DIRTY")
    if (env_commit or (env_dirty is not None and env_dirty != "")) and not allow_unverified:
        raise SystemExit(
            "KDA_GIT_COMMIT/KDA_GIT_DIRTY are unverified provenance overrides; "
            "run from a clean git checkout, or pass --allow-unverified-git"
        )
    if env_dirty is not None and env_dirty != "":
        git_dirty = env_dirty.lower() in ("1", "true", "yes")
    elif dirty is None:
        git_dirty = None  # git unavailable: do not claim a clean tree
    else:
        git_dirty = bool(dirty)
    git_commit = env_commit or _git_value("rev-parse", "HEAD")
    if not allow_unverified:
        if git_commit is None:
            raise SystemExit(
                "git commit unavailable; run from a git checkout or pass "
                "--allow-unverified-git for a non-evidence run"
            )
        if git_dirty is None or git_dirty:
            raise SystemExit(
                f"git state is dirty/unknown (commit={git_commit}, "
                f"dirty={git_dirty}); commit the tree or pass "
                "--allow-unverified-git for a non-evidence run"
            )
    harness_files = ("benchmark.py", "adapter.py", "correctness.py",
                     "summarize_results.py", "metax_gate.py",
                     "validate_workloads.py", "derive_floor.py")
    return {
        "task_dir": str(ROOT),
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": _gpu_name(),
        "smi_tool": _smi_tool(),
        "device_smi_before": _nvidia_smi(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_status": dirty,
        "git_status_task_subtree": dirty_all,
        "git_state_scope": list(EVIDENCE_PATHS),
        "candidate_source": str(candidate_source),
        "candidate_source_sha256": _sha256_file(candidate_source),
        "harness_sha256": {
            name: _sha256_file(BENCH_DIR / name) for name in harness_files
        },
        "workloads_sha256": _sha256_file(workloads_path),
        "capture_path": capture_path if capture_file.exists() else None,
        "capture_sha256": _sha256_file(capture_file) if capture_file.exists() else None,
        "versions": {
            "torch": torch.__version__,
            "triton": _package_version("triton"),
            "sgl_kernel": _package_version("sgl_kernel") or _module_version("sgl_kernel"),
            "flashinfer": _package_version("flashinfer"),
            "mcoplib": _package_version("mcoplib"),
        },
        "maca_sdk": _maca_version(),
        "triton_cache_dir": _triton_cache_dir(),
        "triton_enable_persistent_autotune_configs": os.environ.get(
            "TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS"),
        "triton_autotune_config_path": os.environ.get("TRITON_AUTOTUNE_CONFIG_PATH"),
        "workload_count": len(workloads),
        "settings": {
            "warmup_runs": args.warmup_runs,
            "num_trials": args.num_trials,
            "inner_iterations_min": args.inner_iterations_min,
            "inner_iterations_max": args.inner_iterations_max,
            "target_sample_us": args.target_sample_us,
            "timeout_seconds": args.timeout_seconds,
            "isolated": args.isolated,
        },
    }


def _regime_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-regime descriptive summary. Deliberately no cross-regime geomean."""
    passed = [r for r in results if r.get("status") == "PASSED"]
    production = [r for r in passed if r.get("production", True)]

    def geomean(values: list[float]) -> float | None:
        return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None

    regimes: dict[str, Any] = {}
    for name, predicate in (
        ("decode", lambda m: m <= 8),
        ("prefill", lambda m: m > 8),
    ):
        scored: list[tuple[float, int]] = []
        for r in production:
            try:
                m = int(r["workload"]["tensors"]["arg.0"]["shape"][0])
            except (KeyError, TypeError, IndexError, ValueError):
                continue
            if not predicate(m):
                continue
            b_wall = statistics.median(r["baseline_wall_us"])
            c_wall = statistics.median(r["candidate_wall_us"])
            if c_wall <= 0:
                continue
            speed = b_wall / c_wall
            if not math.isfinite(speed):
                continue
            # Keep the speedup and its call weight paired from the same row.
            scored.append((speed, int(r["workload"].get("observed_calls", 0))))
        speedups = [speed for speed, _ in scored]
        calls = [calls for _, calls in scored]
        total_calls = sum(calls)
        call_weighted = (
            math.exp(sum(c * math.log(s) for c, s in zip(calls, speedups)) / total_calls)
            if total_calls > 0 and speedups else None
        )
        regimes[name] = {
            "production_rows": len(scored),
            "production_calls": total_calls,
            "wall_geomean_equal_weight": geomean(speedups),
            "wall_geomean_call_weighted": call_weighted,
            "wall_min": min(speedups) if speedups else None,
            "wall_max": max(speedups) if speedups else None,
        }
    return regimes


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
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--no-isolated", dest="isolated", action="store_false")
    parser.add_argument(
        "--allow-unverified-git",
        action="store_true",
        help="permit a non-git or dirty copy and env-asserted git provenance "
             "(never use for evidence runs)",
    )
    parser.set_defaults(isolated=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    import validate_workloads

    validate_workloads.validate_file(args.workloads)
    workloads = _load_workloads(args.workloads, args.only)
    if not workloads:
        raise SystemExit(f"no workloads selected from {args.workloads}")

    physical_id = metax_gate.assert_device_identity()
    runtime_device = metax_gate.assert_runtime_device(physical_id)
    idle_before = metax_gate.assert_idle(physical_id, "start")
    _poison_self_test()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    provenance = _provenance(args, workloads)
    provenance["physical_gpu_id"] = physical_id
    provenance["runtime_device"] = runtime_device
    provenance["idle_before"] = idle_before
    results: list[dict[str, Any]] = []
    with args.out.open("w") as f:
        f.write(json.dumps({"event": "provenance", **provenance}) + "\n")
        for workload in workloads:
            workload_id = workload.get("id") or workload.get("name") or workload.get("function")
            print(f"== workload {workload_id} ==", flush=True)
            result = _run_isolated(workload, args) if args.isolated else _run_one_workload(workload, args)
            results.append(result)
            f.write(json.dumps({"event": "result", **result}) + "\n")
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

        summary = {
            "event": "summary",
            # Per-regime only; the cross-regime headline was deliberately removed.
            "regimes": _regime_summary(results),
            "passed": sum(r.get("status") == "PASSED" for r in results),
            "total": len(results),
            "device_smi_after": _nvidia_smi(),
            "idle_after": metax_gate.assert_idle(physical_id, "end"),
        }
        f.write(json.dumps(summary) + "\n")

    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
