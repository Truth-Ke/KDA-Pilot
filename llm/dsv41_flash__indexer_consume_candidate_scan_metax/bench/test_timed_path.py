#!/usr/bin/env python3
"""Static proof that the benchmark's timed path is pre-bound.

Round-3 review BS-5: the old adapter ran ``inspect.signature`` and the full
candidate operand validation on every launch inside the timed loop, which
inflates the candidate side relative to the deployed C++ baseline. The fix is
to bind both callables once in ``make_case``. This test parses the sources with
``ast`` (it cannot import them: adapter imports torch and candidate_scores
imports triton) and rejects any regression:

  * ``call_baseline`` / ``call_candidate`` bodies contain one closure call and
    no import, no ``inspect``, no ``validate_*``, and no direct kernel wrapper;
  * ``make_case`` binds the deployed callable and the candidate launcher once;
  * ``make_candidate_launcher`` performs its validation once, and the closure
    it returns calls only the kernel.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
TASK_DIR = BENCH_DIR.parent
ADAPTER = BENCH_DIR / "adapter.py"
CANDIDATE = TASK_DIR / "solution" / "candidate_scores.py"
BENCHMARK = BENCH_DIR / "benchmark.py"

FORBIDDEN_CALLS = {
    "candidate_scores_int8",
    "candidate_fallback_reason",
    "validate_inputs",
    "validate_devices",
    "validate_request_length",
    "signature",
}


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def _body_without_docstring(fn: ast.FunctionDef) -> list[ast.stmt]:
    body = list(fn.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    return body


def _call_names(fn: ast.FunctionDef) -> list[str]:
    names = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Subscript)
                and isinstance(func.value, ast.Name)
                and func.value.id.startswith("_")
            ):
                # ``_candidate_kernel[grid](...)``: the kernel launch.
                names.append(func.value.id)
            elif isinstance(func, ast.Name):
                names.append(func.id)
            elif isinstance(func, ast.Attribute):
                names.append(func.attr)
    return names


def _imports(fn: ast.FunctionDef) -> list[str]:
    names = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    return names


def _single_closure_key(fn: ast.FunctionDef) -> str | None:
    """Return the string key of a one-statement ``inputs[<key>]()`` body."""
    body = _body_without_docstring(fn)
    if len(body) != 1 or not isinstance(body[0], ast.Expr):
        return None
    call = body[0].value
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Subscript):
        return None
    key = call.func.slice
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return key.value
    return None


def main() -> int:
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

    adapter = ast.parse(ADAPTER.read_text(encoding="utf-8"))
    candidate = ast.parse(CANDIDATE.read_text(encoding="utf-8"))
    benchmark = ast.parse(BENCHMARK.read_text(encoding="utf-8"))
    adapter_fns = _functions(adapter)
    candidate_fns = _functions(candidate)
    benchmark_fns = _functions(benchmark)

    for name in ("call_baseline", "call_candidate", "make_case", "_bind_deployed"):
        check(f"adapter_defines_{name}", name in adapter_fns)

    check(
        "call_baseline_is_bound_closure",
        _single_closure_key(adapter_fns["call_baseline"]) == "baseline_launch",
    )
    check(
        "call_candidate_is_bound_closure",
        _single_closure_key(adapter_fns["call_candidate"]) == "candidate_launch",
    )
    for name in ("call_baseline", "call_candidate"):
        check(
            f"{name}_has_no_validation_or_import",
            not (FORBIDDEN_CALLS & set(_call_names(adapter_fns[name])))
            and not _imports(adapter_fns[name]),
        )

    make_case_calls = _call_names(adapter_fns["make_case"])
    check(
        "make_case_binds_deployed_twice",
        make_case_calls.count("_bind_deployed") == 2,
    )
    check(
        "make_case_binds_candidate_launcher_once",
        make_case_calls.count("make_candidate_launcher") == 1,
    )
    check(
        "make_case_does_not_probe_signature",
        "signature" not in make_case_calls,
    )

    bind_calls = _call_names(adapter_fns["_bind_deployed"])
    check(
        "_bind_deployed_probes_signature_once",
        bind_calls.count("signature") == 1,
    )
    check(
        "_bind_deployed_imports_deep_gemm",
        any(
            isinstance(node, ast.Import)
            and any(alias.name == "deep_gemm" for alias in node.names)
            for node in ast.walk(adapter_fns["_bind_deployed"])
        ),
    )
    bind_launch = [
        node
        for node in ast.walk(adapter_fns["_bind_deployed"])
        if isinstance(node, ast.FunctionDef) and node.name == "launch"
    ]
    check("bind_deployed_returns_launch_closure", len(bind_launch) == 1)
    if bind_launch:
        launch_names = {
            node.id
            for node in ast.walk(bind_launch[0])
            if isinstance(node, ast.Name)
        }
        check(
            "bind_launch_does_not_capture_inputs_dict",
            "inputs" not in launch_names,
        )

    check(
        "candidate_defines_launcher",
        "make_candidate_launcher" in candidate_fns,
    )
    launcher_calls = _call_names(candidate_fns["make_candidate_launcher"])
    check(
        "launcher_validates_once",
        launcher_calls.count("_prepare_candidate_call") == 1,
    )
    check(
        "launcher_has_no_forbidden_calls",
        not (FORBIDDEN_CALLS & set(launcher_calls)),
    )
    launch_fns = [
        node
        for node in ast.walk(candidate_fns["make_candidate_launcher"])
        if isinstance(node, ast.FunctionDef) and node.name == "launch"
    ]
    check("launcher_returns_launch_closure", len(launch_fns) == 1)
    if launch_fns:
        launch_calls = _call_names(launch_fns[0])
        check(
            "launch_closure_calls_only_kernel",
            launch_calls == ["_candidate_kernel"],
        )

    timed_fns = benchmark_fns["_run_one_workload"]
    timed_calls = set(_call_names(timed_fns))
    check(
        "harness_timed_path_has_no_signature_probe",
        "signature" not in timed_calls,
    )
    check(
        "harness_timed_path_calls_adapter_boundary",
        "call_baseline" in timed_calls and "call_candidate" in timed_calls,
    )

    print(f"{checks - failures}/{checks} timed-path checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
