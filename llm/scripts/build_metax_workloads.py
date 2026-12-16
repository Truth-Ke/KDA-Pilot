#!/usr/bin/env python3
"""Freeze MetaX captured call records into a task's workloads.json.

This is the MetaX counterpart to ``aggregate_sglang_shape_capture.py``. It does
not replace that script and does not modify ``build_e2e_tasks.py``: the NVIDIA
task generator hardcodes b200 and is out of scope for the first MetaX POCs.

Row schema is produced by the *existing* ``compact_workload`` helper so MetaX
rows are byte-compatible with the NVIDIA capture format and the shared
benchmark template can consume them unchanged.

Usage:
    python llm/scripts/build_metax_workloads.py \
        --records /tmp/.../all-calls.jsonl \
        --repo-root . \
        --task qwen3_8b__rmsnorm_metax \
        --function sglang.srt.layers.layernorm.rmsnorm \
        --model /path/to/model \
        --markers /tmp/.../markers.jsonl \\
        --capture-note "..."
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any


def _load_aggregator(repo_root: Path):
    path = repo_root / "llm" / "scripts" / "aggregate_sglang_shape_capture.py"
    spec = importlib.util.spec_from_file_location("_kda_agg", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(
    records: list[Path],
    repo_root: Path,
    task: str,
    function: str,
    model: str,
    capture_note: str,
    markers_path: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    agg = _load_aggregator(repo_root)
    markers = agg.load_markers(markers_path)

    rows: list[dict[str, Any]] = []
    for path in records:
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{line_no}: bad JSON: {exc}") from exc
                if row.get("event") == "call" and row.get("function") == function:
                    rows.append(row)
    if not rows:
        raise SystemExit(f"no captured calls for {function!r} in {[str(p) for p in records]}")

    # Warmup is separated by label, never hand-filtered. A call outside every
    # marker window is start-up / graph-capture / autotune traffic. Those shapes
    # are often the LARGEST the process ever sees, so mixing them into the
    # production set systematically mistunes the kernel. They are retained as
    # non-production regression rows, not dropped.
    groups: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    prod_counts: Counter = Counter()
    warm_counts: Counter = Counter()
    scenarios: dict[str, Counter] = {}
    for row in rows:
        key = agg.record_signature(row)
        scenario = agg.scenario_for_time(markers, row.get("time"))
        if scenario is None:
            warm_counts[key] += 1
        else:
            prod_counts[key] += 1
            scenarios.setdefault(key, Counter())[scenario] += 1
        groups.setdefault(key, row)

    def sort_key(item):
        key, _ = item
        return (-prod_counts[key], -warm_counts[key], key)

    if not prod_counts:
        raise SystemExit("no captured calls match a measured request window")

    workloads = []
    scenario_calls = {}
    for ordinal, (key, row) in enumerate(sorted(groups.items(), key=sort_key), 1):
        is_prod = prod_counts[key] > 0
        top_scenario = (
            scenarios[key].most_common(1)[0][0] if is_prod else "warmup_only"
        )
        workload = agg.compact_workload(row, top_scenario, ordinal)
        workload["production"] = is_prod
        workload["observed_calls"] = prod_counts[key]
        workload["warmup_calls"] = warm_counts[key]
        workloads.append(workload)
        scenario_calls[workload["id"]] = dict(scenarios.get(key, {}))

    shape_doc = {
        "model": model,
        "task": task,
        "source": "fresh_sglang_kernel_api_capture",
        "platform": "metax",
        "capture_note": capture_note,
        "function": function,
        "total_calls": len(rows),
        "production_calls": sum(prod_counts.values()),
        "warmup_only_calls": sum(warm_counts.values()),
        "marker_count": len(markers),
        "markers": markers,
        "workload_count": len(workloads),
        "production_workload_count": sum(1 for w in workloads if w["production"]),
        "request_scenario_calls": scenario_calls,
        "workloads": workloads,
    }
    return workloads, shape_doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--function", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--capture-note", default="")
    parser.add_argument("--markers", type=Path, required=True,
                        help="JSONL time-window markers; calls outside every window are warmup")
    parser.add_argument("--regime-map", type=Path,
                        help="optional JSON object mapping production workload IDs to task-defined groups")
    parser.add_argument("--check", action="store_true",
                        help="re-derive from the same records+markers and compare with the "
                             "frozen workloads.json; exit 1 on drift. Proves the row set "
                             "was not edited during tuning.")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    task_dir = repo_root / "llm" / args.task
    if not task_dir.is_dir():
        raise SystemExit(f"task dir does not exist: {task_dir}")

    workloads, shape_doc = build(
        args.records, repo_root, args.task, args.function,
        args.model, args.capture_note, args.markers,
    )
    if args.regime_map:
        groups = json.loads(args.regime_map.read_text(encoding="utf-8"))
        expected = {row["id"] for row in workloads if row["production"]}
        if not isinstance(groups, dict) or set(groups) != expected:
            raise SystemExit("--regime-map must cover exactly the production workload IDs")
        for row in workloads:
            if row["production"]:
                group = groups[row["id"]]
                if not isinstance(group, str) or not group.strip():
                    raise SystemExit(f"missing group for {row['id']}")
                row["regime"] = group

    bench = task_dir / "bench"
    docs = task_dir / "docs"

    if args.check:
        frozen_path = bench / "workloads.json"
        if not frozen_path.exists():
            raise SystemExit(f"--check: no frozen workloads at {frozen_path}")
        frozen = json.loads(frozen_path.read_text())
        if frozen == workloads:
            print(f"{args.task}: FREEZE OK ({len(workloads)} rows re-derived identically)")
            return
        detail = "row count differs"
        if len(frozen) == len(workloads):
            for i, (a, b) in enumerate(zip(frozen, workloads)):
                if a != b:
                    keys = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
                    detail = f"row {i} ({a.get('id')}) differs in {keys}"
                    break
        raise SystemExit(f"--check: WORKLOAD DRIFT: {detail}")
    bench.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    (bench / "workloads.json").write_text(
        json.dumps(workloads, indent=2) + "\n", encoding="utf-8"
    )
    (docs / "captured_kernel_api_shapes.json").write_text(
        json.dumps(shape_doc, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{args.task}: {shape_doc['total_calls']} calls -> {len(workloads)} rows "
          f"({shape_doc['production_workload_count']} production, "
          f"{shape_doc['warmup_only_calls']} warmup-only calls)")
    for workload in workloads:
        tag = "prod" if workload["production"] else "warm"
        print(f"  {tag} {workload['observed_calls']:6d}/{workload['warmup_calls']:<6d} {workload['id']}")


if __name__ == "__main__":
    main()
