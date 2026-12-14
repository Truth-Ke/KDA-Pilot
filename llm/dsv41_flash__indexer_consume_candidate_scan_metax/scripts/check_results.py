#!/usr/bin/env python3
"""Lint benchmark result JSONL for status, provenance, and event discipline.

Rules:

  * every record carries ``measurement_status``, ``gate_status``, task, host,
    command, and versions;
  * the event must agree with the status: ``dry_run`` is ``cpu_only``,
    ``blocked`` is ``blocked``, and provenance/result/summary/aggregate are
    ``gpu_measured``;
  * ``blocked`` records name their ``missing_item`` and carry no timing;
  * ``cpu_only`` records carry hashes and no timing or speedup field;
  * ``gpu_measured`` records carry the physical GPU id, PCI bus id, UUID, an
    arch label, and an evidence class;
  * a C500 measurement must be labelled ``non_deploy`` -- C500 is the test
    host, never the C550 deployment target;
  * event-specific payloads: provenance has idle-before but no timing; result
    rows carry an id and a workload status (PASSED rows carry both sides and a
    positive speedup, fallback rows are not headline); summary has both idle
    states plus pass/total counts; aggregate has chunks, event/wall speedups,
    a target, and a consistent ``meets_target``.

``--self-test`` mutates a valid record and requires every mutation to be
rejected.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

COMMON_REQUIRED = (
    "measurement_status",
    "gate_status",
    "task",
    "host",
    "command",
    "versions",
)
VALID_STATUS = {"cpu_only", "blocked", "gpu_measured"}
VALID_GATE = {"PASS", "PARTIAL", "BLOCKED", "NO-GO", "NO-CANDIDATE"}
VALID_EVENT = {"dry_run", "blocked", "provenance", "result", "summary", "aggregate"}
EVENT_STATUS = {
    "dry_run": "cpu_only",
    "blocked": "blocked",
    "provenance": "gpu_measured",
    "result": "gpu_measured",
    "summary": "gpu_measured",
    "aggregate": "gpu_measured",
}
VALID_EVIDENCE = {"deploy", "non_deploy", "unknown"}
VALID_ARCH = {"C500", "C550", "unknown"}
WORKLOAD_STATUS = {"PASSED", "INCORRECT", "ERROR", "TIMEOUT"}
VERSION_KEYS = (
    "python",
    "torch",
    "torch_cuda",
    "triton",
    "deep_gemm",
    "maca",
    "task_code_sha256",
)
TIMING_KEYS = {
    "speedup",
    "S_operator",
    "baseline",
    "candidate",
    "event_us",
    "wall_us",
    "latency_us",
    "median_us",
    "mean_us",
    "p10_us",
    "p90_us",
    "geomean_speedup",
}
PCI_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]$")
UUID_RE = re.compile(r"^GPU-[0-9a-fA-F-]+$")
BENCH_WORKLOADS = Path(__file__).resolve().parent.parent / "bench" / "workloads.json"


def _frozen_single_call_ids() -> frozenset[str]:
    try:
        rows = json.loads(BENCH_WORKLOADS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()
    return frozenset(
        str(row["id"])
        for row in rows
        if isinstance(row, dict)
        and row.get("id")
        and row.get("function") != "consume_aggregate"
    )


FROZEN_SINGLE_CALL_IDS = _frozen_single_call_ids()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timing_fields(record: dict) -> list[str]:
    found = []
    for key in record:
        lower = key.lower()
        if key in TIMING_KEYS or "speedup" in lower or lower.endswith("_us"):
            found.append(key)
    return found


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _lint_measured_identity(record: dict) -> list[str]:
    problems = []
    physical = record.get("physical_gpu_id")
    if isinstance(physical, bool) or not isinstance(physical, (int, str)):
        problems.append("gpu_measured needs a physical_gpu_id")
    elif str(physical).strip() == "":
        problems.append("physical_gpu_id is empty")
    pci = record.get("pci_bus_id")
    if not isinstance(pci, str) or not PCI_RE.match(pci):
        problems.append("gpu_measured needs a valid pci_bus_id")
    uuid = record.get("gpu_uuid")
    if not isinstance(uuid, str) or not UUID_RE.match(uuid):
        problems.append("gpu_measured needs a valid gpu_uuid")
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        problems.append("gpu_measured needs a run_id")
    code_sha = record.get("task_code_sha256")
    if not isinstance(code_sha, str) or not re.match(r"^[0-9a-f]{64}$", code_sha):
        problems.append("gpu_measured needs a task_code_sha256")
    versions = record.get("versions")
    if isinstance(versions, dict):
        missing = [key for key in VERSION_KEYS if key not in versions]
        if missing:
            problems.append(f"measured versions missing {missing}")
    arch = record.get("gpu_arch")
    if arch not in VALID_ARCH:
        problems.append(f"invalid gpu_arch {arch!r}")
    evidence = record.get("evidence_class")
    if evidence not in VALID_EVIDENCE:
        problems.append(f"invalid evidence_class {evidence!r}")
    if arch == "C500" and evidence != "non_deploy":
        problems.append(
            "C500 evidence must be labelled non_deploy "
            f"(got {evidence!r}); it is not the C550 deployment target"
        )
    if evidence in {"non_deploy", "unknown"} and record.get("gate_status") == "PASS":
        problems.append(
            "non-deploy evidence cannot claim gate_status PASS; "
            "use PARTIAL and label the host"
        )
    if arch == "unknown" and record.get("gate_status") == "PASS":
        problems.append("unknown gpu_arch cannot claim gate_status PASS")
    return problems


def _lint_provenance(record: dict) -> list[str]:
    problems = []
    if not record.get("idle_before"):
        problems.append("provenance missing idle_before")
    for key in _timing_fields(record):
        problems.append(f"provenance carries timing/speedup field {key!r}")
    return problems


def _lint_result(record: dict) -> list[str]:
    problems = []
    if not record.get("idle_before"):
        problems.append("result record missing idle_before")
    workload_id = record.get("id")
    if not isinstance(workload_id, str) or not workload_id.strip():
        problems.append("result record needs an id")
    status = record.get("status")
    if status not in WORKLOAD_STATUS:
        problems.append(f"invalid workload status {status!r}")
    headline = record.get("headline")
    fallback = record.get("fallback")
    if not isinstance(headline, bool):
        problems.append("result record needs a boolean headline")
    if not isinstance(fallback, bool):
        problems.append("result record needs a boolean fallback")
    if fallback is True and headline is True:
        problems.append("fallback row must not be headline")
    dispatch_path = record.get("candidate_dispatch_path")
    if dispatch_path is not None:
        if dispatch_path not in {
            "candidate",
            "fallback_dispatch",
            "fallback_ineligible",
            "fallback_plan",
            "unknown",
        }:
            problems.append(f"invalid candidate_dispatch_path {dispatch_path!r}")
        hard = record.get("candidate_hard_eligible")
        if dispatch_path == "candidate" and hard is False:
            problems.append("candidate dispatch path requires hard eligibility")
        if dispatch_path == "fallback_ineligible" and hard is True:
            problems.append("fallback_ineligible path requires hard ineligibility")
    if status == "PASSED":
        for key in ("baseline", "candidate", "baseline_wall", "candidate_wall"):
            value = record.get(key)
            if not isinstance(value, dict) or not _is_number(
                value.get("median_us")
            ):
                problems.append(f"PASSED result needs {key}.median_us")
        speedup = record.get("speedup")
        if not _is_number(speedup) or speedup <= 0:
            problems.append("PASSED result needs a finite positive speedup")
        wall_speedup = record.get("wall_speedup")
        if not _is_number(wall_speedup) or wall_speedup <= 0:
            problems.append(
                "PASSED result needs a finite positive wall_speedup"
            )
        schedule = record.get("schedule_median_us")
        effective = record.get("candidate_effective_median_us")
        effective_wall = record.get("candidate_effective_wall_us")
        fill_us = record.get("candidate_fill_us")
        if fill_us is not None:
            if not _is_number(fill_us) or fill_us < 0:
                problems.append(
                    "PASSED result needs a finite non-negative candidate_fill_us"
                )
            elif fallback is True and fill_us != 0:
                problems.append(
                    "fallback result must not charge a candidate fill cost"
                )
        if (
            schedule is not None
            or effective is not None
            or effective_wall is not None
        ):
            if not _is_number(schedule) or schedule < 0:
                problems.append(
                    "PASSED result needs a finite non-negative schedule_median_us"
                )
            if not _is_number(effective) or effective <= 0:
                problems.append(
                    "PASSED result needs a positive candidate_effective_median_us"
                )
            if not _is_number(effective_wall) or effective_wall <= 0:
                problems.append(
                    "PASSED result needs a positive candidate_effective_wall_us"
                )
            if _is_number(schedule) and _is_number(effective):
                candidate_stats = record.get("candidate")
                baseline_stats = record.get("baseline")
                kernel = (
                    candidate_stats.get("median_us")
                    if isinstance(candidate_stats, dict)
                    else None
                )
                baseline = (
                    baseline_stats.get("median_us")
                    if isinstance(baseline_stats, dict)
                    else None
                )
                if _is_number(kernel):
                    expected_effective = kernel + schedule
                    if abs(effective - expected_effective) > max(
                        1e-6, 1e-6 * abs(expected_effective)
                    ):
                        problems.append(
                            "candidate_effective_median_us != candidate.median_us "
                            "+ schedule_median_us"
                        )
                if _is_number(baseline) and _is_number(speedup):
                    expected_speedup = baseline / effective
                    if abs(speedup - expected_speedup) > max(
                        1e-6, 1e-6 * abs(expected_speedup)
                    ):
                        problems.append(
                            "PASSED result speedup != baseline.median_us / "
                            "candidate_effective_median_us"
                        )
            if _is_number(schedule) and _is_number(effective_wall):
                wall_candidate = record.get("candidate_wall")
                wall_baseline = record.get("baseline_wall")
                wall_kernel = (
                    wall_candidate.get("median_us")
                    if isinstance(wall_candidate, dict)
                    else None
                )
                wall_base = (
                    wall_baseline.get("median_us")
                    if isinstance(wall_baseline, dict)
                    else None
                )
                if _is_number(wall_kernel):
                    expected_wall = wall_kernel + schedule
                    if abs(effective_wall - expected_wall) > max(
                        1e-6, 1e-6 * abs(expected_wall)
                    ):
                        problems.append(
                            "candidate_effective_wall_us != "
                            "candidate_wall.median_us + schedule_median_us"
                        )
                if _is_number(wall_base) and _is_number(wall_speedup):
                    expected_wall_speedup = wall_base / effective_wall
                    if abs(wall_speedup - expected_wall_speedup) > max(
                        1e-6, 1e-6 * abs(expected_wall_speedup)
                    ):
                        problems.append(
                            "PASSED result wall_speedup != "
                            "baseline_wall.median_us / "
                            "candidate_effective_wall_us"
                        )
            if fallback is True and _is_number(schedule) and schedule != 0:
                problems.append(
                    "fallback result must not charge a candidate schedule cost"
                )
        if fallback is False:
            correctness = record.get("correctness")
            if (
                not isinstance(correctness, dict)
                or correctness.get("ok") is not True
            ):
                problems.append(
                    "eligible PASSED result needs correctness.ok = true"
                )
    return problems


def _lint_summary(record: dict) -> list[str]:
    problems = []
    if not record.get("idle_before"):
        problems.append("summary missing idle_before")
    if not record.get("idle_after"):
        problems.append("summary missing idle_after")
    headline = record.get("headline")
    if not isinstance(headline, dict):
        problems.append("summary needs a headline object")
    passed = record.get("passed")
    total = record.get("total")
    if not (
        isinstance(passed, int)
        and not isinstance(passed, bool)
        and isinstance(total, int)
        and not isinstance(total, bool)
        and 0 <= passed <= total
    ):
        problems.append("summary needs 0 <= passed <= total integers")
    if record.get("gate_status") == "PASS":
        if record.get("skipped_composite"):
            problems.append(
                "summary PASS cannot skip the composite aggregate workload"
            )
        if (
            isinstance(passed, int)
            and isinstance(total, int)
            and passed != total
        ):
            problems.append("summary PASS requires passed == total")
        eligible = record.get("eligible_passed")
        if not isinstance(eligible, int) or isinstance(eligible, bool) or eligible < 1:
            problems.append(
                "summary PASS needs at least one eligible/headline passed row"
            )
        workload_count = record.get("workload_count")
        workloads_total = record.get("workloads_total")
        if not isinstance(workload_count, int) or isinstance(workload_count, bool):
            problems.append("summary PASS needs an integer workload_count")
        if not isinstance(workloads_total, int) or isinstance(workloads_total, bool):
            problems.append("summary PASS needs an integer workloads_total")
        elif isinstance(workload_count, int) and workload_count != workloads_total:
            problems.append(
                "summary PASS must cover the whole workload file "
                "(workload_count == workloads_total)"
            )
        if isinstance(total, int) and isinstance(workload_count, int) and total != workload_count:
            problems.append(
                "summary PASS must cover exactly workload_count workloads"
            )
        selected = record.get("selected_workload_ids")
        if not isinstance(selected, (list, tuple)):
            problems.append("summary PASS needs selected_workload_ids")
        elif {str(value) for value in selected} != FROZEN_SINGLE_CALL_IDS:
            problems.append(
                "summary PASS must select exactly the frozen non-composite ids"
            )
        headline = record.get("headline")
        if isinstance(headline, dict):
            count = headline.get("headline_workloads")
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                problems.append(
                    "summary PASS needs at least one headline workload"
                )
            geomean = headline.get("geomean_speedup")
            if (
                not isinstance(geomean, (int, float))
                or isinstance(geomean, bool)
                or not math.isfinite(geomean)
                or geomean <= 0
            ):
                problems.append(
                    "summary PASS needs a positive finite headline geomean"
                )
        sha = record.get("workloads_sha256")
        if not isinstance(sha, str) or not re.match(r"^[0-9a-f]{64}$", sha):
            problems.append("summary PASS needs a workloads_sha256")
        else:
            workloads_path = record.get("workloads_path")
            if not isinstance(workloads_path, str) or not workloads_path:
                problems.append(
                    "summary PASS needs a readable workloads_path"
                )
            else:
                path = Path(workloads_path)
                if not path.is_file():
                    problems.append(
                        "summary PASS workloads_path is not readable"
                    )
                elif _file_sha256(path) != sha:
                    problems.append(
                        "summary PASS workloads_sha256 does not match the file"
                    )
    return problems


VALID_DISPATCH_PATHS = {
    "candidate",
    "fallback_dispatch",
    "fallback_ineligible",
    "fallback_plan",
}


def _lint_dispatch_table(table) -> list[str]:
    problems = []
    if not isinstance(table, list) or not table:
        return ["cpu_only record needs a non-empty dispatch_table list"]
    for row in table:
        if not isinstance(row, dict):
            problems.append("dispatch_table row is not an object")
            continue
        label = row.get("id", "?")
        for key in (
            "id",
            "candidate",
            "fallback",
            "hard_eligible",
            "path",
            "lc_max",
            "n_blocks",
            "min_lc",
        ):
            if key not in row:
                problems.append(f"dispatch_table {label}: missing {key}")
        path = row.get("path")
        if path not in VALID_DISPATCH_PATHS:
            problems.append(f"dispatch_table {label}: invalid path {path!r}")
        candidate = row.get("candidate")
        fallback = row.get("fallback")
        hard = row.get("hard_eligible")
        lc_max = row.get("lc_max")
        min_lc = row.get("min_lc")
        if not isinstance(candidate, bool):
            problems.append(f"dispatch_table {label}: candidate is not bool")
        if not isinstance(fallback, bool):
            problems.append(f"dispatch_table {label}: fallback is not bool")
        elif isinstance(candidate, bool) and fallback is not (not candidate):
            problems.append(
                f"dispatch_table {label}: fallback is not the inverse of candidate"
            )
        if not isinstance(hard, bool):
            problems.append(f"dispatch_table {label}: hard_eligible is not bool")
        for key, value in (("lc_max", lc_max), ("min_lc", min_lc), ("n_blocks", row.get("n_blocks"))):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                problems.append(
                    f"dispatch_table {label}: {key} must be a non-negative int"
                )
        if not isinstance(lc_max, int) or not isinstance(min_lc, int):
            continue
        if path == "candidate":
            if not (hard is True and candidate is True and lc_max >= min_lc):
                problems.append(
                    f"dispatch_table {label}: candidate needs hard_eligible, "
                    "candidate=true, and lc_max >= min_lc"
                )
        elif path == "fallback_dispatch":
            if not (hard is True and candidate is False and lc_max < min_lc):
                problems.append(
                    f"dispatch_table {label}: fallback_dispatch needs hard_eligible, "
                    "candidate=false, and lc_max < min_lc"
                )
        elif path == "fallback_ineligible":
            if not (hard is False and candidate is False):
                problems.append(
                    f"dispatch_table {label}: fallback_ineligible needs "
                    "hard_eligible=false and candidate=false"
                )
        elif path == "fallback_plan":
            if not (hard is True and candidate is False and lc_max >= min_lc):
                problems.append(
                    f"dispatch_table {label}: fallback_plan needs hard_eligible, "
                    "candidate=false, and lc_max >= min_lc"
                )
    return problems


def _lint_aggregate(record: dict) -> list[str]:
    problems = []
    if not record.get("idle_before"):
        problems.append("aggregate missing idle_before")
    if not record.get("idle_after"):
        problems.append("aggregate missing idle_after")
    chunks = record.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        problems.append("aggregate needs a non-empty chunks list")
    else:
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                problems.append(f"aggregate chunk[{index}] is not an object")
                continue
            if chunk.get("status") != "PASSED":
                problems.append(f"aggregate chunk[{index}] is not PASSED")
            if not isinstance(chunk.get("rows"), int):
                problems.append(f"aggregate chunk[{index}] needs integer rows")
    if isinstance(chunks, list) and any(
        isinstance(chunk, dict) and chunk.get("candidate_schedule") == "window"
        for chunk in chunks
    ):
        work_model = record.get("work_model")
        window = (
            work_model.get("window_traffic")
            if isinstance(work_model, dict)
            else None
        )
        if not isinstance(window, dict):
            problems.append(
                "aggregate with window chunks needs work_model.window_traffic"
            )
        else:
            for key in (
                "q_logical_bytes_total",
                "q_hbm_modeled_bytes",
                "k_unique_bytes",
                "k_hbm_modeled_bytes",
                "permute_bytes_total",
                "sorted_store_bytes_total",
            ):
                value = window.get(key)
                if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                    problems.append(
                        f"window_traffic needs a positive integer {key}"
                    )
            for key in ("k_window_bytes", "bucket_k_bytes", "bn_k_bytes"):
                value = window.get(key)
                if not isinstance(value, list) or not value:
                    problems.append(f"window_traffic needs a non-empty {key} list")
    plan = record.get("plan")
    if not isinstance(plan, dict):
        problems.append("aggregate needs a plan object")
    elif isinstance(chunks, list) and chunks:
        chunk_count = plan.get("chunk_count")
        if not isinstance(chunk_count, int) or isinstance(chunk_count, bool):
            problems.append("aggregate plan needs an integer chunk_count")
        elif chunk_count != len(chunks):
            problems.append(
                "aggregate plan.chunk_count does not match the chunk list"
            )
        total_rows = plan.get("total_rows")
        rows_sum = sum(
            chunk.get("rows")
            for chunk in chunks
            if isinstance(chunk, dict) and isinstance(chunk.get("rows"), int)
        )
        if not isinstance(total_rows, int) or isinstance(total_rows, bool):
            problems.append("aggregate plan needs an integer total_rows")
        elif total_rows != rows_sum:
            problems.append(
                "aggregate plan.total_rows does not match the chunk rows"
            )
        geometry = chunk_count == 16 and total_rows == 131072
        production = plan.get("production")
        if not isinstance(production, bool):
            problems.append("aggregate plan needs a boolean production")
        elif geometry and production is not True:
            problems.append("16-chunk/131,072-row plan must set production=true")
        elif production is True and not geometry:
            problems.append(
                "production plan must have 16 chunks and cover 131,072 rows"
            )
        hard_gate_plan = plan.get("hard_gate_plan")
        if not isinstance(hard_gate_plan, bool):
            problems.append("aggregate plan needs a boolean hard_gate_plan")
        work_model = record.get("work_model")
        if not isinstance(work_model, dict):
            problems.append("aggregate needs a work_model object")
            work_model = {}
        if geometry:
            eligible_chunks = plan.get("eligible_chunks")
            eligible_rows = plan.get("eligible_rows")
            if (
                not isinstance(eligible_chunks, int)
                or isinstance(eligible_chunks, bool)
                or not 0 <= eligible_chunks <= chunk_count
            ):
                problems.append("plan needs integer eligible_chunks")
            if (
                not isinstance(eligible_rows, int)
                or isinstance(eligible_rows, bool)
                or not 0 <= eligible_rows <= total_rows
            ):
                problems.append("plan needs integer eligible_rows")
            for source, name in ((plan, "plan"), (work_model, "work_model")):
                if source.get("eligible_chunks") != eligible_chunks:
                    problems.append(
                        f"{name}.eligible_chunks does not match plan"
                    )
                if source.get("eligible_rows") != eligible_rows:
                    problems.append(
                        f"{name}.eligible_rows does not match plan"
                    )
            chunk_eligible = sum(
                1
                for chunk in chunks
                if isinstance(chunk, dict) and chunk.get("eligible") is True
            )
            if chunk_eligible != eligible_chunks:
                problems.append(
                    "plan.eligible_chunks does not match chunk flags"
                )
            if (
                hard_gate_plan is True
                and (eligible_chunks, eligible_rows) != (13, 105_968)
            ):
                problems.append(
                    "hard_gate_plan requires 13 eligible chunks / 105,968 rows"
                )
            if (
                hard_gate_plan is False
                and (eligible_chunks, eligible_rows) == (13, 105_968)
            ):
                problems.append(
                    "hard_gate_plan=false contradicts 13 eligible chunks / "
                    "105,968 rows"
                )
        dispatch_min_lc = plan.get("dispatch_min_lc")
        if (
            not isinstance(dispatch_min_lc, int)
            or isinstance(dispatch_min_lc, bool)
            or dispatch_min_lc < 0
        ):
            problems.append("aggregate plan needs a non-negative dispatch_min_lc")
        else:
            for chunk in chunks:
                if not isinstance(chunk, dict):
                    continue
                label = chunk.get("id", "?")
                hard = chunk.get("candidate_hard_eligible")
                eligible = chunk.get("eligible")
                path = chunk.get("candidate_dispatch_path")
                lc_max = chunk.get("lc_max", chunk.get("end"))
                chunk_min_lc = chunk.get("candidate_dispatch_min_lc")
                if not isinstance(hard, bool):
                    problems.append(
                        f"chunk {label}: candidate_hard_eligible is not bool"
                    )
                if not isinstance(eligible, bool):
                    problems.append(f"chunk {label}: eligible is not bool")
                if path not in VALID_DISPATCH_PATHS:
                    problems.append(
                        f"chunk {label}: invalid candidate_dispatch_path {path!r}"
                    )
                if (
                    not isinstance(lc_max, int)
                    or isinstance(lc_max, bool)
                    or lc_max < 0
                ):
                    problems.append(f"chunk {label}: lc_max is not a non-negative int")
                if chunk_min_lc != dispatch_min_lc:
                    problems.append(
                        f"chunk {label}: candidate_dispatch_min_lc "
                        f"{chunk_min_lc!r} != plan {dispatch_min_lc!r}"
                    )
                if (
                    eligible is True and path != "candidate"
                ) or (
                    path == "candidate" and eligible is not True
                ):
                    problems.append(
                        f"chunk {label}: eligible and candidate path disagree"
                    )
                if path == "candidate" and hard is not True:
                    problems.append(
                        f"chunk {label}: candidate path requires hard_eligible"
                    )
                if path == "fallback_dispatch" and (
                    hard is not True
                    or eligible is not False
                    or not isinstance(lc_max, int)
                    or lc_max >= dispatch_min_lc
                ):
                    problems.append(
                        f"chunk {label}: fallback_dispatch needs hard_eligible, "
                        "eligible=false, and lc_max < dispatch_min_lc"
                    )
                if path == "fallback_ineligible" and (
                    hard is not False or eligible is not False
                ):
                    problems.append(
                        f"chunk {label}: fallback_ineligible needs "
                        "hard_eligible=false and eligible=false"
                    )
                if path == "fallback_plan" and (
                    hard is not True
                    or eligible is not False
                    or not isinstance(lc_max, int)
                    or lc_max < dispatch_min_lc
                ):
                    problems.append(
                        f"chunk {label}: fallback_plan needs hard_eligible, "
                        "eligible=false, and lc_max >= dispatch_min_lc"
                    )
        if (
            record.get("gate_status") == "PASS"
            and plan.get("production") is not True
        ):
            problems.append(
                "aggregate PASS requires a production plan"
            )
    meets = record.get("meets_target")
    gate = record.get("gate_status")
    if gate == "PASS" and meets is not True:
        problems.append("aggregate PASS requires meets_target = true")
    if gate == "NO-GO" and meets is not False:
        problems.append("aggregate NO-GO requires meets_target = false")
    deployed = record.get("evidence_class") == "deploy"
    production = isinstance(plan, dict) and plan.get("production") is True
    if deployed and production:
        expected = "PASS" if meets is True else "NO-GO"
        if gate != expected:
            problems.append(
                "deploy production aggregate gate must match meets_target"
            )
    elif gate in {"PASS", "NO-GO"}:
        problems.append(
            "non-deploy or non-production aggregate must be PARTIAL"
        )
    event = record.get("aggregate_speedup_event")
    wall = record.get("aggregate_speedup_wall")
    target = record.get("target")
    if not _is_number(event) or event <= 0:
        problems.append("aggregate needs a finite positive event speedup")
    if not _is_number(wall) or wall < 0:
        problems.append("aggregate needs a finite non-negative wall speedup")
    if not _is_number(target) or target <= 0:
        problems.append("aggregate needs a finite positive target")
    if not isinstance(meets, bool):
        problems.append("aggregate needs a boolean meets_target")
    elif _is_number(wall) and _is_number(target) and meets != (wall >= target):
        problems.append(
            "aggregate meets_target does not match wall speedup vs target "
            "(wall is the judging metric)"
        )
    return problems


EVENT_LINTERS = {
    "provenance": _lint_provenance,
    "result": _lint_result,
    "summary": _lint_summary,
    "aggregate": _lint_aggregate,
}


def lint_record(record: dict) -> list[str]:
    problems = []
    for key in COMMON_REQUIRED:
        value = record.get(key)
        if value in (None, "", {}):
            problems.append(f"missing {key}")
    event = record.get("event")
    if event not in VALID_EVENT:
        problems.append(f"invalid event {event!r}")
    status = record.get("measurement_status")
    if status not in VALID_STATUS:
        problems.append(f"invalid measurement_status {status!r}")
    elif event in EVENT_STATUS and EVENT_STATUS[event] != status:
        problems.append(
            f"event {event!r} must carry measurement_status "
            f"{EVENT_STATUS[event]!r}, got {status!r}"
        )
    if record.get("gate_status") not in VALID_GATE:
        problems.append(f"invalid gate_status {record.get('gate_status')!r}")
    versions = record.get("versions")
    if versions is not None and not isinstance(versions, dict):
        problems.append("versions must be an object")

    if status == "blocked":
        if not record.get("event") == "blocked":
            problems.append("blocked status must use event 'blocked'")
        if not record.get("missing_item"):
            problems.append("blocked record must name missing_item")
        for key in _timing_fields(record):
            problems.append(f"blocked record carries timing/speedup field {key!r}")
    elif status == "cpu_only":
        if not record.get("event") == "dry_run":
            problems.append("cpu_only status must use event 'dry_run'")
        if not (record.get("workloads_sha256") or record.get("artifact_hashes")):
            problems.append("cpu_only record must carry workload or artifact hashes")
        for key in _timing_fields(record):
            problems.append(f"cpu_only record carries timing/speedup field {key!r}")
        problems.extend(_lint_dispatch_table(record.get("dispatch_table")))
    elif status == "gpu_measured":
        problems.extend(_lint_measured_identity(record))
        if event in EVENT_LINTERS:
            problems.extend(EVENT_LINTERS[event](record))
    return problems


def lint_file(path: Path) -> list[tuple[int, str]]:
    problems = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append((line_number, f"invalid JSON: {exc}"))
                continue
            if not isinstance(record, dict):
                problems.append((line_number, "record is not an object"))
                continue
            for problem in lint_record(record):
                problems.append((line_number, problem))
    return problems


def _valid_versions() -> dict:
    return {
        "python": "3.12.3",
        "torch": "2.10.0+metax3.10.1.3",
        "torch_cuda": "12.8",
        "triton": "3.4.0",
        "deep_gemm": "0.1.0",
        "maca": "MACA 3.10.1.11",
        "task_code_sha256": "d" * 64,
    }


def _valid_dry_run() -> dict:
    return {
        "event": "dry_run",
        "measurement_status": "cpu_only",
        "gate_status": "BLOCKED",
        "missing_item": "coordinator GPU slot",
        "task": "dsv41_flash__indexer_consume_candidate_scan_metax",
        "host": "host-a",
        "command": "python3 bench/benchmark.py --dry-run",
        "versions": {"python": "3.12.3", "torch": "not_imported_preflight"},
        "workloads_sha256": "a" * 64,
        "artifact_hashes": {"bench/correctness.py": "b" * 64},
        "dispatch_table": [
            {
                "id": "row",
                "candidate": True,
                "fallback": False,
                "hard_eligible": True,
                "path": "candidate",
                "aggregate": False,
                "lc_max": 131072,
                "n_blocks": 16384,
                "min_lc": 70000,
            }
        ],
    }


def _identity() -> dict:
    return {
        "run_id": "ab" * 16,
        "task_code_sha256": "d" * 64,
        "physical_gpu_id": 7,
        "pci_bus_id": "0000:e4:00.0",
        "gpu_uuid": "GPU-47586373-e8d8-6161-b128-fd4d78a86b6b",
        "idle_before": {"compute_processes": []},
        "evidence_class": "deploy",
        "gpu_arch": "C550",
        "settings": {"num_trials": 7},
    }


def _base(event: str, gate: str) -> dict:
    return {
        "event": event,
        "measurement_status": "gpu_measured",
        "gate_status": gate,
        "task": "dsv41_flash__indexer_consume_candidate_scan_metax",
        "host": "host-a",
        "command": "python3 bench/benchmark.py",
        "versions": _valid_versions(),
        **_identity(),
    }


def _valid_provenance() -> dict:
    return _base("provenance", "PARTIAL")


def _valid_gpu() -> dict:
    return {
        **_base("result", "PARTIAL"),
        "id": "tail_lc131k_m1024_b512m",
        "status": "PASSED",
        "headline": True,
        "fallback": False,
        "baseline": {"median_us": 100.0},
        "candidate": {"median_us": 50.0},
        "baseline_wall": {"median_us": 110.0},
        "candidate_wall": {"median_us": 55.0},
        "schedule_median_us": 0.0,
        "candidate_fill_us": 1.0,
        "candidate_effective_median_us": 50.0,
        "candidate_effective_wall_us": 55.0,
        "speedup": 2.0,
        "wall_speedup": 2.0,
        "correctness": {"ok": True, "max_abs": 0.0},
    }


def _valid_summary(workloads_path: Path, workloads_sha256: str) -> dict:
    ids = sorted(FROZEN_SINGLE_CALL_IDS)
    return {
        **_base("summary", "PASS"),
        "idle_after": {"compute_processes": []},
        "headline": {"headline_workloads": 3, "geomean_speedup": 2.0},
        "passed": 12,
        "total": 12,
        "eligible_passed": 12,
        "workload_count": 12,
        "workloads_total": 12,
        "selected_workload_ids": ids,
        "workloads_path": str(workloads_path),
        "workloads_sha256": workloads_sha256,
    }


def _valid_aggregate() -> dict:
    chunks = [
        {
            "chunk_index": index,
            "id": f"c{index}",
            "status": "PASSED",
            "speedup": 2.0,
            "eligible": index >= 3,
            "candidate_hard_eligible": index >= 3,
            "candidate_dispatch_path": (
                "candidate" if index >= 3 else "fallback_ineligible"
            ),
            "candidate_dispatch_min_lc": 0,
            "lc_max": (index + 1) * 8192,
            "rows": 5552 if index == 15 else 8368,
            "run_id": f"{index:02x}" * 16,
        }
        for index in range(16)
    ]
    return {
        **_base("aggregate", "PASS"),
        "idle_after": {"compute_processes": []},
        "chunks": chunks,
        "aggregate_speedup_event": 2.0,
        "aggregate_speedup_wall": 2.1,
        "target": 1.5,
        "meets_target": True,
        "work_model": {
            "chunk_count": 16,
            "eligible_chunks": 13,
            "eligible_rows": 105968,
        },
        "plan": {
            "chunk_count": 16,
            "total_rows": 131072,
            "eligible_chunks": 13,
            "eligible_rows": 105968,
            "production": True,
            "hard_gate_plan": True,
            "dispatch_min_lc": 0,
            "correctness_rows": 256,
            "path": "/tmp/plan.json",
            "sha256": "f" * 64,
        },
    }


def self_test() -> int:
    import tempfile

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

    temp_dir = tempfile.TemporaryDirectory()
    frozen_rows = [
        row
        for row in json.loads(BENCH_WORKLOADS.read_text(encoding="utf-8"))
        if row.get("function") != "consume_aggregate"
    ]
    summary_path = Path(temp_dir.name) / "workloads12.json"
    summary_path.write_text(json.dumps(frozen_rows), encoding="utf-8")
    summary_sha = _file_sha256(summary_path)

    dry = _valid_dry_run()
    provenance = _valid_provenance()
    gpu = _valid_gpu()
    summary = _valid_summary(summary_path, summary_sha)
    aggregate = _valid_aggregate()
    check("valid_dry_run", not lint_record(dry))
    check("valid_provenance", not lint_record(provenance))
    check("valid_gpu_measured", not lint_record(gpu))
    check("valid_summary", not lint_record(summary))
    check("valid_aggregate", not lint_record(aggregate))

    window_aggregate = copy.deepcopy(aggregate)
    window_aggregate["chunks"][0]["candidate_schedule"] = "window"
    window_aggregate["work_model"]["window_traffic"] = {
        "q_logical_bytes_total": 1,
        "q_hbm_modeled_bytes": 1,
        "k_unique_bytes": 1,
        "k_hbm_modeled_bytes": 1,
        "permute_bytes_total": 1,
        "sorted_store_bytes_total": 1,
        "k_window_bytes": [262144],
        "bucket_k_bytes": [262144],
        "bn_k_bytes": [32768],
    }
    check("valid_window_aggregate", not lint_record(window_aggregate))
    missing_window_traffic = copy.deepcopy(window_aggregate)
    missing_window_traffic["work_model"].pop("window_traffic")
    check(
        "window_aggregate_needs_traffic",
        bool(lint_record(missing_window_traffic)),
    )
    missing_bucket = copy.deepcopy(window_aggregate)
    missing_bucket["work_model"]["window_traffic"].pop("bucket_k_bytes")
    check("window_traffic_needs_bucket_bytes", bool(lint_record(missing_bucket)))

    dispatch_aggregate = copy.deepcopy(aggregate)
    dispatch_aggregate["plan"]["hard_gate_plan"] = False
    dispatch_aggregate["plan"]["dispatch_min_lc"] = 70_000
    for index, chunk in enumerate(dispatch_aggregate["chunks"]):
        chunk["candidate_dispatch_min_lc"] = 70_000
        if 3 <= index < 8:
            chunk["eligible"] = False
            chunk["candidate_dispatch_path"] = "fallback_dispatch"
        elif index >= 8:
            chunk["candidate_dispatch_path"] = "candidate"
        else:
            chunk["candidate_dispatch_path"] = "fallback_ineligible"
    for source in (dispatch_aggregate["plan"], dispatch_aggregate["work_model"]):
        source["eligible_chunks"] = 8
        source["eligible_rows"] = 64_128
    check("valid_dispatch_aggregate", not lint_record(dispatch_aggregate))
    dispatch_mismatch = copy.deepcopy(dispatch_aggregate)
    dispatch_mismatch["work_model"]["eligible_chunks"] = 13
    check(
        "dispatch_eligible_chunks_must_match",
        bool(lint_record(dispatch_mismatch)),
    )
    dispatch_plan_mismatch = copy.deepcopy(dispatch_aggregate)
    dispatch_plan_mismatch["plan"]["eligible_chunks"] = 13
    check(
        "dispatch_plan_eligible_chunks_must_match",
        bool(lint_record(dispatch_plan_mismatch)),
    )
    dispatch_path_mismatch = copy.deepcopy(dispatch_aggregate)
    dispatch_path_mismatch["chunks"][8]["candidate_dispatch_path"] = (
        "fallback_ineligible"
    )
    check(
        "dispatch_chunk_path_must_match_hard_eligible",
        bool(lint_record(dispatch_path_mismatch)),
    )

    non_deploy_miss = copy.deepcopy(aggregate)
    non_deploy_miss["evidence_class"] = "non_deploy"
    non_deploy_miss["gpu_arch"] = "C500"
    non_deploy_miss["gate_status"] = "PARTIAL"
    non_deploy_miss["meets_target"] = False
    non_deploy_miss["aggregate_speedup_wall"] = 0.5
    check("valid_non_deploy_miss_partial", not lint_record(non_deploy_miss))

    deploy_miss = copy.deepcopy(aggregate)
    deploy_miss["gate_status"] = "NO-GO"
    deploy_miss["meets_target"] = False
    deploy_miss["aggregate_speedup_wall"] = 0.5
    check("valid_deploy_production_nogo", not lint_record(deploy_miss))

    non_production_miss = copy.deepcopy(aggregate)
    non_production_miss["chunks"] = non_production_miss["chunks"][:2]
    non_production_miss["plan"].update(
        {
            "chunk_count": 2,
            "total_rows": 2 * 8368,
            "eligible_chunks": 0,
            "eligible_rows": 0,
            "production": False,
            "hard_gate_plan": False,
            "dispatch_min_lc": 0,
        }
    )
    non_production_miss["work_model"]["chunk_count"] = 2
    non_production_miss["work_model"]["eligible_chunks"] = 0
    non_production_miss["work_model"]["eligible_rows"] = 0
    non_production_miss["gate_status"] = "PARTIAL"
    non_production_miss["meets_target"] = False
    non_production_miss["aggregate_speedup_wall"] = 0.5
    check("valid_non_production_miss_partial", not lint_record(non_production_miss))

    mutations = []

    def add(name, record, mutate):
        record = copy.deepcopy(record)
        mutate(record)
        mutations.append((name, record))

    add("missing_command", dry, lambda r: r.pop("command"))
    add("missing_host", dry, lambda r: r.pop("host"))
    add("missing_versions", dry, lambda r: r.pop("versions"))
    add(
        "blocked_without_missing_item",
        dry,
        lambda r: (
            r.__setitem__("measurement_status", "blocked"),
            r.__setitem__("event", "blocked"),
            r.pop("missing_item"),
        ),
    )
    add("cpu_only_with_speedup", dry, lambda r: r.__setitem__("speedup", 1.5))
    add("cpu_only_with_latency", dry, lambda r: r.__setitem__("wall_us", 12.0))
    add("bad_status", dry, lambda r: r.__setitem__("measurement_status", "maybe"))
    add("bad_gate", dry, lambda r: r.__setitem__("gate_status", "DONE"))
    add("bad_event", dry, lambda r: r.__setitem__("event", "measurement"))
    add("dry_run_wrong_status", dry, lambda r: r.__setitem__("measurement_status", "gpu_measured"))
    add(
        "dispatch_table_bad_path",
        dry,
        lambda r: r["dispatch_table"][0].__setitem__("path", "fast_path"),
    )
    add(
        "dispatch_table_candidate_not_hard",
        dry,
        lambda r: r["dispatch_table"][0].__setitem__("hard_eligible", False),
    )
    add(
        "dispatch_table_subthreshold_not_fallback",
        dry,
        lambda r: r["dispatch_table"][0].update(
            {
                "candidate": False,
                "fallback": True,
                "path": "fallback_dispatch",
                "lc_max": 70_000,
            }
        ),
    )

    add("provenance_with_speedup", provenance, lambda r: r.__setitem__("speedup", 2.0))
    add("provenance_missing_arch", provenance, lambda r: r.pop("gpu_arch"))
    add("provenance_missing_idle", provenance, lambda r: r.pop("idle_before"))
    add(
        "c500_labelled_deploy",
        provenance,
        lambda r: (r.__setitem__("gpu_arch", "C500"), r.__setitem__("evidence_class", "deploy")),
    )
    add("bad_evidence_class", provenance, lambda r: r.__setitem__("evidence_class", "official"))
    add(
        "c500_non_deploy_gate_pass",
        summary,
        lambda r: (
            r.__setitem__("gpu_arch", "C500"),
            r.__setitem__("evidence_class", "non_deploy"),
        ),
    )

    add("result_missing_id", gpu, lambda r: r.pop("id"))
    add("result_bad_status", gpu, lambda r: r.__setitem__("status", "DONE"))
    add("result_missing_baseline", gpu, lambda r: r.pop("baseline"))
    add("result_zero_speedup", gpu, lambda r: r.__setitem__("speedup", 0.0))
    add("result_fallback_headline", gpu, lambda r: r.__setitem__("fallback", True))
    add("result_missing_pci", gpu, lambda r: r.pop("pci_bus_id"))
    add("result_missing_uuid", gpu, lambda r: r.pop("gpu_uuid"))
    add("result_missing_run_id", gpu, lambda r: r.pop("run_id"))
    add("result_missing_idle", gpu, lambda r: r.pop("idle_before"))
    add(
        "result_eligible_without_correctness",
        gpu,
        lambda r: r.pop("correctness"),
    )
    scheduled_gpu = copy.deepcopy(gpu)
    scheduled_gpu.update(
        schedule_median_us=10.0,
        candidate_effective_median_us=60.0,
        candidate_effective_wall_us=65.0,
        speedup=100.0 / 60.0,
        wall_speedup=110.0 / 65.0,
    )
    check("valid_result_with_schedule", not lint_record(scheduled_gpu))
    fallback_gpu = copy.deepcopy(gpu)
    fallback_gpu.update(
        fallback=True,
        headline=False,
        candidate={"median_us": 100.0},
        candidate_wall={"median_us": 110.0},
        candidate_fill_us=0.0,
        candidate_effective_median_us=100.0,
        candidate_effective_wall_us=110.0,
        speedup=1.0,
        wall_speedup=1.0,
    )
    check("valid_fallback_result", not lint_record(fallback_gpu))
    add(
        "result_schedule_negative",
        gpu,
        lambda r: r.update(
            schedule_median_us=-1.0,
            candidate_effective_median_us=49.0,
        ),
    )
    add(
        "result_effective_mismatch",
        gpu,
        lambda r: r.update(
            schedule_median_us=10.0,
            candidate_effective_median_us=50.0,
        ),
    )
    add(
        "result_speedup_mismatch_with_schedule",
        gpu,
        lambda r: r.update(
            schedule_median_us=10.0,
            candidate_effective_median_us=60.0,
            speedup=2.0,
        ),
    )
    add(
        "result_fallback_schedule_nonzero",
        fallback_gpu,
        lambda r: r.update(
            schedule_median_us=5.0,
            candidate_effective_median_us=105.0,
            speedup=100.0 / 105.0,
        ),
    )
    add(
        "result_missing_wall_stats",
        gpu,
        lambda r: r.pop("candidate_wall"),
    )
    add(
        "result_wall_speedup_mismatch",
        gpu,
        lambda r: r.update(wall_speedup=2.2),
    )
    add(
        "result_effective_wall_mismatch",
        gpu,
        lambda r: r.update(candidate_effective_wall_us=50.0),
    )

    add("summary_missing_idle_after", summary, lambda r: r.pop("idle_after"))
    add("summary_bad_counts", summary, lambda r: r.__setitem__("passed", 3))
    add("summary_missing_headline", summary, lambda r: r.pop("headline"))
    add(
        "summary_fallback_only_pass",
        summary,
        lambda r: r.__setitem__("eligible_passed", 0),
    )
    add(
        "summary_zero_passed_pass",
        summary,
        lambda r: r.__setitem__("passed", 0),
    )
    add(
        "summary_missing_workload_count",
        summary,
        lambda r: r.pop("workload_count"),
    )
    add(
        "summary_short_coverage",
        summary,
        lambda r: r.__setitem__("total", 2),
    )
    add(
        "summary_missing_workload_sha",
        summary,
        lambda r: r.pop("workloads_sha256"),
    )
    add(
        "deploy_unknown_arch_pass",
        summary,
        lambda r: r.__setitem__("gpu_arch", "unknown"),
    )
    add(
        "summary_skipped_composite_pass",
        summary,
        lambda r: r.__setitem__("skipped_composite", ["chunk_aggregate_8k"]),
    )
    add(
        "summary_eligible_only_subset_pass",
        summary,
        lambda r: (
            r.__setitem__("selected_workload_ids", ["edge_partial_newest_block"]),
            r.__setitem__("workload_count", 1),
            r.__setitem__("workloads_total", 1),
            r.__setitem__("total", 1),
            r.__setitem__("passed", 1),
            r.__setitem__("eligible_passed", 1),
            r.__setitem__("headline", {"headline_workloads": 1, "geomean_speedup": 2.0}),
        ),
    )
    add(
        "summary_zero_headline_pass",
        summary,
        lambda r: r.__setitem__(
            "headline", {"headline_workloads": 0, "geomean_speedup": None}
        ),
    )
    add(
        "summary_missing_workloads_total",
        summary,
        lambda r: r.pop("workloads_total"),
    )
    add(
        "summary_wrong_selected_ids",
        summary,
        lambda r: r["selected_workload_ids"].__setitem__(
            0, "not_a_frozen_id"
        ),
    )
    add(
        "summary_hash_mismatch",
        summary,
        lambda r: r.__setitem__("workloads_sha256", "f" * 64),
    )
    add(
        "summary_missing_workloads_path",
        summary,
        lambda r: r.pop("workloads_path"),
    )

    add("aggregate_missing_chunks", aggregate, lambda r: r.pop("chunks"))
    add("aggregate_empty_chunks", aggregate, lambda r: r.__setitem__("chunks", []))
    add(
        "aggregate_chunk_not_passed",
        aggregate,
        lambda r: r["chunks"][0].__setitem__("status", "INCORRECT"),
    )
    add("aggregate_missing_idle_after", aggregate, lambda r: r.pop("idle_after"))
    add("aggregate_zero_target", aggregate, lambda r: r.__setitem__("target", 0.0))
    add(
        "aggregate_inconsistent_meets",
        aggregate,
        lambda r: r.__setitem__("meets_target", False),
    )
    add(
        "aggregate_event_passes_wall_fails",
        aggregate,
        lambda r: r.__setitem__("aggregate_speedup_wall", 0.5),
    )
    add("aggregate_no_event_speedup", aggregate, lambda r: r.pop("aggregate_speedup_event"))
    add("aggregate_missing_plan", aggregate, lambda r: r.pop("plan"))
    add(
        "aggregate_plan_chunk_mismatch",
        aggregate,
        lambda r: r["plan"].__setitem__("chunk_count", 15),
    )
    add(
        "aggregate_plan_rows_mismatch",
        aggregate,
        lambda r: r["plan"].__setitem__("total_rows", 131073),
    )
    add(
        "aggregate_one_chunk",
        aggregate,
        lambda r: (
            r.__setitem__("chunks", r["chunks"][:1]),
            r["plan"].__setitem__("chunk_count", 1),
            r["plan"].__setitem__("total_rows", 8368),
            r["plan"].__setitem__("production", False),
        ),
    )
    add(
        "aggregate_nonproduction_pass",
        aggregate,
        lambda r: r["plan"].__setitem__("production", False),
    )
    add(
        "aggregate_missing_work_model",
        aggregate,
        lambda r: r.pop("work_model"),
    )
    add(
        "aggregate_non_deploy_nogo",
        non_deploy_miss,
        lambda r: r.__setitem__("gate_status", "NO-GO"),
    )
    add(
        "aggregate_non_deploy_pass",
        aggregate,
        lambda r: (
            r.__setitem__("evidence_class", "non_deploy"),
            r.__setitem__("gpu_arch", "C500"),
        ),
    )
    add(
        "aggregate_non_production_nogo",
        non_production_miss,
        lambda r: r.__setitem__("gate_status", "NO-GO"),
    )

    blocked = copy.deepcopy(gpu)
    blocked["measurement_status"] = "blocked"
    mutations.append(("blocked_with_speedup", blocked))

    for name, record in mutations:
        check(f"reject_{name}", bool(lint_record(record)))
    print(f"{checks - failures}/{checks} lint checks passed")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.path is None:
        parser.error("provide a results JSONL path or --self-test")
    if not args.path.is_file():
        print(f"ERROR: {args.path} not found", file=sys.stderr)
        return 2
    problems = lint_file(args.path)
    if problems:
        for line_number, problem in problems:
            print(f"FAIL line {line_number}: {problem}", file=sys.stderr)
        return 1
    print(f"PASS {args.path} result records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
