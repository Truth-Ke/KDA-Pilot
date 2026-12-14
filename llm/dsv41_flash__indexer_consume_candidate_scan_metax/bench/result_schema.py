#!/usr/bin/env python3
"""Event-specific JSON record builders for the standalone benchmark.

This module is stdlib-only: it never imports torch, so the CPU dry-run, the
result linter, and the tests can use the same schema without a GPU. The
measured path in ``bench/benchmark.py`` uses it to write provenance, result,
summary, and aggregate records that carry the common provenance fields
(``measurement_status``, ``gate_status``, task, host, command, versions) and,
when measured, the physical GPU id, PCI bus id, UUID, and idle state.

``public_workload`` is the sanitizer for every queue/JSON payload: it drops
every private ``_``-prefixed key (including the adapter's ``_generated_case``
tensors) and keeps only JSON-safe workload fields.
"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

TASK = "dsv41_flash__indexer_consume_candidate_scan_metax"


def _frozen_single_call_ids() -> frozenset[str]:
    """The 12 non-composite ids of the committed frozen workload file."""
    path = Path(__file__).with_name("workloads.json")
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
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

PUBLIC_WORKLOAD_KEYS = (
    "id",
    "name",
    "function",
    "shapes",
    "production",
    "headline",
    "fallback",
    "aggregate_chunk",
    "chunk_index",
    "start",
    "end",
    "tolerance",
    "geometry",
    "note",
    "atol",
    "rtol",
    "seed",
)

BDF_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]$")
BDF_SEARCH_RE = re.compile(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]")
UUID_RE = re.compile(r"^GPU-[0-9a-fA-F-]+$")
UUID_SEARCH_RE = re.compile(r"GPU-[0-9a-fA-F-]+")
_HEADER_PATTERNS = (
    re.compile(r"^\s*GPU\s*#?\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"^\|\s*(\d+)\s+MetaX\b", re.IGNORECASE),
    re.compile(r"^\s*(\d+)\s*[:.]\s"),
)

COMMON_KEYS = (
    "measurement_status",
    "gate_status",
    "task",
    "host",
    "command",
    "versions",
)


def public_workload(workload: dict) -> dict:
    """Return a JSON-safe shallow workload copy with no private keys."""
    public = {}
    for key in PUBLIC_WORKLOAD_KEYS:
        if key not in workload:
            continue
        value = workload[key]
        if key in ("shapes", "tolerance"):
            value = copy.deepcopy(value)
        public[key] = value
    return public


def _listing_blocks(text: str) -> dict[int, dict[str, list[str]]]:
    """Split an ``mx-smi -L`` listing into per-GPU blocks.

    A block starts at a device header (``GPU 0: ...``, ``| 0 MetaX ... |``,
    or ``0: ...``) and runs until the next header. Every BDF/UUID on a line
    inside the block belongs to that device. If no header is found, the whole
    listing is treated as a single unnamed block (id ``-1``).
    """
    blocks: dict[int, dict[str, list[str]]] = {}
    current = -1
    for line in text.splitlines():
        header_id = None
        for pattern in _HEADER_PATTERNS:
            match = pattern.match(line)
            if match:
                header_id = int(match.group(1))
                break
        if header_id is not None:
            current = header_id
        block = blocks.setdefault(current, {"bdf": [], "uuid": []})
        block["bdf"].extend(BDF_SEARCH_RE.findall(line))
        block["uuid"].extend(UUID_SEARCH_RE.findall(line))
    return blocks


def _unique_from_block(values: list[str], kind: str, physical_id: int) -> str:
    unique = sorted(set(values))
    if not unique:
        raise ValueError(
            f"no {kind} found for physical GPU {physical_id} in mx-smi -L"
        )
    if len(unique) > 1:
        raise ValueError(
            f"ambiguous {kind} for physical GPU {physical_id}: {unique}"
        )
    return unique[0]


def _require_int_id(physical_id: int) -> None:
    if not isinstance(physical_id, int) or isinstance(physical_id, bool):
        raise ValueError("physical_id must be an int")


def pci_bus_id_from_listing(text: str, physical_id: int) -> str:
    """Parse the BDF for ``physical_id`` from an ``mx-smi -L`` listing.

    Raises ``ValueError`` when the listing is missing, the id is not found, or
    the match is ambiguous. The caller must write a blocked record, not guess.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("mx-smi -L listing is empty")
    _require_int_id(physical_id)
    blocks = _listing_blocks(text)
    if physical_id not in blocks:
        raise ValueError(
            f"GPU {physical_id} does not appear in mx-smi -L (saw {sorted(blocks)})"
        )
    return _unique_from_block(blocks[physical_id]["bdf"], "PCI bus id", physical_id)


def uuid_from_listing(text: str, physical_id: int) -> str:
    """Parse the UUID for ``physical_id`` from an ``mx-smi -L`` listing."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("mx-smi -L listing is empty")
    _require_int_id(physical_id)
    blocks = _listing_blocks(text)
    if physical_id not in blocks:
        raise ValueError(
            f"GPU {physical_id} does not appear in mx-smi -L (saw {sorted(blocks)})"
        )
    return _unique_from_block(blocks[physical_id]["uuid"], "UUID", physical_id)


def _identity_fields(provenance: dict) -> dict:
    fields = {}
    for key in (
        "run_id",
        "task_code_sha256",
        "hostname",
        "physical_gpu_id",
        "pci_bus_id",
        "gpu_uuid",
        "idle_before",
        "idle_after",
        "device_smi_before",
        "device_smi_after",
        "settings",
        "evidence_class",
        "gpu_arch",
        "workload_count",
        "workloads_total",
        "selected_workload_ids",
        "workloads_path",
        "workloads_sha256",
        "skipped_composite",
    ):
        if key in provenance:
            fields[key] = provenance[key]
    return fields


def common_fields(provenance: dict) -> dict:
    missing = [key for key in COMMON_KEYS if key not in provenance]
    if missing:
        raise ValueError(f"provenance missing common fields: {missing}")
    return {key: provenance[key] for key in COMMON_KEYS}


def provenance_record(provenance: dict) -> dict:
    record = {"event": "provenance", **common_fields(provenance)}
    record.update(_identity_fields(provenance))
    return record


def result_record(provenance: dict, result: dict) -> dict:
    record = {
        "event": "result",
        **common_fields(provenance),
        "measurement_status": "gpu_measured",
        "gate_status": "PARTIAL",
    }
    record.update(_identity_fields(provenance))
    for key in (
        "id",
        "status",
        "production",
        "headline",
        "fallback",
        "baseline",
        "candidate",
        "baseline_wall",
        "candidate_wall",
        "baseline_wall_us",
        "candidate_wall_us",
        "speedup",
        "wall_speedup",
        "correctness",
        "correctness_rows",
        "correctness_policy",
        "schedule_us",
        "schedule_median_us",
        "candidate_kernel_median_us",
        "candidate_effective_median_us",
        "candidate_effective_wall_us",
        "candidate_bm",
        "candidate_bn",
        "candidate_schedule",
        "candidate_row_tile",
        "candidate_dot_m",
        "candidate_fill_us",
        "candidate_entries",
        "candidate_segments",
        "candidate_k_unique_bytes",
        "candidate_bucket_shift",
        "candidate_n_tiles",
        "candidate_k_window_bytes",
        "candidate_bn_k_bytes",
        "candidate_bucket_k_bytes",
        "candidate_permute_bytes",
        "candidate_width",
        "candidate_dispatch_path",
        "candidate_dispatch_min_lc",
        "candidate_hard_eligible",
        "rows",
        "error",
        "timeout_seconds",
    ):
        if key in result:
            record[key] = result[key]
    if "workload" in result:
        record["workload"] = public_workload(result["workload"])
    record.pop("_generated_case", None)
    return record


def _hex_sha256(value) -> bool:
    return isinstance(value, str) and re.match(r"^[0-9a-f]{64}$", value) is not None


def summary_record(
    provenance: dict,
    *,
    headline: dict,
    passed: int,
    total: int,
    eligible_passed: int,
    idle_after: dict,
) -> dict:
    """Build the summary record; PASS requires full eligible coverage.

    A deploy run may claim PASS only when every selected single-call workload
    passed, the summary covers exactly the selected workload count, the
    workload file hash is present, and at least one non-fallback (eligible)
    row passed. Fallback-only runs, subset runs, and runs whose composite row
    was skipped are PARTIAL.
    """
    workload_count = provenance.get("workload_count")
    workloads_total = provenance.get("workloads_total")
    selected_ids = provenance.get("selected_workload_ids")
    workloads_sha256 = provenance.get("workloads_sha256")
    skipped_composite = provenance.get("skipped_composite") or []
    deployed = provenance.get("evidence_class") == "deploy"
    selected_set = (
        {str(value) for value in selected_ids}
        if isinstance(selected_ids, (list, tuple))
        else set()
    )
    covered = (
        isinstance(workload_count, int)
        and not isinstance(workload_count, bool)
        and workload_count > 0
        and total == workload_count
        and isinstance(workloads_total, int)
        and not isinstance(workloads_total, bool)
        and workload_count == workloads_total
    )
    headline_ok = (
        isinstance(headline, dict)
        and isinstance(headline.get("headline_workloads"), int)
        and not isinstance(headline.get("headline_workloads"), bool)
        and headline["headline_workloads"] >= 1
        and isinstance(headline.get("geomean_speedup"), (int, float))
        and not isinstance(headline.get("geomean_speedup"), bool)
        and math.isfinite(headline["geomean_speedup"])
        and headline["geomean_speedup"] > 0
    )
    gate = (
        "PASS"
        if (
            deployed
            and total > 0
            and passed == total
            and covered
            and selected_set == set(FROZEN_SINGLE_CALL_IDS)
            and not skipped_composite
            and _hex_sha256(workloads_sha256)
            and eligible_passed >= 1
            and headline_ok
        )
        else "PARTIAL"
    )
    record = {
        "event": "summary",
        **common_fields(provenance),
        "measurement_status": "gpu_measured",
        "gate_status": gate,
        "headline": headline,
        "passed": passed,
        "total": total,
        "eligible_passed": eligible_passed,
        "idle_after": idle_after,
    }
    record.update(_identity_fields(provenance))
    record["idle_after"] = idle_after
    return record


def aggregate_record(
    provenance: dict,
    *,
    chunks: list[dict],
    aggregate_speedup_event: float,
    aggregate_speedup_wall: float,
    target: float,
    meets_target: bool,
    work_model: dict,
    idle_after: dict,
    plan: dict,
) -> dict:
    deployed = provenance.get("evidence_class") == "deploy"
    production_plan = isinstance(plan, dict) and plan.get("production") is True
    if deployed and production_plan:
        gate = "PASS" if meets_target else "NO-GO"
    else:
        # A non-deploy or non-production aggregate is a diagnostic: it can
        # never emit a Gate 1 PASS or NO-GO conclusion.
        gate = "PARTIAL"
    record = {
        "event": "aggregate",
        **common_fields(provenance),
        "measurement_status": "gpu_measured",
        "gate_status": gate,
        "chunks": chunks,
        "aggregate_speedup_event": aggregate_speedup_event,
        "aggregate_speedup_wall": aggregate_speedup_wall,
        "target": target,
        "meets_target": bool(meets_target),
        "work_model": work_model,
        "plan": plan,
        "idle_after": idle_after,
    }
    record.update(_identity_fields(provenance))
    record["idle_after"] = idle_after
    return record
