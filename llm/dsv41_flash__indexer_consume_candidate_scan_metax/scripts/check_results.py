#!/usr/bin/env python3
"""Lint benchmark result JSONL for status and provenance discipline.

Rules:

  * every record carries ``measurement_status``, ``gate_status``, task, host,
    command, and versions;
  * ``blocked`` records name their ``missing_item`` and carry no timing or
    speedup field;
  * ``cpu_only`` records carry hashes and no timing or speedup field;
  * ``gpu_measured`` records carry the physical GPU identity, PCI bus id,
    UUID, idle-before/after state, and a measurement field.

``--self-test`` mutates a valid record and requires every mutation to be
rejected.
"""
from __future__ import annotations

import argparse
import copy
import json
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


def _timing_fields(record: dict) -> list[str]:
    found = []
    for key in record:
        lower = key.lower()
        if key in TIMING_KEYS or "speedup" in lower or lower.endswith("_us"):
            found.append(key)
    return found


def lint_record(record: dict) -> list[str]:
    problems = []
    for key in COMMON_REQUIRED:
        value = record.get(key)
        if value in (None, "", {}):
            problems.append(f"missing {key}")
    status = record.get("measurement_status")
    if status not in VALID_STATUS:
        problems.append(f"invalid measurement_status {status!r}")
    if record.get("gate_status") not in VALID_GATE:
        problems.append(f"invalid gate_status {record.get('gate_status')!r}")
    versions = record.get("versions")
    if versions is not None and not isinstance(versions, dict):
        problems.append("versions must be an object")

    if status == "blocked":
        if not record.get("missing_item"):
            problems.append("blocked record must name missing_item")
        for key in _timing_fields(record):
            problems.append(f"blocked record carries timing/speedup field {key!r}")
    elif status == "cpu_only":
        if not (record.get("workloads_sha256") or record.get("artifact_hashes")):
            problems.append("cpu_only record must carry workload or artifact hashes")
        for key in _timing_fields(record):
            problems.append(f"cpu_only record carries timing/speedup field {key!r}")
    elif status == "gpu_measured":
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
        for key in ("idle_before", "idle_after"):
            if not record.get(key):
                problems.append(f"gpu_measured missing {key}")
        if not any(
            key in record for key in ("speedup", "S_operator", "baseline", "candidate")
        ):
            problems.append("gpu_measured record has no measurement")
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
        "dispatch_table": [{"id": "row", "candidate": True}],
    }


def _valid_gpu() -> dict:
    return {
        "event": "result",
        "measurement_status": "gpu_measured",
        "gate_status": "PASS",
        "task": "dsv41_flash__indexer_consume_candidate_scan_metax",
        "host": "host-a",
        "command": "python3 bench/benchmark.py",
        "versions": {"python": "3.12.3", "torch": "2.10"},
        "physical_gpu_id": 7,
        "pci_bus_id": "0000:e4:00.0",
        "gpu_uuid": "GPU-47586373-e8d8-6161-b128-fd4d78a86b6b",
        "idle_before": {"compute_processes": []},
        "idle_after": {"compute_processes": []},
        "baseline": {"median_us": 100.0},
        "candidate": {"median_us": 50.0},
        "speedup": 2.0,
    }


def self_test() -> int:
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

    dry = _valid_dry_run()
    gpu = _valid_gpu()
    check("valid_dry_run", not lint_record(dry))
    check("valid_gpu_measured", not lint_record(gpu))

    mutations = []

    def add(name, mutate):
        record = copy.deepcopy(dry)
        mutate(record)
        mutations.append((name, record))

    add("missing_command", lambda r: r.pop("command"))
    add("missing_host", lambda r: r.pop("host"))
    add("missing_versions", lambda r: r.pop("versions"))
    add(
        "blocked_without_missing_item",
        lambda r: (r.__setitem__("measurement_status", "blocked"), r.pop("missing_item")),
    )
    add("cpu_only_with_speedup", lambda r: r.__setitem__("speedup", 1.5))
    add("cpu_only_with_latency", lambda r: r.__setitem__("wall_us", 12.0))
    add("bad_status", lambda r: r.__setitem__("measurement_status", "maybe"))
    add("bad_gate", lambda r: r.__setitem__("gate_status", "DONE"))

    blocked = copy.deepcopy(gpu)
    blocked["measurement_status"] = "blocked"
    mutations.append(("blocked_with_speedup", blocked))

    bad_gpu = copy.deepcopy(gpu)
    bad_gpu["physical_gpu_id"] = ""
    mutations.append(("fabricated_empty_gpu_id", bad_gpu))

    bad_pci = copy.deepcopy(gpu)
    bad_pci["pci_bus_id"] = "fake-bus"
    mutations.append(("fabricated_pci", bad_pci))

    bad_uuid = copy.deepcopy(gpu)
    bad_uuid["gpu_uuid"] = "GPU-not-a-real-uuid-format"
    mutations.append(("fabricated_uuid", bad_uuid))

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
