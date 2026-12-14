#!/usr/bin/env python3
"""End-to-end CPU test for ``aggregate_consume.run_plan`` (BS-7).

Each chunk is a fresh ``bench/benchmark.py`` subprocess, so every chunk carries
a different ``run_id`` even on the same machine. The round-4 runner compared
``run_id`` and therefore refused every real multi-chunk plan. This test drives
``run_plan`` with a fake benchmark that emits a distinct ``run_id`` per process
and identical device identity, then a second run whose second chunk reports a
different PCI bus id and must be refused.

The test is stdlib-only and runs on a CPU host (the fake never imports torch).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
TASK_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(TASK_DIR / "scripts"))

import aggregate_consume  # noqa: E402
import check_results  # noqa: E402

FAKE_BENCH = '''\
import argparse
import json
import os
import uuid

parser = argparse.ArgumentParser()
parser.add_argument("--workloads", required=True)
parser.add_argument("--only", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--correctness-rows", type=int, default=0)
args, _ = parser.parse_known_args()

rows = json.loads(open(args.workloads).read())
row = next(value for value in rows if value["id"] == args.only)
chunk_index = int(row.get("chunk_index", 0))
pci = os.environ.get("FAKE_PCI", "0000:1c:00.0")
if chunk_index == 1:
    pci = os.environ.get("FAKE_PCI_CHUNK1", pci)

versions = {
    "python": "3.12.3", "torch": "2.10", "torch_cuda": "11.6",
    "triton": "3.6", "deep_gemm": "0.5", "maca": "3.10.1.11",
    "task_code_sha256": "a" * 64,
}
common = {
    "measurement_status": "gpu_measured",
    "gate_status": "PARTIAL",
    "task": "dsv41_flash__indexer_consume_candidate_scan_metax",
    "host": "fake-host",
    "command": "fake-bench " + args.only,
    "versions": versions,
}
hostname = os.environ.get("FAKE_HOSTNAME", "fake-host")
if chunk_index == 1:
    hostname = os.environ.get("FAKE_HOSTNAME_CHUNK1", hostname)
identity = {
    "run_id": uuid.uuid4().hex,
    "task_code_sha256": "a" * 64,
    "physical_gpu_id": 7,
    "pci_bus_id": pci,
    "gpu_uuid": "GPU-11111111-2222-3333-4444-555555555555",
    "idle_before": {"compute_processes": []},
    "evidence_class": "deploy",
    "gpu_arch": "C550",
}
if not os.environ.get("FAKE_NO_HOSTNAME"):
    identity["hostname"] = hostname
window = os.environ.get("FAKE_WINDOW") == "1"
rows_out = [
    {"event": "provenance", **common, **identity},
    {
        "event": "result", **common, **identity,
        "id": args.only,
        "status": "PASSED",
        "production": True,
        "headline": False,
        "fallback": bool(row.get("fallback", False)),
        "baseline": {"median_us": 100.0},
        "candidate": {"median_us": 50.0},
        "baseline_wall_us": [100.0, 101.0],
        "candidate_wall_us": [50.0, 51.0],
        "speedup": 2.0,
        "correctness": {"ok": True},
        "correctness_rows": args.correctness_rows,
        "rows": int(row["shapes"]["rows"]),
        "candidate_schedule": "window" if window else "per_row_identity",
        "candidate_entries": 1000 if window else 0,
        "candidate_bucket_shift": 8 if window else -1,
        "candidate_n_tiles": 64 if window else 0,
        "candidate_bm": 8 if window else 4,
        "candidate_k_unique_bytes": 2 * 1024 * 1024 if window else 0,
        "candidate_bucket_k_bytes": 256 * 1024 if window else 0,
        "candidate_bn_k_bytes": 256 * 128 if window else 0,
        "candidate_permute_bytes": (
            2 * int(row["shapes"]["rows"]) * 16_384 * 4 if window else 0
        ),
        "candidate_width": 16_384 if window else 0,
        "lc_max": int(row["shapes"]["lc_max"]),
        "candidate_dispatch_path": (
            "candidate"
            if not row.get("fallback")
            else (
                "fallback_dispatch"
                if int(row["shapes"]["lc_max"]) >= 32_768
                else "fallback_ineligible"
            )
        ),
        "candidate_dispatch_min_lc": 70_000,
        "candidate_hard_eligible": int(row["shapes"]["lc_max"]) >= 32_768,
    },
    {
        "event": "summary", **common, **identity,
        "idle_after": {"compute_processes": []},
        "headline": {"headline_workloads": 0, "geomean_speedup": None},
        "passed": 1, "total": 1, "eligible_passed": 0,
        "workload_count": 1, "workloads_sha256": "b" * 64,
    },
]
with open(args.out, "w") as handle:
    for record in rows_out:
        handle.write(json.dumps(record) + "\\n")
'''

FAKE_NAME = "fake_benchmark.py"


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

    plan_rows = aggregate_consume.chunk_workloads()[:2]
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        plan_path = root / "plan.json"
        plan_path.write_text(json.dumps(plan_rows), encoding="utf-8")
        fake = root / FAKE_NAME
        fake.write_text(FAKE_BENCH, encoding="utf-8")
        out_path = root / "aggregate.jsonl"

        record = aggregate_consume.run_plan(
            plan_path,
            out_path,
            benchmark=fake,
            correctness_rows=8,
            timeout_seconds=120,
        )
        check("aggregate_written", out_path.is_file())
        check("aggregate_event", record.get("event") == "aggregate")
        check("aggregate_chunks_two", len(record.get("chunks", [])) == 2)
        check(
            "chunks_are_passed",
            all(chunk.get("status") == "PASSED" for chunk in record["chunks"]),
        )
        run_ids = record.get("chunk_run_ids", [])
        check("per_chunk_run_ids_recorded", len(run_ids) == 2)
        check("per_chunk_run_ids_distinct", len(set(run_ids)) == 2)
        check(
            "chunk_rows_recorded",
            all(chunk.get("rows") == 8368 for chunk in record["chunks"]),
        )
        check(
            "non_production_plan",
            record["plan"].get("production") is False,
        )
        check(
            "non_production_gate_not_pass",
            record.get("gate_status") != "PASS",
        )
        problems = check_results.lint_record(record)
        check("aggregate_lints_clean", not problems)
        if problems:
            print("  lint problems:", problems)

        window_rows = aggregate_consume.chunk_workloads()[-2:]
        window_plan = root / "window_plan.json"
        window_plan.write_text(json.dumps(window_rows), encoding="utf-8")
        os.environ["FAKE_WINDOW"] = "1"
        try:
            window_record = aggregate_consume.run_plan(
                window_plan,
                root / "aggregate_window.jsonl",
                benchmark=fake,
                correctness_rows=8,
                timeout_seconds=120,
            )
        finally:
            os.environ.pop("FAKE_WINDOW", None)
        traffic = window_record.get("work_model", {}).get("window_traffic")
        check("window_traffic_recorded", isinstance(traffic, dict))
        rows_window = sum(row["shapes"]["rows"] for row in window_rows)
        if isinstance(traffic, dict):
            check(
                "window_q_logical_once_per_row_tile",
                traffic.get("q_logical_bytes_total") == rows_window * 64 * 4096,
            )
            check(
                "window_q_hbm_per_tile",
                traffic.get("q_hbm_modeled_bytes") == rows_window * 4096 * 64,
            )
            check(
                "window_k_logical_entries",
                traffic.get("k_logical_bytes_total") == 2_000 * 8 * 128,
            )
            check(
                "window_k_hbm_bucket_sweep",
                traffic.get("k_hbm_modeled_bytes") == 2 * 2 * 1024 * 1024,
            )
            check(
                "window_bn_vs_bucket_bytes",
                traffic.get("bucket_k_bytes") == [256 * 1024]
                and traffic.get("bn_k_bytes") == [256 * 128],
            )
            check(
                "window_permute_bytes",
                traffic.get("permute_bytes_total")
                == sum(
                    2 * int(row["shapes"]["rows"]) * 16_384 * 4
                    for row in window_rows
                ),
            )
        check("window_aggregate_lints", not check_results.lint_record(window_record))
        window_model = window_record.get("work_model", {})
        expected_required = aggregate_consume.required_speedup_for_target(
            window_model.get("full_work", 0),
            window_model.get("ineligible_work", 0),
            window_model.get("eligible_work", 0),
        )
        check(
            "window_required_speedup_plan_derived",
            abs(
                window_model.get("required_operator_speedup", -1)
                - expected_required
            )
            < 1e-9,
        )

        dispatch_rows = aggregate_consume.chunk_workloads(min_lc=70_000)
        dispatch_plan = root / "dispatch_plan.json"
        dispatch_plan.write_text(json.dumps(dispatch_rows), encoding="utf-8")
        dispatch_record = aggregate_consume.run_plan(
            dispatch_plan,
            root / "aggregate_dispatch.jsonl",
            benchmark=fake,
            correctness_rows=8,
            timeout_seconds=120,
        )
        check(
            "dispatch_plan_production_geometry",
            dispatch_record.get("plan", {}).get("production") is True
            and dispatch_record.get("plan", {}).get("hard_gate_plan") is False
            and dispatch_record.get("plan", {}).get("dispatch_min_lc") == 70_000,
        )
        dispatch_paths = {
            chunk["candidate_dispatch_path"]
            for chunk in dispatch_record.get("chunks", [])
        }
        check(
            "dispatch_plan_chunk_paths",
            dispatch_paths
            == {"candidate", "fallback_dispatch", "fallback_ineligible"},
        )
        check(
            "dispatch_plan_lints_clean",
            not check_results.lint_record(dispatch_record),
        )

        # Second chunk on a different device must be refused.
        os.environ["FAKE_PCI_CHUNK1"] = "0000:3d:00.0"
        try:
            aggregate_consume.run_plan(
                plan_path,
                root / "aggregate_bad.jsonl",
                benchmark=fake,
                correctness_rows=8,
                timeout_seconds=120,
            )
        except RuntimeError as exc:
            refused = "pci_bus_id" in str(exc)
            print(f"  refused: {exc}")
        else:
            refused = False
        finally:
            os.environ.pop("FAKE_PCI_CHUNK1", None)
        check("mixed_device_refused", refused)

        # A different hostname, and a missing hostname, must both be refused.
        os.environ["FAKE_HOSTNAME_CHUNK1"] = "other-host"
        try:
            aggregate_consume.run_plan(
                plan_path,
                root / "aggregate_host.jsonl",
                benchmark=fake,
                correctness_rows=8,
                timeout_seconds=120,
            )
        except RuntimeError as exc:
            refused_host = "hostname" in str(exc)
            print(f"  refused hostname: {exc}")
        else:
            refused_host = False
        finally:
            os.environ.pop("FAKE_HOSTNAME_CHUNK1", None)
        check("different_hostname_refused", refused_host)

        os.environ["FAKE_NO_HOSTNAME"] = "1"
        try:
            aggregate_consume.run_plan(
                plan_path,
                root / "aggregate_no_host.jsonl",
                benchmark=fake,
                correctness_rows=8,
                timeout_seconds=120,
            )
        except RuntimeError as exc:
            refused_missing = "hostname" in str(exc)
            print(f"  refused missing hostname: {exc}")
        else:
            refused_missing = False
        finally:
            os.environ.pop("FAKE_NO_HOSTNAME", None)
        check("missing_hostname_refused", refused_missing)

    print(f"{checks - failures}/{checks} aggregate-run checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
