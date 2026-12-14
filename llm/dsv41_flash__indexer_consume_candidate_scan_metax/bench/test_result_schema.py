#!/usr/bin/env python3
"""CPU tests for bench/result_schema.py (stdlib-only, no torch).

Covers the two failure modes the round-3 review called out: private adapter
state (``_generated_case`` tensors) leaking into queued/JSON payloads, and
fabricated or ambiguous GPU identity fields. The parser tests use synthetic
``mx-smi -L`` layouts in the three shapes the tool emits (one GPU per line,
block form with indented PCI/UUID lines, and table rows).
"""
from __future__ import annotations

import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

import result_schema  # noqa: E402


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

    def raises(fn, *args) -> bool:
        try:
            fn(*args)
        except ValueError:
            return True
        return False

    # --- public_workload sanitizer -------------------------------------
    workload = {
        "id": "row",
        "function": "consume_score",
        "shapes": {"rows": 4, "lc_max": 32768},
        "production": True,
        "headline": True,
        "fallback": False,
        "atol": 0.15,
        "rtol": 0.001,
        "_generated_case": {"blocks": object(), "lens": object()},
        "_private": [1, 2, 3],
        "dtypes": {"q": "int8"},
    }
    public = result_schema.public_workload(workload)
    check("public_drops_generated_case", "_generated_case" not in public)
    check("public_drops_private_keys", "_private" not in public)
    check("public_keeps_public_fields", public["id"] == "row" and public["headline"] is True)
    check(
        "public_drops_unlisted_schema",
        "dtypes" not in public,
        )
    check("public_deep_copies_shapes", public["shapes"] == workload["shapes"] and public["shapes"] is not workload["shapes"])
    check(
        "public_is_json_safe",
        result_schema.public_workload(public) == public,
    )
    chunk_row = {
        "id": "chunk8k_c03_lc33472",
        "aggregate_chunk": True,
        "chunk_index": 3,
        "start": 25104,
        "end": 33472,
        "shapes": {"rows": 8368},
        "_generated_case": None,
    }
    chunk_public = result_schema.public_workload(chunk_row)
    check(
        "public_keeps_aggregate_chunk_fields",
        chunk_public.get("aggregate_chunk") is True
        and chunk_public.get("chunk_index") == 3
        and chunk_public.get("start") == 25104
        and chunk_public.get("end") == 33472,
    )

    # provenance/summary records must carry the hostname used by the
    # aggregate chunk-identity check.
    provenance_record = result_schema.provenance_record(
        {
            "measurement_status": "gpu_measured",
            "gate_status": "PARTIAL",
            "task": result_schema.TASK,
            "host": "host-a",
            "hostname": "hostname-a",
            "command": "python3 bench/benchmark.py",
            "versions": {"python": "3.12.3"},
            "run_id": "a" * 32,
            "task_code_sha256": "b" * 64,
            "physical_gpu_id": 5,
            "pci_bus_id": "0000:38:00.0",
            "gpu_uuid": "GPU-11111111-2222-3333-4444-555555555555",
            "idle_before": {"compute_processes": []},
            "evidence_class": "non_deploy",
            "gpu_arch": "C500",
        }
    )
    check(
        "provenance_carries_hostname",
        provenance_record.get("hostname") == "hostname-a",
    )

    # --- mx-smi -L parsing ---------------------------------------------
    block_form = "\n".join(
        [
            "GPU 0: MetaX C500 63GiB",
            "    PCI Bus ID: 0000:1a:00.0",
            "    UUID: GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "GPU 1: MetaX C500 63GiB",
            "    PCI Bus ID: 0000:1b:00.0",
            "    UUID: GPU-bbbbbbbb-bbbb-cccc-dddd-eeeeeeeeeeee",
        ]
    )
    check(
        "block_form_pci_0",
        result_schema.pci_bus_id_from_listing(block_form, 0) == "0000:1a:00.0",
    )
    check(
        "block_form_pci_1",
        result_schema.pci_bus_id_from_listing(block_form, 1) == "0000:1b:00.0",
    )
    check(
        "block_form_uuid_1",
        result_schema.uuid_from_listing(block_form, 1)
        == "GPU-bbbbbbbb-bbbb-cccc-dddd-eeeeeeeeeeee",
    )

    inline_form = "\n".join(
        [
            "GPU 0: MetaX C550 (UUID: GPU-cccccccc-cccc-cccc-cccc-cccccccccccc) PCI 0000:3d:00.0",
            "GPU 1: MetaX C550 (UUID: GPU-dddddddd-dddd-dddd-dddd-dddddddddddd) PCI 0000:3e:00.0",
        ]
    )
    check(
        "inline_form_pci",
        result_schema.pci_bus_id_from_listing(inline_form, 1) == "0000:3e:00.0",
    )
    check(
        "inline_form_uuid",
        result_schema.uuid_from_listing(inline_form, 0)
        == "GPU-cccccccc-cccc-cccc-cccc-cccccccccccc",
    )

    # Exact 2026-12-14 C500 host format (mx-smi 3.100.0).
    real_form = "\n".join(
        [
            "mx-smi  version: 3.100.0",
            (
                "GPU#0    MXC500      0000:08:00.0   Available "
                "(UUID: GPU-f0e27b94-4b2e-7e7e-90b6-151cc582f2f2)"
            ),
            (
                "GPU#3    MXC500      0000:11:00.0   Available "
                "(UUID: GPU-9d44201c-bb58-27b5-8fec-60c4552811b7)"
            ),
        ]
    )
    check(
        "real_form_pci_3",
        result_schema.pci_bus_id_from_listing(real_form, 3) == "0000:11:00.0",
    )
    check(
        "real_form_uuid_0",
        result_schema.uuid_from_listing(real_form, 0)
        == "GPU-f0e27b94-4b2e-7e7e-90b6-151cc582f2f2",
    )
    check(
        "real_form_missing_id_rejected",
        raises(result_schema.pci_bus_id_from_listing, real_form, 7),
    )

    table_form = "\n".join(
        [
            "| 0   MetaX C500 | 63GiB | 428MHz |",
            "|     PCI 0000:1a:00.0 | GPU-eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee |",
            "| 1   MetaX C500 | 63GiB | 428MHz |",
            "|     PCI 0000:1b:00.0 | GPU-ffffffff-ffff-ffff-ffff-ffffffffffff |",
        ]
    )
    check(
        "table_form_pci",
        result_schema.pci_bus_id_from_listing(table_form, 1) == "0000:1b:00.0",
    )

    check("empty_listing_rejected", raises(result_schema.pci_bus_id_from_listing, "  ", 0))
    check("missing_id_rejected", raises(result_schema.pci_bus_id_from_listing, block_form, 7))
    check(
        "ambiguous_bdf_rejected",
        raises(
            result_schema.pci_bus_id_from_listing,
            "GPU 0: MetaX C500\n PCI 0000:1a:00.0\n PCI 0000:1a:00.1",
            0,
        ),
    )
    check(
        "missing_uuid_rejected",
        raises(
            result_schema.uuid_from_listing,
            "GPU 0: MetaX C500\n PCI Bus ID: 0000:1a:00.0",
            0,
        ),
    )
    check("bool_id_rejected", raises(result_schema.pci_bus_id_from_listing, block_form, True))
    check(
        "uuid_regex_accepts_torch_form",
        bool(result_schema.UUID_RE.match("GPU-47586373-e8d8-6161-b128-fd4d78a86b6b")),
    )
    check("uuid_regex_rejects_label", not result_schema.UUID_RE.match("MetaX-C500"))

    # --- summary PASS coverage guard ----------------------------------
    frozen_ids = sorted(result_schema.FROZEN_SINGLE_CALL_IDS)
    provenance = {
        "measurement_status": "gpu_measured",
        "gate_status": "PARTIAL",
        "task": result_schema.TASK,
        "host": "host-a",
        "command": "python3 bench/benchmark.py",
        "versions": {"python": "3.12.3", "torch": "2.10"},
        "workload_count": 12,
        "workloads_total": 12,
        "selected_workload_ids": frozen_ids,
        "workloads_sha256": "a" * 64,
        "skipped_composite": [],
        "evidence_class": "deploy",
        "gpu_arch": "C550",
        "idle_before": {"compute_processes": []},
    }
    clean = result_schema.summary_record(
        provenance,
        headline={"headline_workloads": 10, "geomean_speedup": 2.0},
        passed=12,
        total=12,
        eligible_passed=10,
        idle_after={"compute_processes": []},
    )
    check("summary_full_coverage_pass", clean["gate_status"] == "PASS")
    check("summary_carries_workload_count", clean.get("workload_count") == 12)
    check(
        "summary_carries_workload_total",
        clean.get("workloads_total") == 12,
    )
    check(
        "summary_carries_selected_ids",
        clean.get("selected_workload_ids") == frozen_ids,
    )
    check(
        "summary_carries_workload_sha",
        clean.get("workloads_sha256") == "a" * 64,
    )
    skipped = result_schema.summary_record(
        {
            **provenance,
            "workload_count": 12,
            "workloads_total": 13,
            "skipped_composite": ["chunk_aggregate_8k"],
        },
        headline={"headline_workloads": 10, "geomean_speedup": 2.0},
        passed=12,
        total=12,
        eligible_passed=10,
        idle_after={"compute_processes": []},
    )
    check(
        "summary_skipped_composite_is_partial",
        skipped["gate_status"] == "PARTIAL",
    )
    check(
        "summary_carries_skipped_composite",
        skipped.get("skipped_composite") == ["chunk_aggregate_8k"],
    )
    subset = result_schema.summary_record(
        {
            **provenance,
            "workload_count": 1,
            "workloads_total": 1,
            "selected_workload_ids": ["edge_partial_newest_block"],
        },
        headline={"headline_workloads": 1, "geomean_speedup": 2.0},
        passed=1,
        total=1,
        eligible_passed=1,
        idle_after={"compute_processes": []},
    )
    check("summary_eligible_subset_is_partial", subset["gate_status"] == "PARTIAL")
    zero_headline = result_schema.summary_record(
        provenance,
        headline={"headline_workloads": 0, "geomean_speedup": None},
        passed=12,
        total=12,
        eligible_passed=12,
        idle_after={"compute_processes": []},
    )
    check(
        "summary_zero_headline_is_partial",
        zero_headline["gate_status"] == "PARTIAL",
    )
    fallback_only = result_schema.summary_record(
        {
            **provenance,
            "workload_count": 1,
            "workloads_total": 1,
            "selected_workload_ids": ["fallback_8k_tail_lc8384"],
        },
        headline={"headline_workloads": 0, "geomean_speedup": None},
        passed=1,
        total=1,
        eligible_passed=0,
        idle_after={"compute_processes": []},
    )
    check(
        "summary_fallback_only_is_partial",
        fallback_only["gate_status"] == "PARTIAL",
    )
    no_hash = result_schema.summary_record(
        {**provenance, "workloads_sha256": None},
        headline={"headline_workloads": 10, "geomean_speedup": 2.0},
        passed=12,
        total=12,
        eligible_passed=10,
        idle_after={"compute_processes": []},
    )
    check("summary_missing_hash_is_partial", no_hash["gate_status"] == "PARTIAL")
    wrong_ids = result_schema.summary_record(
        {**provenance, "selected_workload_ids": ["not_a_frozen_id"]},
        headline={"headline_workloads": 10, "geomean_speedup": 2.0},
        passed=12,
        total=12,
        eligible_passed=10,
        idle_after={"compute_processes": []},
    )
    check("summary_wrong_ids_is_partial", wrong_ids["gate_status"] == "PARTIAL")

    print(f"{checks - failures}/{checks} result_schema checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
