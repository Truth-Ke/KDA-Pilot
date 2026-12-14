#!/usr/bin/env python3
"""Tests for the frozen workload-manifest validator."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
TASK_ROOT = TOOLS_DIR.parent
VALIDATOR = TOOLS_DIR / "validate_workloads.py"
WORKLOADS = TASK_ROOT / "bench" / "workloads.json"


def run_validator(
    workloads: Path,
    config: Path | None = None,
    doc: Path | None = None,
    grid: Path | None = None,
    validation_json: Path | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess:
    command = [sys.executable, str(VALIDATOR), "--workloads", str(workloads)]
    if config is not None:
        command.extend(["--config", str(config)])
    if doc is not None:
        command.extend(["--doc", str(doc)])
    if grid is not None:
        command.extend(["--grid-source", str(grid)])
    if validation_json is not None:
        command.extend(["--validation-json", str(validation_json)])
    return subprocess.run(
        command,
        cwd=str(cwd or TASK_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def load() -> dict:
    return json.loads(WORKLOADS.read_text(encoding="utf-8"))


def write(payload: dict, directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


class WorkloadValidatorTests(unittest.TestCase):
    def test_real_manifest_passes(self) -> None:
        completed = run_validator(WORKLOADS)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn('"overall": "PASS"', completed.stdout)

    def test_missing_primary_m_fails(self) -> None:
        payload = load()
        payload["rows"] = [row for row in payload["rows"] if row["id"] != "production_m_8368"]
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "missing_primary.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("production rows", completed.stdout)

    def test_wrong_k_fails(self) -> None:
        payload = load()
        payload["rows"][0]["k"] = 512
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "wrong_k.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("k must be 288", completed.stdout)

    def test_wrong_n_fails(self) -> None:
        payload = load()
        payload["rows"][0]["n"] = 4096
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "wrong_n.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("n must be 5120", completed.stdout)

    def test_bad_measured_values_fail(self) -> None:
        cases = (
            ("measured_production_step_us", "432100"),
            ("measured_reduce_us_per_step", None),
            ("measured_reduce_share_pct", 999),
            ("measured_reduce_share_pct", 1.5),
        )
        for key, value in cases:
            payload = load()
            payload["fixed"][key] = value
            with tempfile.TemporaryDirectory() as tmp:
                completed = run_validator(write(payload, Path(tmp), "bad_measured.json"))
                self.assertEqual(completed.returncode, 2, f"{key}={value!r}")
                self.assertIn(f"fixed.{key}", completed.stdout, f"{key}={value!r}")

    def test_wrong_row_dtype_fails(self) -> None:
        for key, bad in (
            ("output_dtype", "fp16"),
            ("input_a_dtype", "int4_per_channel"),
            ("weight_b_dtype", "int8_per_token"),
        ):
            payload = load()
            payload["rows"][0][key] = bad
            with tempfile.TemporaryDirectory() as tmp:
                completed = run_validator(write(payload, Path(tmp), f"wrong_{key}.json"))
                self.assertEqual(completed.returncode, 2, key)
                self.assertIn(f"{key} must be", completed.stdout, key)

    def test_wrong_topk_fails(self) -> None:
        payload = load()
        payload["rows"][0]["topk"] = 8
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "wrong_topk.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("topk must be 6", completed.stdout)

    def test_undeclared_duplicate_fails(self) -> None:
        payload = load()
        payload["rows"][0]["m"] = 176
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "duplicate.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("unique M", completed.stdout)

    def test_fake_latency_fails(self) -> None:
        payload = load()
        payload["rows"][0]["latency_us"] = 12.3
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "fake_latency.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("latency_us", completed.stdout)

    def test_provenance_hash_mismatch_fails(self) -> None:
        payload = load()
        payload["provenance"]["grid_source_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "bad_provenance.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("grid_source_sha256", completed.stdout)

    def test_bad_traffic_formula_fails(self) -> None:
        payload = load()
        payload["rows"][0]["reduce_traffic_bytes"] += 1
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "bad_traffic.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("reduce_traffic_bytes", completed.stdout)

    def test_config_pointers_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.toml"
            config.write_text('[task]\nslug = "x"\n', encoding="utf-8")
            completed = run_validator(WORKLOADS, config)
            self.assertEqual(completed.returncode, 2)
            self.assertIn("shape_source_json", completed.stdout)

    def test_doc_table_arithmetic_is_checked(self) -> None:
        doc = (TASK_ROOT / "docs" / "workloads.md").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            bad_doc = Path(tmp) / "workloads.md"
            bad_doc.write_text(doc.replace("599,818,240 B", "599,858,944 B"), encoding="utf-8")
            completed = run_validator(WORKLOADS, doc=bad_doc)
            self.assertEqual(completed.returncode, 2, completed.stdout)
            self.assertIn("workload doc M=8368", completed.stdout)

    def test_reported_external_wording_is_required(self) -> None:
        payload = load()
        payload["note"] = "Frozen shape/traffic specification for Gate 2."
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(write(payload, Path(tmp), "bad_note.json"))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("no raw trace is packaged", completed.stdout)

    def test_missing_grid_source_fails_with_a_structured_error(self) -> None:
        payload = load()
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "official_api_compare.py"
            completed = run_validator(write(payload, Path(tmp), "missing_grid.json"), grid=missing)
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("grid source missing", completed.stdout)
            self.assertNotIn("Traceback", completed.stderr)

    def test_non_integer_m_fails_with_a_structured_error(self) -> None:
        for bad_m in ("176", None, True):
            payload = load()
            payload["rows"][0]["m"] = bad_m
            with tempfile.TemporaryDirectory() as tmp:
                completed = run_validator(write(payload, Path(tmp), "bad_m.json"))
                self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
                self.assertIn("m must be a positive integer", completed.stdout)
                self.assertNotIn("Traceback", completed.stderr)

    def test_default_provenance_is_repo_relative_and_vendored(self) -> None:
        payload = load()
        provenance = payload["provenance"]
        self.assertFalse(Path(provenance["grid_source"]).is_absolute())
        self.assertFalse(Path(provenance["validation_json"]).is_absolute())
        self.assertTrue((TASK_ROOT / provenance["grid_source"]).is_file())
        self.assertTrue((TASK_ROOT / provenance["validation_json"]).is_file())
        self.assertEqual(
            provenance["upstream_grid_source_sha256"],
            "0f97225b847ea00cbecd83eb748e1523cf9942d50ee9b64378c5c2f59bd76ac8",
        )

    def test_validator_works_from_an_outside_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_validator(WORKLOADS, cwd=Path(tmp))
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn('"overall": "PASS"', completed.stdout)

    def test_custom_validation_json_is_used_for_the_hash_check(self) -> None:
        payload = load()
        with tempfile.TemporaryDirectory() as tmp:
            validation_json = Path(tmp) / "validate_full.json"
            validation_json.write_text('{"custom": true}\n', encoding="utf-8")
            payload["provenance"]["validation_json_sha256"] = hashlib.sha256(
                validation_json.read_bytes()
            ).hexdigest()
            completed = run_validator(
                write(payload, Path(tmp), "custom_validation.json"),
                validation_json=validation_json,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn('"overall": "PASS"', completed.stdout)


if __name__ == "__main__":
    unittest.main()
