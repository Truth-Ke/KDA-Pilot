#!/usr/bin/env python3
"""Tests for the six-axis vendor-surface classifier."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
TASK_ROOT = TOOLS_DIR.parent
CLASSIFIER = TOOLS_DIR / "classify_vendor_surface.py"
FIXTURES = TOOLS_DIR / "fixtures"

PINS = {
    "vendor_surface_current.json": "35bb2c972540e33bdd60afdee9715ca78c0b2442b70a9411333f0052e2985aaf",
    "vendor_surface_synthetic_c550.json": "a" * 64,
    "vendor_surface_incomplete.json": "c" * 64,
    "vendor_surface_strings_only.json": "d" * 64,
    "vendor_surface_stale_wheel.json": "a" * 64,
}


def run(fixture: Path, pin: str | None = None, extra: list[str] | None = None) -> subprocess.CompletedProcess:
    command = [sys.executable, str(CLASSIFIER), "--fixture", str(fixture)]
    if pin is not None:
        command.extend(["--expected-wheel-sha256", pin])
    if extra:
        command.extend(extra)
    return subprocess.run(command, cwd=str(TASK_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def run_record(record: dict, pin: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "record.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        return run(path, pin)


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class VendorSurfaceClassifierTests(unittest.TestCase):
    def test_current_deployment_is_surface_incomplete(self) -> None:
        completed = run(FIXTURES / "vendor_surface_current.json", PINS["vendor_surface_current.json"])
        self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "SURFACE_INCOMPLETE")
        self.assertEqual(result["axes"]["api_header"], "PASS")
        self.assertEqual(result["axes"]["arch_instantiation"], "FAIL")
        self.assertEqual(result["axes"]["per_channel_scale"], "FAIL")
        self.assertEqual(result["axes"]["routing_contract"], "FAIL")
        self.assertEqual(result["axes"]["python_reachability"], "FAIL")
        self.assertEqual(result["axes"]["abi_version"], "PASS")
        joined = " ".join(result["reasons"])
        self.assertIn("arch3/C600U", joined)
        self.assertIn("xcore1000", joined)
        self.assertIn("blockwise", joined)
        self.assertIn("packed_recv", joined)
        self.assertIn("zero references", joined)
        self.assertFalse(result["vendor_imported"])

    def test_synthetic_c550_is_go_pending_repro(self) -> None:
        completed = run(FIXTURES / "vendor_surface_synthetic_c550.json", PINS["vendor_surface_synthetic_c550.json"])
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "GO_PENDING_REPRO")
        self.assertTrue(all(status == "PASS" for status in result["axes"].values()))
        self.assertIn("repro.standalone_repro_path", result["missing_evidence"])

    def test_incomplete_record_is_insufficient_evidence(self) -> None:
        completed = run(FIXTURES / "vendor_surface_incomplete.json", PINS["vendor_surface_incomplete.json"])
        self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["axes"]["arch_instantiation"], "UNKNOWN")

    def test_strings_only_is_never_go(self) -> None:
        completed = run(FIXTURES / "vendor_surface_strings_only.json", PINS["vendor_surface_strings_only.json"])
        self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["axes"]["api_header"], "PASS")
        for axis in ("arch_instantiation", "per_channel_scale", "routing_contract", "python_reachability", "abi_version"):
            self.assertEqual(result["axes"][axis], "UNKNOWN", axis)
        self.assertNotEqual(result["overall"], "GO_PENDING_REPRO")

    def test_stale_wheel_is_no_go(self) -> None:
        completed = run(FIXTURES / "vendor_surface_stale_wheel.json", PINS["vendor_surface_stale_wheel.json"])
        self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "NO_GO")
        self.assertIn("independent pin", " ".join(result["reasons"]))

    def test_self_attested_stale_wheel_is_no_go(self) -> None:
        record = load("vendor_surface_stale_wheel.json")
        record["wheel"]["expected_wheel_sha256"] = record["wheel"]["libmctlassEx_sha256"]
        completed = run_record(record, "a" * 64)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(json.loads(completed.stdout)["overall"], "NO_GO")

    def test_all_false_strings_is_insufficient(self) -> None:
        record = load("vendor_surface_synthetic_c550.json")
        record["wheel"]["libmctlassEx_sha256"] = "e" * 64
        record["api"]["header_present"] = "false"
        record["api"]["python_wrapper_present"] = "false"
        record["api"]["combine_symbol"] = "false"
        record["arch"]["xcore1000_combine_kernel"] = "false"
        record["scale"]["per_channel_supported"] = "false"
        record["routing"]["standard_token_ids"] = "false"
        record["reachability"]["sglang_references"] = True
        completed = run_record(record, "e" * 64)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(json.loads(completed.stdout)["overall"], "INSUFFICIENT_EVIDENCE")

    def test_scalar_arch_is_insufficient(self) -> None:
        record = load("vendor_surface_synthetic_c550.json")
        record["arch"]["instantiated_arches"] = "xcore1000"
        completed = run_record(record, "a" * 64)
        self.assertEqual(completed.returncode, 2)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["axes"]["arch_instantiation"], "UNKNOWN")

    def test_empty_or_unknown_arch_is_insufficient(self) -> None:
        for arches in ([], ["mystery"]):
            record = load("vendor_surface_synthetic_c550.json")
            record["arch"]["instantiated_arches"] = arches
            completed = run_record(record, "a" * 64)
            result = json.loads(completed.stdout)
            self.assertEqual(result["overall"], "INSUFFICIENT_EVIDENCE", arches)
            self.assertEqual(result["axes"]["arch_instantiation"], "UNKNOWN", arches)

    def test_contradictory_routing_is_insufficient(self) -> None:
        record = load("vendor_surface_synthetic_c550.json")
        record["routing"]["ep_packed_recv"] = True
        completed = run_record(record, "a" * 64)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(json.loads(completed.stdout)["overall"], "INSUFFICIENT_EVIDENCE")

    def test_boolean_reachability_is_insufficient(self) -> None:
        record = load("vendor_surface_synthetic_c550.json")
        record["reachability"]["sglang_references"] = True
        completed = run_record(record, "a" * 64)
        self.assertEqual(json.loads(completed.stdout)["axes"]["python_reachability"], "UNKNOWN")

    def test_negative_or_string_header_count_is_insufficient(self) -> None:
        for value in (-1, "473"):
            record = load("vendor_surface_synthetic_c550.json")
            record["abi"]["header_line_count"] = value
            completed = run_record(record, "a" * 64)
            self.assertEqual(json.loads(completed.stdout)["overall"], "INSUFFICIENT_EVIDENCE", value)

    def test_null_fields_are_insufficient(self) -> None:
        record = load("vendor_surface_synthetic_c550.json")
        record["arch"] = {"instantiated_arches": None, "xcore1000_combine_kernel": None, "xcore1000_kernels": None,
                          "fatbin_sha256": None, "fatbin_source": None, "evidence_source": None}
        completed = run_record(record, "a" * 64)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["axes"]["arch_instantiation"], "UNKNOWN")

    def test_missing_wheel_pin_is_insufficient(self) -> None:
        completed = run(FIXTURES / "vendor_surface_synthetic_c550.json")
        self.assertEqual(completed.returncode, 2)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("wheel_pin", " ".join(result["missing_evidence"]))

    def test_json_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            completed = run(
                FIXTURES / "vendor_surface_current.json",
                PINS["vendor_surface_current.json"],
                ["--json-out", str(out)],
            )
            self.assertEqual(completed.returncode, 2)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["overall"], "SURFACE_INCOMPLETE")

    def test_classifier_does_not_import_vendor_or_network_modules(self) -> None:
        tree = ast.parse(CLASSIFIER.read_text(encoding="utf-8"))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        for forbidden in {"torch", "numpy", "sglang", "mctlassEx", "socket", "urllib", "requests", "http"}:
            self.assertNotIn(forbidden, roots)

    def test_reentry_checklist_exists_and_names_six_axes(self) -> None:
        checklist = TASK_ROOT / "docs" / "reentry_checklist.md"
        self.assertTrue(checklist.is_file())
        text = checklist.read_text(encoding="utf-8").lower()
        for axis in ("api/header", "arch", "per-channel", "routing", "reachability", "abi"):
            self.assertIn(axis, text)


if __name__ == "__main__":
    unittest.main()
