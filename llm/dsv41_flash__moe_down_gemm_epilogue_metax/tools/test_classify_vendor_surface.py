#!/usr/bin/env python3
"""Tests for the six-axis vendor-surface classifier."""

from __future__ import annotations

import ast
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


def run(fixture: Path, extra: list[str] | None = None) -> subprocess.CompletedProcess:
    command = [sys.executable, str(CLASSIFIER), "--fixture", str(fixture)]
    if extra:
        command.extend(extra)
    return subprocess.run(command, cwd=str(TASK_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class VendorSurfaceClassifierTests(unittest.TestCase):
    def test_current_deployment_is_surface_incomplete(self) -> None:
        completed = run(FIXTURES / "vendor_surface_current.json")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "SURFACE_INCOMPLETE")
        self.assertEqual(result["axes"]["api_header"], "PASS")
        self.assertEqual(result["axes"]["arch_instantiation"], "FAIL")
        self.assertEqual(result["axes"]["per_channel_scale"], "FAIL")
        self.assertEqual(result["axes"]["routing_contract"], "FAIL")
        self.assertEqual(result["axes"]["python_reachability"], "FAIL")
        self.assertEqual(result["axes"]["abi_version"], "PASS")
        joined = " ".join(result["reasons"])
        self.assertIn("xcore1000", joined)
        self.assertIn("blockwise", joined)
        self.assertIn("packed_recv", joined)
        self.assertIn("zero references", joined)
        self.assertFalse(result["vendor_imported"])

    def test_synthetic_c550_is_go_pending_repro(self) -> None:
        completed = run(FIXTURES / "vendor_surface_synthetic_c550.json")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "GO_PENDING_REPRO")
        self.assertTrue(all(status == "PASS" for status in result["axes"].values()))
        self.assertIn("repro.standalone_repro_path", result["missing_evidence"])
        self.assertTrue(result["human_review_required"])

    def test_incomplete_record_is_insufficient_evidence(self) -> None:
        completed = run(FIXTURES / "vendor_surface_incomplete.json")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["axes"]["arch_instantiation"], "UNKNOWN")

    def test_strings_only_is_never_go(self) -> None:
        completed = run(FIXTURES / "vendor_surface_strings_only.json")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["axes"]["api_header"], "PASS")
        for axis in ("arch_instantiation", "per_channel_scale", "routing_contract", "python_reachability", "abi_version"):
            self.assertEqual(result["axes"][axis], "UNKNOWN", axis)
        self.assertNotEqual(result["overall"], "GO_PENDING_REPRO")

    def test_stale_wheel_is_no_go_and_exits_nonzero(self) -> None:
        completed = run(FIXTURES / "vendor_surface_stale_wheel.json")
        self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "NO_GO")
        self.assertIn("stale", " ".join(result["reasons"]))

    def test_json_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            completed = run(FIXTURES / "vendor_surface_current.json", ["--json-out", str(out)])
            self.assertEqual(completed.returncode, 0)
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
