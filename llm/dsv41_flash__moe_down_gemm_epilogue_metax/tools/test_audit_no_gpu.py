#!/usr/bin/env python3
"""Tests for the no-GPU/no-service audit."""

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
AUDIT = TOOLS_DIR / "audit_no_gpu.py"


def run(extra: list[str] | None = None, root: Path = TASK_ROOT) -> subprocess.CompletedProcess:
    command = [sys.executable, str(AUDIT), "--root", str(root)]
    if extra:
        command.extend(extra)
    return subprocess.run(command, cwd=str(TASK_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class NoGpuAuditTests(unittest.TestCase):
    def test_real_run_has_no_attempted_actions(self) -> None:
        completed = run()
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["overall"], "PASS")
        self.assertEqual(result["attempted_count"], 0)
        self.assertIn("No GPU command", result["statement"])
        self.assertIn("docs/status_resume_20261214.md", " ".join(result["scanned_historical_files"]))
        self.assertGreaterEqual(result["historical_count"], 1)
        self.assertIn("config.toml", result["excluded_metadata_files"])
        self.assertIn("prompt.md", result["excluded_metadata_files"])
        self.assertIn("scope check", result["scope_note"])
        self.assertIn("launch.sh", result["excluded_metadata_present"])
        self.assertIn("launch.sh", result["scope_note"])
        self.assertNotIn("none exists", result["scope_note"])
        scanned = " ".join(result["scanned_quoted_files"])
        for relative in (
            "docs/evidence/probe_summary_49477_20261214.md",
            "docs/plan_gate1_gate3.md",
            "docs/evidence/final_blocked_vendor_audit.md",
        ):
            self.assertIn(relative, scanned)
        self.assertNotIn("docs/status_resume_20261214.md", scanned)

    def test_docs_glob_scans_a_new_markdown_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            (docs / "new_note.md").write_text("The command was `mx-smi -L`.\n", encoding="utf-8")
            completed = run(root=Path(tmp))
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            result = json.loads(completed.stdout)
            hits = [hit for hit in result["hits"] if hit["file"].endswith("new_note.md")]
            self.assertTrue(hits)
            self.assertTrue(all(hit["classification"] == "quoted" for hit in hits), hits)

    def test_attempted_command_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "bad_tool.py"
            script.write_text("import subprocess\nsubprocess.run(['mx-smi', '-L'])\n", encoding="utf-8")
            completed = run(["--scan-file", str(script)])
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            result = json.loads(completed.stdout)
            self.assertGreaterEqual(result["attempted_count"], 1)

    def test_quoted_command_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "quote.md"
            doc.write_text("Historical check: `mx-smi --show-process` found no process.\n", encoding="utf-8")
            completed = run(["--quoted-file", str(doc)])
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            result = json.loads(completed.stdout)
            self.assertEqual(result["attempted_count"], 0)
            self.assertGreaterEqual(result["quoted_count"], 1)

    def test_unbackticked_prose_is_a_statement_not_a_quotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "claim.md"
            doc.write_text("An mx-smi pre-check found no process.\n", encoding="utf-8")
            completed = run(["--quoted-file", str(doc)])
            self.assertEqual(completed.returncode, 0)
            result = json.loads(completed.stdout)
            hits = [hit for hit in result["hits"] if hit["file"].endswith("claim.md")]
            self.assertTrue(hits)
            self.assertTrue(all(hit["classification"] == "statement" for hit in hits), hits)

    def test_historical_file_is_counted_separately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "old_status.md"
            doc.write_text("An mx-smi pre-check found no process.\n", encoding="utf-8")
            completed = run(["--historical-file", str(doc)])
            self.assertEqual(completed.returncode, 0)
            result = json.loads(completed.stdout)
            hits = [hit for hit in result["hits"] if hit["file"].endswith("old_status.md")]
            self.assertTrue(hits)
            self.assertTrue(all(hit["classification"] == "historical" for hit in hits), hits)

    def test_audit_does_not_import_gpu_modules(self) -> None:
        tree = ast.parse(AUDIT.read_text(encoding="utf-8"))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        for forbidden in {"torch", "numpy", "sglang", "mctlassEx"}:
            self.assertNotIn(forbidden, roots)


if __name__ == "__main__":
    unittest.main()
