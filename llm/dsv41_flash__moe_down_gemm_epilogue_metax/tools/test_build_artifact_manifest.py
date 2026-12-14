#!/usr/bin/env python3
"""Tests for the artifact-manifest aggregate and the process-log exclusion."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
TASK_ROOT = TOOLS_DIR.parent
BUILDER = TOOLS_DIR / "build_artifact_manifest.py"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_artifact_manifest as builder


def synthetic_payload() -> dict:
    return {
        "schema": "kda-artifact-manifest-v1",
        "generated_at": "2026-12-14T00:00:00+00:00",
        "content_sha256": "old",
        "files": [
            {"path": "docs/process.md", "sha256": "a" * 64, "size": 10},
            {"path": "tools/example.py", "sha256": "b" * 64, "size": 20},
        ],
        "scope": "synthetic",
    }


class AggregatePayloadTests(unittest.TestCase):
    def test_process_log_hash_does_not_move_the_aggregate(self) -> None:
        payload = synthetic_payload()
        before = builder.aggregate_payload(payload)
        changed = copy.deepcopy(payload)
        changed["files"][0]["sha256"] = "c" * 64
        after = builder.aggregate_payload(changed)
        self.assertEqual(before, after)

    def test_normal_file_hash_moves_the_aggregate(self) -> None:
        payload = synthetic_payload()
        before = builder.aggregate_payload(payload)
        changed = copy.deepcopy(payload)
        changed["files"][1]["sha256"] = "d" * 64
        after = builder.aggregate_payload(changed)
        self.assertNotEqual(before, after)

    def test_written_files_retain_both_entries(self) -> None:
        payload = synthetic_payload()
        written = [entry["path"] for entry in payload["files"]]
        self.assertIn("docs/process.md", written)
        self.assertIn("tools/example.py", written)
        aggregate = builder.aggregate_payload(payload)
        self.assertNotIn("docs/process.md", [entry["path"] for entry in aggregate["files"]])
        self.assertIn("tools/example.py", [entry["path"] for entry in aggregate["files"]])

    def test_volatile_generation_fields_do_not_move_the_aggregate(self) -> None:
        payload = synthetic_payload()
        payload["current_head"] = "a" * 40
        payload["worktree_status"] = ["M docs/process.md"]
        before = builder.aggregate_payload(payload)
        changed = copy.deepcopy(payload)
        changed["current_head"] = "b" * 40
        changed["worktree_status"] = []
        self.assertEqual(before, builder.aggregate_payload(changed))

    def test_cited_audit_logs_do_not_move_the_aggregate(self) -> None:
        payload = synthetic_payload()
        payload["cited_audit_logs"] = [
            {"path": ".humanize/kernel-agent/codex_1.log", "sha256": "e" * 64, "size": 5}
        ]
        before = builder.aggregate_payload(payload)
        self.assertNotIn("cited_audit_logs", before)
        changed = copy.deepcopy(payload)
        changed["cited_audit_logs"][0]["sha256"] = "f" * 64
        self.assertEqual(before, builder.aggregate_payload(changed))
        removed = copy.deepcopy(payload)
        removed.pop("cited_audit_logs")
        self.assertEqual(before, builder.aggregate_payload(removed))


class BuilderIntegrationTests(unittest.TestCase):
    def test_rebuild_keeps_aggregate_when_process_log_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "tools").mkdir()
            (root / "docs" / "process.md").write_text("first process log\n", encoding="utf-8")
            (root / "tools" / "example.py").write_text("value = 1\n", encoding="utf-8")
            first_out = root / "first.json"
            second_out = root / "second.json"

            def build(out: Path) -> dict:
                completed = subprocess.run(
                    [sys.executable, str(BUILDER), "--root", str(root), "--out", str(out)],
                    cwd=str(TASK_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                return json.loads(out.read_text(encoding="utf-8"))

            first = build(first_out)
            (root / "docs" / "process.md").write_text("second process log\n", encoding="utf-8")
            second = build(second_out)
            self.assertEqual(first["content_sha256"], second["content_sha256"])
            first_files = {entry["path"]: entry["sha256"] for entry in first["files"]}
            second_files = {entry["path"]: entry["sha256"] for entry in second["files"]}
            self.assertIn("docs/process.md", first_files)
            self.assertIn("docs/process.md", second_files)
            self.assertNotEqual(first_files["docs/process.md"], second_files["docs/process.md"])
            self.assertEqual(first_files["tools/example.py"], second_files["tools/example.py"])

    def test_aggregate_recomputes_from_written_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "tools").mkdir()
            (root / "docs" / "process.md").write_text("log\n", encoding="utf-8")
            (root / "tools" / "example.py").write_text("value = 1\n", encoding="utf-8")
            out = root / "manifest.json"
            completed = subprocess.run(
                [sys.executable, str(BUILDER), "--root", str(root), "--out", str(out)],
                cwd=str(TASK_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            manifest = json.loads(out.read_text(encoding="utf-8"))
            import hashlib

            expected = hashlib.sha256(
                json.dumps(builder.aggregate_payload(manifest), sort_keys=True).encode("utf-8")
            ).hexdigest()
            self.assertEqual(manifest["content_sha256"], expected)
            self.assertIn("docs/process.md", [entry["path"] for entry in manifest["files"]])


if __name__ == "__main__":
    unittest.main()
