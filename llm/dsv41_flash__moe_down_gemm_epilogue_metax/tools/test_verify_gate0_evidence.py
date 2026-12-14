#!/usr/bin/env python3
"""Tests for the Gate 0 local evidence verifier.

The tests run the verifier as a subprocess with a real spec and three mutated
fixtures. They are CPU-only and use the Python standard library only.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parent.parent
VERIFIER = TASK_ROOT / "tools" / "verify_gate0_evidence.py"
SPEC = TASK_ROOT / "tools" / "gate0_citations.json"


def run_verifier(spec_path: Path, extra_args: list[str] | None = None) -> subprocess.CompletedProcess:
    command = [
        sys.executable,
        str(VERIFIER),
        "--spec",
        str(spec_path),
    ]
    if extra_args:
        command.extend(extra_args)
    return subprocess.run(command, cwd=str(TASK_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def load_spec() -> dict:
    return json.loads(SPEC.read_text(encoding="utf-8"))


def write_spec(spec: dict, directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


class Gate0EvidenceVerifierTests(unittest.TestCase):
    def test_real_spec_passes_and_records_exceptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "manifest.json"
            completed = run_verifier(SPEC, ["--json-out", str(out)])
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["overall"], "PASS")
            self.assertEqual(result["errors"], [])
            rows = {row["id"]: row for row in result["rows"]}
            self.assertTrue(rows["mx_fused_moe_triton_kernels_py"]["head_skew"])
            self.assertIn("provenance_exception", rows["mx_fused_moe_triton_kernels_py"])
            self.assertIn("provenance_exception", rows["mcoplib_moe_sum_reduce_cu"])
            provenance = {row["id"]: row for row in result["provenance"]}
            self.assertFalse(provenance["mcoplib_head"]["absent_commit_present"])
            self.assertEqual(provenance["mcoplib_head"]["status"], "match")

    def test_flipped_hash_fails_with_named_entry(self) -> None:
        spec = load_spec()
        spec["entries"][0]["expected_worktree_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = write_spec(spec, Path(tmp), "bad_hash.json")
            completed = run_verifier(spec_path)
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn(spec["entries"][0]["id"], completed.stdout)
            self.assertIn("worktree hash mismatch", completed.stdout)

    def test_missing_anchor_fails(self) -> None:
        spec = load_spec()
        spec["entries"][0]["anchors"][0]["text"] = "THIS ANCHOR DOES NOT EXIST"
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = write_spec(spec, Path(tmp), "bad_anchor.json")
            completed = run_verifier(spec_path)
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn(spec["entries"][0]["id"], completed.stdout)
            self.assertIn("missing anchor", completed.stdout)

    def test_missing_file_fails_and_is_not_skipped(self) -> None:
        spec = load_spec()
        spec["entries"][0]["path"] = "python/sglang/this_file_does_not_exist.py"
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = write_spec(spec, Path(tmp), "missing_file.json")
            completed = run_verifier(spec_path)
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn("missing file", completed.stdout)

    def test_verifier_does_not_import_gpu_or_framework_modules(self) -> None:
        source = VERIFIER.read_text(encoding="utf-8")
        forbidden = ["import torch", "import numpy", "import sglang", "import mctlassEx"]
        for token in forbidden:
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
