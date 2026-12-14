#!/usr/bin/env python3
"""Tests for the workload generator's task-root-anchored output default."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
TASK_ROOT = TOOLS_DIR.parent
GENERATOR = TOOLS_DIR / "generate_workloads.py"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import generate_workloads as generator


class GeneratorOutputTests(unittest.TestCase):
    def test_default_output_is_task_root_anchored(self) -> None:
        self.assertTrue(generator.DEFAULT_OUTPUT.is_absolute())
        self.assertEqual(generator.DEFAULT_OUTPUT, TASK_ROOT / "bench" / "workloads.json")

    def test_outside_cwd_run_reproduces_the_frozen_manifest(self) -> None:
        frozen = (TASK_ROOT / "bench" / "workloads.json").read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            output = cwd / "regenerated.json"
            completed = subprocess.run(
                [sys.executable, str(GENERATOR), "--output", str(output)],
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertTrue(output.is_file())
            self.assertEqual(output.read_bytes(), frozen)
            self.assertFalse((cwd / "bench" / "workloads.json").exists())


if __name__ == "__main__":
    unittest.main()
