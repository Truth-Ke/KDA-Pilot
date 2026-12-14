#!/usr/bin/env python3
"""Tests for the Gate 0 local evidence verifier.

The tests run the verifier as a subprocess with the real spec and mutated
fixtures. They are CPU-only and use the Python standard library only.
"""

from __future__ import annotations

import ast
import copy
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
    command = [sys.executable, str(VERIFIER), "--spec", str(spec_path)]
    if extra_args:
        command.extend(extra_args)
    return subprocess.run(command, cwd=str(TASK_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def load_spec() -> dict:
    return json.loads(SPEC.read_text(encoding="utf-8"))


def write_spec(spec: dict, directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def entry_by_id(spec: dict, entry_id: str) -> dict:
    for entry in spec["entries"]:
        if entry["id"] == entry_id:
            return entry
    raise KeyError(entry_id)


def provenance_by_id(spec: dict, fact_id: str) -> dict:
    for fact in spec["provenance_facts"]:
        if fact["id"] == fact_id:
            return fact
    raise KeyError(fact_id)


class Gate0EvidenceVerifierTests(unittest.TestCase):
    def test_real_spec_passes_and_records_full_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "manifest.json"
            completed = run_verifier(SPEC, ["--json-out", str(out)])
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["overall"], "PASS")
            self.assertEqual(result["errors"], [])
            rows = {row["id"]: row for row in result["rows"]}
            patch_row = rows["mx_fused_moe_triton_kernels_py"]
            self.assertEqual(patch_row["pinned_blob_sha256"], "e10aa7a44b6e9e561dfd8d023826e2d901cb98dbc47c0ca7cb0e103b6b0c5e65")
            self.assertEqual(patch_row["reconstructed_sha256"], "528dd238763a71d2205792f18a63ceb671c5e3e167b64d30796d15cd90c944cf")
            self.assertTrue(patch_row["deployment_reproduced_from_pinned_commit"])
            self.assertTrue(patch_row["current_worktree_drift"])
            self.assertTrue(patch_row["deployment_hash_matches_reconstructed"])
            self.assertFalse(patch_row["deployment_hash_matches_current_worktree"])
            self.assertIn("kernel_key: str", patch_row["anchors"][0]["snippet"])
            self.assertIn("provenance_exception", rows["mcoplib_moe_sum_reduce_cu"])
            self.assertTrue(all(row["deployment_reproduced_from_pinned_commit"] for row in result["rows"]))
            self.assertIn("recorded_in", patch_row)
            self.assertIn("reproduction_command", patch_row)
            self.assertIn("repo_head_commit", patch_row)
            self.assertIn("task_head_commit", patch_row)
            artifacts = {row["id"]: row for row in result["recorded_artifacts"]}
            self.assertTrue(artifacts["deploy_libmctlassex"]["recorded_match"])
            self.assertEqual(artifacts["deploy_libmctlassex"]["status"], "unverifiable")
            self.assertIn("*_combine_*", artifacts["deploy_xcore1000_inventory"]["snippet"])
            self.assertIn("GemmMaskedGroupedCombine", artifacts["deploy_arch3_combine_inventory"]["snippet"])
            provenance = {row["id"]: row for row in result["provenance"]}
            staged = provenance["staged_diff_kernel_key"]
            self.assertEqual(staged["status"], "match")
            self.assertEqual(staged["staged_diff_numstat"], [2, 0])
            self.assertEqual(len(staged["staged_diff_added_lines"]), 2)
            initial = provenance["initial_tree"]
            self.assertEqual(initial["status"], "match")
            self.assertFalse(initial["docs_present_at_base"])
            self.assertTrue(initial["docs_present_at_docs_commit"])
            for directory, info in initial["absent_dirs"].items():
                self.assertFalse(info["present"], directory)
            dist = provenance["deployment_dist_info"]
            self.assertEqual(dist["status"], "match")
            self.assertIsNotNone(dist["found_line"])
            self.assertEqual(dist["classification"], "source-consistent-binary-unverified")

    def test_flipped_hash_fails_with_named_entry(self) -> None:
        spec = load_spec()
        entry_by_id(spec, "mx_fused_moe_py")["expected_worktree_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "bad_hash.json"))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("mx_fused_moe_py", completed.stdout)
            self.assertIn("deployment_reproduction_failed", completed.stdout)
            self.assertNotIn("Traceback", completed.stderr)

    def test_missing_anchor_fails(self) -> None:
        spec = load_spec()
        entry_by_id(spec, "mx_fused_moe_py")["anchors"][0]["text"] = "THIS ANCHOR DOES NOT EXIST"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "bad_anchor.json"))
            self.assertIn(completed.returncode, (2, 3), completed.stdout + completed.stderr)
            self.assertIn("mx_fused_moe_py", completed.stdout)
            self.assertIn("line_mismatch", completed.stdout)
            self.assertNotIn("Traceback", completed.stderr)

    def test_out_of_range_citation_fails(self) -> None:
        spec = load_spec()
        entry_by_id(spec, "mx_fused_moe_py")["anchors"][0]["expected_line"] = 999999
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "out_of_range.json"))
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn("out_of_range", completed.stdout)
            self.assertNotIn("Traceback", completed.stderr)

    def test_missing_file_fails_and_is_not_skipped(self) -> None:
        spec = load_spec()
        entry_by_id(spec, "mx_fused_moe_py")["path"] = "python/sglang/this_file_does_not_exist.py"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "missing_file.json"))
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn("pinned_blob_missing", completed.stdout)

    def test_combined_hash_and_anchor_failure_does_not_traceback(self) -> None:
        spec = load_spec()
        entry = entry_by_id(spec, "mx_fused_moe_py")
        entry["expected_worktree_sha256"] = "0" * 64
        entry["anchors"][0]["text"] = "THIS ANCHOR DOES NOT EXIST"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "combined.json"))
            self.assertIn(completed.returncode, (2, 3), completed.stdout + completed.stderr)
            self.assertNotIn("Traceback", completed.stderr)
            self.assertIn("deployment_reproduction_failed", completed.stdout)
            self.assertIn("line_mismatch", completed.stdout)

    def test_recorded_artifact_mismatch_fails(self) -> None:
        spec = load_spec()
        spec["recorded_artifacts"][0]["expect_contains"][0] = "deadbeef"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "artifact_bad.json"))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("recorded_mismatch", completed.stdout)
            self.assertIn("deploy_libmctlassex", completed.stdout)

    def test_recorded_evidence_mismatch_fails(self) -> None:
        spec = load_spec()
        spec["recorded_evidence"][0]["expect_contains"].append("this-string-is-not-in-the-probe")
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "evidence_bad.json"))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("recorded_mismatch", completed.stdout)

    def test_provenance_mismatch_fails(self) -> None:
        spec = load_spec()
        provenance_by_id(spec, "mx_pinned_commit")["expect_object"] = "0" * 40
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "provenance_bad.json"))
            self.assertIn(completed.returncode, (2, 3), completed.stdout + completed.stderr)
            self.assertIn("provenance_object_missing", completed.stdout)

    def test_missing_staged_diff_fails(self) -> None:
        spec = load_spec()
        provenance_by_id(spec, "staged_diff_kernel_key")["recorded_staged_diff_path"] = "tools/fixtures/does_not_exist.patch"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "staged_missing.json"))
            self.assertIn(completed.returncode, (2, 3), completed.stdout + completed.stderr)
            self.assertIn("staged_diff", completed.stdout)

    def test_missing_initial_state_fails(self) -> None:
        spec = load_spec()
        provenance_by_id(spec, "initial_tree")["base_commit"] = "0" * 40
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "initial_missing.json"))
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn("initial_tree_error", completed.stdout)

    def test_missing_dist_info_fails(self) -> None:
        spec = load_spec()
        provenance_by_id(spec, "deployment_dist_info")["expect_text"] = "mcoplib: 9.9.9"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "dist_info_bad.json"))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("provenance_text_missing", completed.stdout)

    def test_cli_task_root_and_repo_overrides_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(
                SPEC,
                [
                    "--task-root",
                    str(TASK_ROOT),
                    "--repo",
                    f"mx={Path('/home/tk/work_new/metax_sglang')}",
                    "--repo",
                    f"mcoplib={Path('/home/tk/work_new/mcoplib-0.4.15')}",
                ],
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_verifier_does_not_import_gpu_or_framework_modules(self) -> None:
        tree = ast.parse(VERIFIER.read_text(encoding="utf-8"))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_roots.add(node.module.split(".")[0])
        for forbidden in {"torch", "numpy", "sglang", "mctlassEx"}:
            self.assertNotIn(forbidden, imported_roots)


if __name__ == "__main__":
    unittest.main()
