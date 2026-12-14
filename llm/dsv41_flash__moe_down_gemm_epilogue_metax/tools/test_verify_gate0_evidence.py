#!/usr/bin/env python3
"""Tests for the Gate 0 local evidence verifier.

The tests run the verifier as a subprocess with the real spec and mutated
fixtures. They are CPU-only and use the Python standard library only.
"""

from __future__ import annotations

import ast
import copy
import hashlib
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


def real_checkouts_present() -> bool:
    try:
        repos = load_spec().get("repos", {})
    except (OSError, ValueError):
        return False
    roots = [repos.get(name) for name in ("mx", "mcoplib")]
    return all(isinstance(root, str) and Path(root).is_dir() for root in roots)


REAL_CHECKOUTS_PRESENT = real_checkouts_present()
SKIP_REAL_CHECKOUTS = "the recorded deployment checkouts are not present on this host"


def write_spec(spec: dict, directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def make_temp_git_repo(directory: Path) -> tuple[Path, str, str]:
    repo = directory / "repo"
    (repo / "python").mkdir(parents=True)
    content = b"def f():\n    return 1\n"
    (repo / "python" / "x.py").write_bytes(content)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Verifier Test"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "python/x.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()
    return repo, commit, hashlib.sha256(content).hexdigest()


def single_source_spec(repo: Path, commit: str, digest: str) -> dict:
    return {
        "schema": "kda-gate0-citations-v2",
        "purpose": "verifier missing-worktree regression",
        "repos": {"mx": str(repo), "pinned_commit": commit, "task": "."},
        "normalization": "raw bytes",
        "entries": [
            {
                "id": "mx_x",
                "kind": "source",
                "repo": "mx",
                "path": "python/x.py",
                "pinned_commit": commit,
                "expected_worktree_sha256": digest,
                "expected_head_sha256": digest,
                "expected_pinned_blob_sha256": digest,
                "recorded_deployment_hash": digest,
                "recorded_in": [],
                "reproduction_command": "sha256sum {path}",
                "anchors": [],
            }
        ],
        "recorded_artifacts": [],
        "recorded_evidence": [],
        "provenance_facts": [],
    }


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
    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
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

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_markdown_records_commands_paths_and_expected_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "manifest.json"
            md = Path(tmp) / "manifest.md"
            completed = run_verifier(SPEC, ["--json-out", str(out), "--md-out", str(md)])
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            result = json.loads(out.read_text(encoding="utf-8"))
            text = md.read_text(encoding="utf-8")
            self.assertIn("Overall: **PASS**", text)
            for row in result["rows"]:
                self.assertIn(row["reproduction_command"], text, row["id"])
                self.assertIn(row["expected_worktree_sha256"], text, row["id"])
                self.assertIn(row["expected_pinned_blob_sha256"], text, row["id"])
            for row in result["recorded_artifacts"]:
                self.assertIn(row["path"], text, row["id"])
                self.assertIn(row["reproduction_command"], text, row["id"])

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_flipped_hash_fails_with_named_entry(self) -> None:
        spec = load_spec()
        entry = entry_by_id(spec, "mx_fused_moe_py")
        entry["expected_worktree_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "bad_hash.json"))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("mx_fused_moe_py", completed.stdout)
            self.assertIn(entry["path"], completed.stdout)
            self.assertIn("deployment_reproduction_failed", completed.stdout)
            self.assertNotIn("Traceback", completed.stderr)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_missing_anchor_fails(self) -> None:
        spec = load_spec()
        entry_by_id(spec, "mx_fused_moe_py")["anchors"][0]["text"] = "THIS ANCHOR DOES NOT EXIST"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "bad_anchor.json"))
            self.assertIn(completed.returncode, (2, 3), completed.stdout + completed.stderr)
            self.assertIn("mx_fused_moe_py", completed.stdout)
            self.assertIn("line_mismatch", completed.stdout)
            self.assertNotIn("Traceback", completed.stderr)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_out_of_range_citation_fails(self) -> None:
        spec = load_spec()
        entry_by_id(spec, "mx_fused_moe_py")["anchors"][0]["expected_line"] = 999999
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "out_of_range.json"))
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn("out_of_range", completed.stdout)
            self.assertNotIn("Traceback", completed.stderr)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_missing_file_fails_and_is_not_skipped(self) -> None:
        spec = load_spec()
        entry_by_id(spec, "mx_fused_moe_py")["path"] = "python/sglang/this_file_does_not_exist.py"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "missing_file.json"))
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn("pinned_blob_missing", completed.stdout)

    def test_missing_worktree_file_fails_even_when_pinned_blob_reconstructs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, commit, digest = make_temp_git_repo(Path(tmp))
            (repo / "python" / "x.py").unlink()
            spec = single_source_spec(repo, commit, digest)
            spec_path = write_spec(spec, Path(tmp), "worktree_missing.json")
            out = Path(tmp) / "result.json"
            completed = run_verifier(spec_path, ["--json-out", str(out)])
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertNotIn("Traceback", completed.stderr)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertNotEqual(result["overall"], "PASS")
            row = result["rows"][0]
            self.assertTrue(row["current_worktree_missing"])
            self.assertTrue(row["deployment_reproduced_from_pinned_commit"])
            self.assertEqual(row["failure_kind"], "worktree_missing")
            self.assertTrue(any(error.startswith("[worktree_missing]") for error in row["errors"]))

    def test_missing_worktree_file_can_be_allowed_with_a_recorded_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, commit, digest = make_temp_git_repo(Path(tmp))
            (repo / "python" / "x.py").unlink()
            spec = single_source_spec(repo, commit, digest)
            spec["entries"][0]["allow_missing_worktree"] = True
            spec["entries"][0]["worktree_missing_reason"] = "worktree copy is not task-owned"
            spec_path = write_spec(spec, Path(tmp), "worktree_missing_allowed.json")
            out = Path(tmp) / "result.json"
            completed = run_verifier(spec_path, ["--json-out", str(out)])
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            result = json.loads(out.read_text(encoding="utf-8"))
            row = result["rows"][0]
            self.assertTrue(row["worktree_missing_allowed"])
            self.assertEqual(row["worktree_missing_reason"], "worktree copy is not task-owned")

    def test_allow_missing_worktree_without_reason_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, commit, digest = make_temp_git_repo(Path(tmp))
            (repo / "python" / "x.py").unlink()
            spec = single_source_spec(repo, commit, digest)
            spec["entries"][0]["allow_missing_worktree"] = True
            spec_path = write_spec(spec, Path(tmp), "worktree_missing_no_reason.json")
            completed = run_verifier(spec_path)
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn("worktree_missing_reason_missing", completed.stdout)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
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

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_recorded_artifact_mismatch_fails(self) -> None:
        spec = load_spec()
        spec["recorded_artifacts"][0]["expect_contains"][0] = "deadbeef"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "artifact_bad.json"))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("recorded_mismatch", completed.stdout)
            self.assertIn("deploy_libmctlassex", completed.stdout)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_recorded_evidence_mismatch_fails(self) -> None:
        spec = load_spec()
        spec["recorded_evidence"][0]["expect_contains"].append("this-string-is-not-in-the-probe")
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "evidence_bad.json"))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("recorded_mismatch", completed.stdout)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_provenance_mismatch_fails(self) -> None:
        spec = load_spec()
        provenance_by_id(spec, "mx_pinned_commit")["expect_object"] = "0" * 40
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "provenance_bad.json"))
            self.assertIn(completed.returncode, (2, 3), completed.stdout + completed.stderr)
            self.assertIn("provenance_object_missing", completed.stdout)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_missing_staged_diff_fails(self) -> None:
        spec = load_spec()
        provenance_by_id(spec, "staged_diff_kernel_key")["recorded_staged_diff_path"] = "tools/fixtures/does_not_exist.patch"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "staged_missing.json"))
            self.assertIn(completed.returncode, (2, 3), completed.stdout + completed.stderr)
            self.assertIn("staged_diff", completed.stdout)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_missing_initial_state_fails(self) -> None:
        spec = load_spec()
        provenance_by_id(spec, "initial_tree")["base_commit"] = "0" * 40
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "initial_missing.json"))
            self.assertEqual(completed.returncode, 3, completed.stdout + completed.stderr)
            self.assertIn("initial_tree_error", completed.stdout)

    @unittest.skipUnless(REAL_CHECKOUTS_PRESENT, SKIP_REAL_CHECKOUTS)
    def test_missing_dist_info_fails(self) -> None:
        spec = load_spec()
        provenance_by_id(spec, "deployment_dist_info")["expect_text"] = "mcoplib: 9.9.9"
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_verifier(write_spec(spec, Path(tmp), "dist_info_bad.json"))
            self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
            self.assertIn("provenance_text_missing", completed.stdout)

    def test_cli_task_root_and_repo_overrides_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, commit, digest = make_temp_git_repo(Path(tmp))
            spec = single_source_spec(repo, commit, digest)
            spec["repos"]["mx"] = str(Path(tmp) / "spec-recorded-mx-that-does-not-exist")
            spec_path = write_spec(spec, Path(tmp), "override.json")
            out = Path(tmp) / "result.json"
            completed = run_verifier(
                spec_path,
                ["--task-root", str(repo), "--repo", f"mx={repo}", "--json-out", str(out)],
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            result = json.loads(out.read_text(encoding="utf-8"))
            row = result["rows"][0]
            self.assertEqual(row["repo_root"], str(repo.resolve()))
            self.assertEqual(row["task_head_commit"], commit)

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
