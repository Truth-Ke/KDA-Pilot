#!/usr/bin/env python3
"""Re-verify the Gate 0 citations against local source trees and recorded evidence.

This tool is CPU-only and stdlib-only. It reads local git repositories and text
files; it does not import SGLang, touch a GPU, contact a service, or modify any
source tree. It answers one question: do the hashes and cited constructs in the
Gate 0 documents still reproduce from the local trees and the recorded probe
outputs?

What it proves:
- each local source file has the expected worktree hash and HEAD-blob hash;
- each cited construct is present at the recorded anchor;
- the recorded deployment evidence contains the expected hashes and symbols;
- the documented provenance exceptions (worktree versus HEAD, mcoplib release
  versus deployment dist-info) are present.

What it does not prove:
- that the local tree equals the deployed container beyond the recorded hashes;
- that a deployment binary contains a callable kernel;
- anything about GPU behavior, performance, or correctness.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXIT_OK = 0
EXIT_MISMATCH = 2
EXIT_MISSING = 3


def sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_git(repo: Path, args: list[str]) -> tuple[int, bytes, bytes]:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def normalize_snippet(lines: list[str]) -> bytes:
    trimmed = [line.rstrip() for line in lines]
    while trimmed and not trimmed[0]:
        trimmed.pop(0)
    while trimmed and not trimmed[-1]:
        trimmed.pop()
    return "\n".join(trimmed).encode("utf-8")


def find_anchor(lines: list[str], anchor: dict[str, Any]) -> dict[str, Any]:
    text = anchor["text"]
    after = anchor.get("after")
    start_index = 0
    if after is not None:
        for index, line in enumerate(lines):
            if after in line:
                start_index = index
                break
        else:
            return {"found": False, "reason": f"preceding anchor not found: {after!r}"}

    window_end = len(lines)
    max_distance = anchor.get("max_distance")
    if max_distance is not None:
        window_end = min(len(lines), start_index + int(max_distance) + 1)

    for index in range(start_index, window_end):
        if text in lines[index]:
            snippet = normalize_snippet(lines[index : index + 1])
            return {
                "found": True,
                "line": index + 1,
                "snippet_sha256": sha256_bytes(snippet),
                "snippet": snippet.decode("utf-8"),
            }
    return {"found": False, "reason": f"anchor not found: {text!r}"}


def check_source_entry(entry: dict[str, Any], repos: dict[str, Path], task_root: Path) -> dict[str, Any]:
    repo = repos[entry["repo"]]
    path = repo / entry["path"]
    row: dict[str, Any] = {
        "id": entry["id"],
        "kind": "source",
        "repo": str(repo),
        "path": entry["path"],
        "expected_worktree_sha256": entry["expected_worktree_sha256"],
        "expected_head_sha256": entry.get("expected_head_sha256"),
        "anchors": [],
        "status": "match",
    }
    if entry.get("provenance_exception"):
        row["provenance_exception"] = entry["provenance_exception"]

    if not path.is_file():
        row["status"] = "missing_file"
        row["error"] = f"file not found: {path}"
        return row

    actual_worktree = sha256_file(path)
    row["actual_worktree_sha256"] = actual_worktree
    if actual_worktree != entry["expected_worktree_sha256"]:
        row["status"] = "mismatch"
        row["error"] = "worktree hash mismatch"

    status_exit, status_out, _ = run_git(repo, ["status", "--short", "--", entry["path"]])
    row["git_status_short"] = status_out.decode("utf-8", "replace").strip().splitlines()
    row["git_status_exit"] = status_exit

    expected_head = entry.get("expected_head_sha256")
    if expected_head is not None:
        head_exit, head_out, head_err = run_git(repo, ["show", f"HEAD:{entry['path']}"])
        if head_exit != 0:
            row["status"] = "mismatch"
            row["error"] = f"HEAD blob unavailable: {head_err.decode('utf-8', 'replace').strip()}"
            row["actual_head_sha256"] = None
        else:
            actual_head = sha256_bytes(head_out)
            row["actual_head_sha256"] = actual_head
            if actual_head != expected_head:
                row["status"] = "mismatch"
                row["error"] = "HEAD-blob hash mismatch"
        row["head_skew"] = row.get("actual_head_sha256") != row["actual_worktree_sha256"]

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for anchor in entry.get("anchors", []):
        result = find_anchor(lines, anchor)
        result["id"] = anchor["id"]
        result["text"] = anchor["text"]
        row["anchors"].append(result)
        if not result["found"]:
            if row["status"] == "match":
                row["status"] = "missing_anchor"
            row.setdefault("errors", [])
            if isinstance(row.get("error"), str):
                row["errors"].append(row["error"])
                row.pop("error", None)
            row["errors"].append(f"anchor {anchor['id']!r} not found")

    if row["status"] == "match" and row.get("errors"):
        row["status"] = "mismatch"
    return row


def check_recorded_entry(entry: dict[str, Any], task_root: Path) -> dict[str, Any]:
    path = task_root / entry["path"]
    row: dict[str, Any] = {
        "id": entry["id"],
        "kind": "recorded",
        "path": entry["path"],
        "locally_verifiable": False,
        "expect_contains": entry["expect_contains"],
        "status": "recorded_match",
    }
    if not path.is_file():
        row["status"] = "missing_file"
        row["error"] = f"evidence file not found: {path}"
        return row

    text = path.read_text(encoding="utf-8", errors="replace")
    missing = [item for item in entry["expect_contains"] if item not in text]
    row["sha256"] = sha256_file(path)
    row["missing_items"] = missing
    if missing:
        row["status"] = "recorded_mismatch"
    return row


def check_provenance(fact: dict[str, Any], repos: dict[str, Path], task_root: Path) -> dict[str, Any]:
    row: dict[str, Any] = {"id": fact["id"], "status": "match"}
    if "repo" in fact:
        repo = repos[fact["repo"]]
        code, out, err = run_git(repo, ["rev-parse", "HEAD"])
        if code != 0:
            row["status"] = "missing"
            row["error"] = err.decode("utf-8", "replace").strip()
            return row
        actual = out.decode().strip()
        row["actual_head"] = actual
        row["expected_head"] = fact.get("expect_head")
        if fact.get("expect_head") and actual != fact["expect_head"]:
            row["status"] = "mismatch"
        if fact.get("expect_absent_commit"):
            commit = fact["expect_absent_commit"]
            present_code, _, _ = run_git(repo, ["cat-file", "-e", f"{commit}^{{commit}}"])
            row["absent_commit"] = commit
            row["absent_commit_present"] = present_code == 0
            if present_code == 0:
                row["status"] = "mismatch"
    if "task_expect_branch" in fact:
        code, out, err = run_git(task_root, ["rev-parse", "--abbrev-ref", "HEAD"])
        actual_branch = out.decode().strip() if code == 0 else None
        row["actual_branch"] = actual_branch
        row["expected_branch"] = fact["task_expect_branch"]
        if actual_branch != fact["task_expect_branch"]:
            row["status"] = "mismatch"
            row["error"] = err.decode("utf-8", "replace").strip()
    if "task_expect_base_ref" in fact:
        code, out, err = run_git(task_root, ["rev-parse", fact["task_expect_base_ref"]])
        actual_base = out.decode().strip() if code == 0 else None
        row["actual_base_commit"] = actual_base
        row["expected_base_commit"] = fact.get("task_expect_base_commit")
        if code != 0 or actual_base != fact.get("task_expect_base_commit"):
            row["status"] = "mismatch"
            row["error"] = err.decode("utf-8", "replace").strip()
    return row


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Gate 0 local evidence verification",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Spec: `{result['spec']}`",
        f"- Overall: **{result['overall']}** (exit {result['exit_code']})",
        "",
        "This check is CPU-only. It reproduces the Gate 0 hashes and citations from",
        "the local source trees and the recorded deployment evidence. It does not",
        "prove that the deployment binary contains a callable kernel, and it does",
        "not use a GPU or a service.",
        "",
        "## Source entries",
        "",
        "| id | status | worktree sha256 | expected | head skew | anchors |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        anchors = ", ".join(
            f"{anchor['id']}@{anchor.get('line', '?')}" if anchor.get("found") else f"{anchor['id']}=MISSING"
            for anchor in row.get("anchors", [])
        )
        lines.append(
            f"| {row['id']} | {row['status']} | `{row.get('actual_worktree_sha256', '-')}` | "
            f"`{row['expected_worktree_sha256']}` | {row.get('head_skew', '-')} | {anchors} |"
        )
    lines.extend(
        [
            "",
            "## Recorded deployment evidence",
            "",
            "| id | status | sha256 | missing items |",
            "|---|---|---|---|",
        ]
    )
    for row in result["recorded"]:
        lines.append(
            f"| {row['id']} | {row['status']} | `{row.get('sha256', '-')}` | {row.get('missing_items', [])} |"
        )
    lines.extend(["", "## Provenance facts", "", "| id | status | details |", "|---|---|---|"])
    for row in result["provenance"]:
        details = {key: value for key, value in row.items() if key not in {"id", "status"}}
        lines.append(f"| {row['id']} | {row['status']} | `{json.dumps(details, sort_keys=True)}` |")
    if result["errors"]:
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- `{error}`" for error in result["errors"])
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    task_root = Path(spec["repos"]["task"]).resolve()
    repos = {
        name: (task_root / value).resolve() if not Path(value).is_absolute() else Path(value)
        for name, value in spec["repos"].items()
        if name != "task"
    }

    rows = [check_source_entry(entry, repos, task_root) for entry in spec.get("entries", [])]
    recorded = [check_recorded_entry(entry, task_root) for entry in spec.get("recorded_evidence", [])]
    provenance = [check_provenance(fact, repos, task_root) for fact in spec.get("provenance_facts", [])]

    errors: list[str] = []
    exit_code = EXIT_OK
    for row in rows:
        if row["status"] == "missing_file":
            errors.append(f"{row['id']}: missing file: {row['error']}")
            exit_code = max(exit_code, EXIT_MISSING)
        elif row["status"] == "missing_anchor":
            errors.append(f"{row['id']}: missing anchor(s): {row.get('errors', [])}")
            exit_code = max(exit_code, EXIT_MISSING)
        elif row["status"] == "mismatch":
            errors.append(f"{row['id']}: {row['error']}")
            exit_code = max(exit_code, EXIT_MISMATCH)
    for row in recorded:
        if row["status"] == "missing_file":
            errors.append(f"{row['id']}: missing recorded evidence: {row['error']}")
            exit_code = max(exit_code, EXIT_MISSING)
        elif row["status"] == "recorded_mismatch":
            errors.append(f"{row['id']}: recorded evidence missing {row['missing_items']}")
            exit_code = max(exit_code, EXIT_MISMATCH)
    for row in provenance:
        if row["status"] != "match":
            errors.append(f"{row['id']}: provenance {row['status']}: {row.get('error', '')}")
            exit_code = max(exit_code, EXIT_MISMATCH)

    result = {
        "schema": "kda-gate0-verification-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "spec": str(args.spec),
        "overall": "PASS" if exit_code == EXIT_OK else "FAIL",
        "exit_code": int(exit_code),
        "rows": rows,
        "recorded": recorded,
        "provenance": provenance,
        "errors": errors,
        "normalization": spec.get("normalization"),
        "limitations": [
            "CPU-only local check; no GPU, service, or vendor contact.",
            "The deployment binary is not present locally; its claims are checked only against the recorded probe summary.",
            "A hash match does not prove that a callable kernel exists in the deployment wheel.",
        ],
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_markdown(result), encoding="utf-8")

    if not args.quiet:
        print(json.dumps({"overall": result["overall"], "exit_code": result["exit_code"], "errors": errors}, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
