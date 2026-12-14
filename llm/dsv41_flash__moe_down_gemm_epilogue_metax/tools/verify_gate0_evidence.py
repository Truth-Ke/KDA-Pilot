#!/usr/bin/env python3
"""Re-verify the Gate 0 citations against local source trees and recorded evidence.

This tool is CPU-only and stdlib-only. It reads local git repositories and text
files; it does not import SGLang, touch a GPU, contact a service, or modify any
source tree. It answers one question: do the hashes and cited constructs in the
Gate 0 documents still reproduce from the local trees and the recorded probe
outputs?

What it proves:
- each local source file has the expected worktree hash and HEAD-blob hash;
- each cited construct is present at the recorded line;
- the recorded deployment evidence contains the expected hashes and symbols;
- the documented provenance exceptions (worktree versus HEAD, mcoplib release
  versus deployment dist-info) are present and machine-checked.

What it does not prove:
- that the local tree equals the deployed container beyond the recorded hashes;
- that a deployment binary contains a callable kernel;
- anything about GPU behavior, performance, or correctness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXIT_OK = 0
EXIT_MISMATCH = 2
EXIT_MISSING = 3

STATUS_MATCH = "match"
STATUS_MISMATCH = "mismatch"
STATUS_UNVERIFIABLE = "unverifiable"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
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


def git_text(repo: Path, args: list[str]) -> tuple[int, str, str]:
    code, out, err = run_git(repo, args)
    return code, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


def normalize_snippet(lines: list[str]) -> bytes:
    trimmed = [line.rstrip() for line in lines]
    while trimmed and not trimmed[0]:
        trimmed.pop(0)
    while trimmed and not trimmed[-1]:
        trimmed.pop()
    return "\n".join(trimmed).encode("utf-8")


def add_error(row: dict[str, Any], kind: str, message: str, exit_code: int) -> None:
    row.setdefault("errors", []).append(f"[{kind}] {message}")
    if row.get("status") == STATUS_MATCH or row.get("status") is None:
        row["status"] = STATUS_MISMATCH
    if not row.get("failure_kind"):
        row["failure_kind"] = kind
    row["exit_code"] = max(int(row.get("exit_code", EXIT_OK)), exit_code)


def find_anchor(lines: list[str], anchor: dict[str, Any]) -> dict[str, Any]:
    text = anchor["text"]
    expected_line = anchor.get("expected_line")
    if expected_line is not None:
        expected_line = int(expected_line)
        if expected_line < 1 or expected_line > len(lines):
            return {
                "found": False,
                "expected_line": expected_line,
                "failure_kind": "out_of_range",
                "reason": f"expected line {expected_line} is outside 1..{len(lines)}",
            }
        line_text = lines[expected_line - 1]
        if text not in line_text:
            return {
                "found": False,
                "expected_line": expected_line,
                "failure_kind": "line_mismatch",
                "reason": f"expected text {text!r} is not on line {expected_line}",
                "actual_line_text": line_text,
            }
        if anchor.get("after") is not None:
            after = anchor["after"]
            max_distance = int(anchor.get("max_distance", 10))
            start = max(0, expected_line - 1 - max_distance)
            context = "\n".join(lines[start:expected_line])
            if after not in context:
                return {
                    "found": False,
                    "expected_line": expected_line,
                    "failure_kind": "after_missing",
                    "reason": f"preceding anchor {after!r} is not within {max_distance} lines before line {expected_line}",
                }
        snippet = normalize_snippet([line_text])
        return {
            "found": True,
            "expected_line": expected_line,
            "found_line": expected_line,
            "span": [expected_line, expected_line],
            "snippet_sha256": sha256_bytes(snippet),
            "snippet": snippet.decode("utf-8"),
        }

    after = anchor.get("after")
    start_index = 0
    if after is not None:
        for index, line in enumerate(lines):
            if after in line:
                start_index = index
                break
        else:
            return {"found": False, "failure_kind": "after_missing", "reason": f"preceding anchor not found: {after!r}"}
    window_end = len(lines)
    max_distance = anchor.get("max_distance")
    if max_distance is not None:
        window_end = min(len(lines), start_index + int(max_distance) + 1)
    for index in range(start_index, window_end):
        if text in lines[index]:
            snippet = normalize_snippet([lines[index]])
            return {
                "found": True,
                "found_line": index + 1,
                "span": [index + 1, index + 1],
                "snippet_sha256": sha256_bytes(snippet),
                "snippet": snippet.decode("utf-8"),
            }
    return {"found": False, "failure_kind": "missing_anchor", "reason": f"anchor not found: {text!r}"}


def check_source_entry(
    entry: dict[str, Any],
    repos: dict[str, Path],
    task_root: Path,
    task_head: str,
) -> dict[str, Any]:
    repo = repos[entry["repo"]]
    path = repo / entry["path"]
    task_head_status = ""
    code, out, _ = git_text(task_root, ["status", "--short"])
    if code == 0:
        task_head_status = out.strip()
    row: dict[str, Any] = {
        "id": entry["id"],
        "kind": "source",
        "repo_root": str(repo),
        "path": entry["path"],
        "task_head_commit": task_head,
        "task_worktree_status": task_head_status.splitlines(),
        "expected_worktree_sha256": entry["expected_worktree_sha256"],
        "expected_head_sha256": entry.get("expected_head_sha256"),
        "recorded_deployment_hash": entry.get("recorded_deployment_hash"),
        "recorded_in": entry.get("recorded_in", []),
        "reproduction_command": entry.get("reproduction_command", "").format(repo=repo, path=entry["path"]),
        "status": STATUS_MATCH,
        "failure_kind": None,
        "errors": [],
        "exit_code": EXIT_OK,
        "anchors": [],
    }
    head_code, head_out, _ = git_text(repo, ["rev-parse", "HEAD"])
    row["repo_head_commit"] = head_out.strip() if head_code == 0 else None
    if entry.get("provenance_exception"):
        row["provenance_exception"] = entry["provenance_exception"]

    if not path.is_file():
        add_error(row, "missing_file", f"file not found: {path}", EXIT_MISSING)
        return row

    actual_worktree = sha256_file(path)
    row["actual_worktree_sha256"] = actual_worktree
    if actual_worktree != entry["expected_worktree_sha256"]:
        add_error(
            row,
            "hash_mismatch",
            f"worktree hash mismatch: expected {entry['expected_worktree_sha256']}, got {actual_worktree}",
            EXIT_MISMATCH,
        )

    status_code, status_out, _ = run_git(repo, ["status", "--short", "--", entry["path"]])
    row["git_status_short"] = status_out.decode("utf-8", "replace").strip().splitlines()
    row["git_status_exit"] = status_code

    expected_head = entry.get("expected_head_sha256")
    if expected_head is not None:
        head_code, head_out_bytes, head_err = run_git(repo, ["show", f"HEAD:{entry['path']}"])
        if head_code != 0:
            row["actual_head_sha256"] = None
            add_error(
                row,
                "head_blob_missing",
                f"HEAD blob unavailable: {head_err.decode('utf-8', 'replace').strip()}",
                EXIT_MISSING,
            )
        else:
            actual_head = sha256_bytes(head_out_bytes)
            row["actual_head_sha256"] = actual_head
            if actual_head != expected_head:
                add_error(
                    row,
                    "head_hash_mismatch",
                    f"HEAD-blob hash mismatch: expected {expected_head}, got {actual_head}",
                    EXIT_MISMATCH,
                )
        row["head_skew"] = row.get("actual_head_sha256") != row.get("actual_worktree_sha256")

    recorded_hash = entry.get("recorded_deployment_hash")
    if recorded_hash:
        row["deployment_hash_matches_worktree"] = recorded_hash == row.get("actual_worktree_sha256")
        row["deployment_hash_matches_head"] = recorded_hash == row.get("actual_head_sha256")
        row["deployment_hash_matches_expected"] = recorded_hash == entry["expected_worktree_sha256"]
        if not row["deployment_hash_matches_worktree"]:
            add_error(
                row,
                "deployment_hash_mismatch",
                f"recorded deployment hash {recorded_hash} does not match the worktree hash",
                EXIT_MISMATCH,
            )
        for recorded_in in entry.get("recorded_in", []):
            recorded_path = task_root / recorded_in
            if not recorded_path.is_file():
                add_error(row, "missing_recorded_file", f"recorded evidence not found: {recorded_in}", EXIT_MISSING)
                continue
            if recorded_hash not in recorded_path.read_text(encoding="utf-8", errors="replace"):
                add_error(
                    row,
                    "recorded_hash_missing",
                    f"recorded hash not found in {recorded_in}",
                    EXIT_MISMATCH,
                )

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for anchor in entry.get("anchors", []):
        result = find_anchor(lines, anchor)
        result["id"] = anchor["id"]
        result["text"] = anchor["text"]
        row["anchors"].append(result)
        if not result["found"]:
            add_error(
                row,
                result.get("failure_kind", "missing_anchor"),
                f"anchor {anchor['id']!r} failed: {result.get('reason', 'unknown')}",
                EXIT_MISSING if result.get("failure_kind") in {"out_of_range", "missing_anchor", "after_missing"} else EXIT_MISMATCH,
            )
    return row


def check_recorded_artifact(entry: dict[str, Any], task_root: Path) -> dict[str, Any]:
    path = task_root / entry["recorded_in"]
    row: dict[str, Any] = {
        "id": entry["id"],
        "kind": "recorded_artifact",
        "path": entry["path"],
        "recorded_in": entry["recorded_in"],
        "expected_sha256": entry.get("expected_sha256"),
        "locally_verifiable": bool(entry.get("locally_verifiable", False)),
        "reproduction_command": entry.get("reproduction_command", ""),
        "status": STATUS_UNVERIFIABLE,
        "failure_kind": None,
        "errors": [],
        "exit_code": EXIT_OK,
    }
    if not path.is_file():
        row["status"] = STATUS_MISMATCH
        add_error(row, "missing_recorded_file", f"recorded evidence not found: {path}", EXIT_MISSING)
        return row

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if "recorded_line" in entry:
        start = int(entry["recorded_line"])
        end = start
    else:
        start, end = (int(value) for value in entry.get("recorded_span", [0, 0]))
    row["recorded_line"] = entry.get("recorded_line")
    row["recorded_span"] = entry.get("recorded_span")
    if start < 1 or end > len(lines) or start > end:
        row["status"] = STATUS_MISMATCH
        add_error(
            row,
            "out_of_range",
            f"recorded line/span {start}..{end} is outside 1..{len(lines)}",
            EXIT_MISSING,
        )
        return row

    snippet_lines = lines[start - 1 : end]
    snippet = normalize_snippet(snippet_lines)
    row["snippet_sha256"] = sha256_bytes(snippet)
    row["snippet"] = snippet.decode("utf-8")
    missing = [item for item in entry.get("expect_contains", []) if item not in snippet.decode("utf-8")]
    row["missing_items"] = missing
    if missing:
        row["status"] = STATUS_MISMATCH
        row["recorded_match"] = False
        add_error(row, "recorded_mismatch", f"recorded artifact missing {missing}", EXIT_MISMATCH)
    else:
        row["recorded_match"] = True
        row["status"] = STATUS_UNVERIFIABLE
    return row


def check_recorded_entry(entry: dict[str, Any], task_root: Path) -> dict[str, Any]:
    path = task_root / entry["path"]
    row: dict[str, Any] = {
        "id": entry["id"],
        "kind": "recorded",
        "path": entry["path"],
        "locally_verifiable": False,
        "expect_contains": entry["expect_contains"],
        "status": STATUS_MATCH,
        "errors": [],
        "exit_code": EXIT_OK,
    }
    if not path.is_file():
        row["status"] = STATUS_MISMATCH
        add_error(row, "missing_recorded_file", f"evidence file not found: {path}", EXIT_MISSING)
        return row
    text = path.read_text(encoding="utf-8", errors="replace")
    missing = [item for item in entry["expect_contains"] if item not in text]
    row["sha256"] = sha256_file(path)
    row["missing_items"] = missing
    if missing:
        row["status"] = STATUS_MISMATCH
        add_error(row, "recorded_mismatch", f"recorded evidence missing {missing}", EXIT_MISMATCH)
    return row


def check_provenance(fact: dict[str, Any], repos: dict[str, Path], task_root: Path) -> dict[str, Any]:
    row: dict[str, Any] = {"id": fact["id"], "status": STATUS_MATCH, "errors": [], "exit_code": EXIT_OK}
    if "repo" in fact:
        repo = repos[fact["repo"]]
        code, out, err = git_text(repo, ["rev-parse", "HEAD"])
        if code != 0:
            row["status"] = STATUS_MISMATCH
            add_error(row, "missing_repo", err.strip(), EXIT_MISSING)
            return row
        actual = out.strip()
        row["actual_head"] = actual
        row["expected_head"] = fact.get("expect_head")
        if fact.get("expect_head") and actual != fact["expect_head"]:
            add_error(row, "provenance_head_mismatch", f"expected {fact['expect_head']}, got {actual}", EXIT_MISMATCH)
        if fact.get("expect_absent_commit"):
            commit = fact["expect_absent_commit"]
            present_code, _, _ = run_git(repo, ["cat-file", "-e", f"{commit}^{{commit}}"])
            row["absent_commit"] = commit
            row["absent_commit_present"] = present_code == 0
            if present_code == 0:
                add_error(row, "provenance_absent_commit_present", f"commit {commit} unexpectedly exists", EXIT_MISMATCH)

    if "evidence_path" in fact:
        path = task_root / fact["evidence_path"]
        row["evidence_path"] = fact["evidence_path"]
        row["classification"] = fact.get("classification")
        if not path.is_file():
            add_error(row, "missing_recorded_file", f"evidence file not found: {path}", EXIT_MISSING)
        else:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            found_line = None
            for index, line in enumerate(lines, start=1):
                if fact["expect_text"] in line:
                    found_line = index
                    break
            row["expect_text"] = fact["expect_text"]
            row["found_line"] = found_line
            if found_line is None:
                add_error(row, "provenance_text_missing", f"{fact['expect_text']!r} not found in evidence", EXIT_MISMATCH)
            else:
                snippet = normalize_snippet([lines[found_line - 1]])
                row["snippet_sha256"] = sha256_bytes(snippet)
                row["snippet"] = snippet.decode("utf-8")

    if "path" in fact and "repo" in fact:
        repo = repos[fact["repo"]]
        path = fact["path"]
        numstat_code, numstat_out, numstat_err = git_text(repo, ["diff", "--cached", "--numstat", "--", path])
        if numstat_code != 0:
            add_error(row, "staged_diff_missing", numstat_err.strip(), EXIT_MISSING)
        else:
            row["staged_diff_numstat_raw"] = numstat_out.strip()
            parts = numstat_out.strip().split()
            if len(parts) >= 2 and all(part.isdigit() for part in parts[:2]):
                row["staged_diff_numstat"] = [int(parts[0]), int(parts[1])]
                if row["staged_diff_numstat"] != fact.get("expect_numstat", row["staged_diff_numstat"]):
                    add_error(
                        row,
                        "staged_diff_numstat_mismatch",
                        f"expected {fact.get('expect_numstat')}, got {row['staged_diff_numstat']}",
                        EXIT_MISMATCH,
                    )
            else:
                add_error(row, "staged_diff_numstat_unparsed", f"could not parse {numstat_out!r}", EXIT_MISMATCH)
        diff_code, diff_out, diff_err = git_text(repo, ["diff", "--cached", "--", path])
        if diff_code != 0:
            add_error(row, "staged_diff_missing", diff_err.strip(), EXIT_MISSING)
        else:
            row["staged_diff"] = diff_out
            row["staged_diff_sha256"] = sha256_bytes(diff_out.encode("utf-8"))
            added_lines = [
                line[1:]
                for line in diff_out.splitlines()
                if line.startswith("+") and not line.startswith("+++")
            ]
            row["staged_diff_added_lines"] = added_lines
            expected_added = fact.get("expect_added_lines", [])
            normalized_added = [" ".join(line.split()) for line in added_lines]
            normalized_expected = [" ".join(line.split()) for line in expected_added]
            expected_count = fact.get("expect_numstat", [len(normalized_expected), 0])[0]
            missing_added = [expected for expected in normalized_expected if not any(expected in actual for actual in normalized_added)]
            if len(normalized_added) != int(expected_count) or missing_added:
                add_error(
                    row,
                    "staged_diff_lines_mismatch",
                    f"expected {expected_count} added line(s) containing {expected_added}, got {added_lines}",
                    EXIT_MISMATCH,
                )

    if "base_commit" in fact:
        repo_root_code, repo_root_out, _ = git_text(task_root, ["rev-parse", "--show-toplevel"])
        prefix_code, prefix_out, _ = git_text(task_root, ["rev-parse", "--show-prefix"])
        if repo_root_code != 0 or prefix_code != 0:
            add_error(row, "initial_tree_path_error", "cannot resolve repository root or prefix", EXIT_MISSING)
        else:
            repo_root = Path(repo_root_out.strip())
            prefix = prefix_out.strip()
            row["repo_root"] = str(repo_root)
            row["task_prefix"] = prefix
            absent_dirs = fact.get("absent_dirs", [])
            row["absent_dirs"] = {}
            for directory in absent_dirs:
                code, out, err = git_text(repo_root, ["ls-tree", "-r", "--name-only", "--full-name", fact["base_commit"], "--", f"{prefix}{directory}"])
                if code != 0:
                    add_error(row, "initial_tree_error", f"cannot read {directory} at {fact['base_commit']}: {err.strip()}", EXIT_MISSING)
                    continue
                present = bool(out.strip())
                row["absent_dirs"][directory] = {"present": present, "entries": out.strip().splitlines()}
                if present:
                    add_error(row, "initial_tree_dir_present", f"{directory} already exists at {fact['base_commit']}", EXIT_MISMATCH)
            code, docs_base, docs_base_err = git_text(repo_root, ["ls-tree", "-r", "--name-only", "--full-name", fact["base_commit"], "--", f"{prefix}docs"])
            if code != 0:
                add_error(row, "initial_tree_error", f"cannot read docs at {fact['base_commit']}: {docs_base_err.strip()}", EXIT_MISSING)
                row["docs_present_at_base"] = None
            else:
                row["docs_present_at_base"] = bool(docs_base.strip())
            if fact.get("expect_docs_absent_at_base") and row["docs_present_at_base"]:
                add_error(row, "initial_tree_docs_present", f"docs exists at {fact['base_commit']}", EXIT_MISMATCH)
            code, docs_commit_out, docs_commit_err = git_text(repo_root, ["ls-tree", "-r", "--name-only", "--full-name", fact["docs_commit"], "--", f"{prefix}docs"])
            if code != 0:
                add_error(row, "initial_tree_error", f"cannot read docs at {fact['docs_commit']}: {docs_commit_err.strip()}", EXIT_MISSING)
                row["docs_present_at_docs_commit"] = None
            else:
                row["docs_present_at_docs_commit"] = bool(docs_commit_out.strip())
            if fact.get("expect_docs_present_at_docs_commit") and not row["docs_present_at_docs_commit"]:
                add_error(row, "initial_tree_docs_missing", f"docs missing at {fact['docs_commit']}", EXIT_MISMATCH)
            head_code, head_out, _ = git_text(task_root, ["rev-parse", "HEAD"])
            branch_code, branch_out, _ = git_text(task_root, ["rev-parse", "--abbrev-ref", "HEAD"])
            row["task_head_commit"] = head_out.strip() if head_code == 0 else None
            row["task_branch"] = branch_out.strip() if branch_code == 0 else None
            status_code, status_out, _ = git_text(task_root, ["status", "--short"])
            row["task_worktree_status"] = status_out.strip().splitlines() if status_code == 0 else None

    if "task_expect_branch" in fact:
        code, out, err = git_text(task_root, ["rev-parse", "--abbrev-ref", "HEAD"])
        actual_branch = out.strip() if code == 0 else None
        row["actual_branch"] = actual_branch
        row["expected_branch"] = fact["task_expect_branch"]
        if actual_branch != fact["task_expect_branch"]:
            add_error(row, "branch_mismatch", err.strip(), EXIT_MISMATCH)
    if "task_expect_base_ref" in fact:
        code, out, err = git_text(task_root, ["rev-parse", fact["task_expect_base_ref"]])
        actual_base = out.strip() if code == 0 else None
        row["actual_base_commit"] = actual_base
        row["expected_base_commit"] = fact.get("task_expect_base_commit")
        if code != 0 or actual_base != fact.get("task_expect_base_commit"):
            add_error(row, "base_commit_mismatch", err.strip(), EXIT_MISMATCH)
    return row


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Gate 0 local evidence verification",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Run command: `{result['run_command']}`",
        f"- Spec: `{result['spec']}`",
        f"- Overall: **{result['overall']}** (exit {result['exit_code']})",
        f"- Content SHA-256 (excluding `generated_at`): `{result['content_sha256']}`",
        "",
        "This check is CPU-only. It reproduces the Gate 0 hashes and citations from",
        "the local source trees and the recorded deployment evidence. It does not",
        "prove that the deployment binary contains a callable kernel, and it does",
        "not use a GPU or a service.",
        "",
        "## Source entries",
        "",
        "| id | status | repo HEAD | worktree sha256 | expected | head skew | deployment match (worktree/head) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['id']} | {row['status']} | `{str(row.get('repo_head_commit'))[:12]}` | "
            f"`{row.get('actual_worktree_sha256', '-')}` | `{row['expected_worktree_sha256']}` | "
            f"{row.get('head_skew', '-')} | {row.get('deployment_hash_matches_worktree', '-')}/"
            f"{row.get('deployment_hash_matches_head', '-')} |"
        )
    lines.extend(["", "## Anchors", "", "| entry | anchor | status | expected line | found line | snippet sha256 |", "|---|---|---|---|---|---|"])
    for row in result["rows"]:
        for anchor in row.get("anchors", []):
            status = "match" if anchor.get("found") else "FAIL"
            lines.append(
                f"| {row['id']} | {anchor['id']} | {status} | {anchor.get('expected_line', '-')} | "
                f"{anchor.get('found_line', '-')} | `{anchor.get('snippet_sha256', '-')}` |"
            )
    lines.extend(["", "## Commands", ""])
    for row in result["rows"]:
        lines.append(f"- `{row['id']}`: `{row['reproduction_command']}`")
    lines.extend(
        [
            "",
            "## Recorded deployment artifacts",
            "",
            "| id | status | recorded match | recorded in | line/span | expected sha256 | snippet sha256 |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for row in result["recorded_artifacts"]:
        span = row.get("recorded_line") or row.get("recorded_span") or "-"
        lines.append(
            f"| {row['id']} | {row['status']} | {row.get('recorded_match', '-')} | `{row['recorded_in']}` | "
            f"{span} | `{row.get('expected_sha256', '-')}` | `{row.get('snippet_sha256', '-')}` |"
        )
    lines.extend(["", "## Recorded evidence", "", "| id | status | sha256 | missing items |", "|---|---|---|---|"])
    for row in result["recorded_evidence"]:
        lines.append(f"| {row['id']} | {row['status']} | `{row.get('sha256', '-')}` | {row.get('missing_items', [])} |")
    lines.extend(["", "## Provenance facts", "", "| id | status | details |", "|---|---|---|"])
    for row in result["provenance"]:
        details = {key: value for key, value in row.items() if key not in {"id", "status", "errors", "exit_code", "staged_diff"}}
        lines.append(f"| {row['id']} | {row['status']} | `{json.dumps(details, sort_keys=True)}` |")
    staged = [row for row in result["provenance"] if row.get("staged_diff")]
    if staged:
        lines.extend(["", "## Staged diff (fused_moe_triton_kernels.py)", "", "```diff", staged[0]["staged_diff"].rstrip(), "```", ""])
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
    parser.add_argument("--task-root", type=Path, default=None)
    parser.add_argument("--repo", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    task_root = Path(args.task_root).resolve() if args.task_root else Path(spec["repos"]["task"]).resolve()
    repos = {
        name: (task_root / value).resolve() if not Path(value).is_absolute() else Path(value)
        for name, value in spec["repos"].items()
        if name != "task"
    }
    for override in args.repo:
        if "=" not in override:
            parser.error(f"--repo expects NAME=PATH, got {override!r}")
        name, value = override.split("=", 1)
        repos[name] = Path(value).resolve()

    head_code, head_out, _ = git_text(task_root, ["rev-parse", "HEAD"])
    task_head = head_out.strip() if head_code == 0 else None

    rows = [check_source_entry(entry, repos, task_root, task_head) for entry in spec.get("entries", [])]
    recorded_artifacts = [check_recorded_artifact(entry, task_root) for entry in spec.get("recorded_artifacts", [])]
    recorded = [check_recorded_entry(entry, task_root) for entry in spec.get("recorded_evidence", [])]
    provenance = [check_provenance(fact, repos, task_root) for fact in spec.get("provenance_facts", [])]

    errors: list[str] = []
    exit_code = EXIT_OK
    for row in [*rows, *recorded_artifacts, *recorded, *provenance]:
        for error in row.get("errors", []):
            errors.append(f"{row['id']}: {error}")
        exit_code = max(exit_code, int(row.get("exit_code", EXIT_OK)))
        if row.get("status") == STATUS_MISMATCH and not row.get("failure_kind"):
            row["failure_kind"] = "mismatch"

    result: dict[str, Any] = {
        "schema": "kda-gate0-verification-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_command": " ".join(sys.argv),
        "spec": str(args.spec),
        "overall": "PASS" if exit_code == EXIT_OK else "FAIL",
        "exit_code": int(exit_code),
        "rows": rows,
        "recorded_artifacts": recorded_artifacts,
        "recorded_evidence": recorded,
        "provenance": provenance,
        "errors": errors,
        "normalization": spec.get("normalization"),
        "limitations": [
            "CPU-only local check; no GPU, service, or vendor contact.",
            "The deployment binary is not present locally; its claims are checked only against the recorded probe summary.",
            "A hash match does not prove that a callable kernel exists in the deployment wheel.",
        ],
    }
    content = dict(result)
    content.pop("generated_at", None)
    content.pop("content_sha256", None)
    result["content_sha256"] = sha256_bytes(json.dumps(content, sort_keys=True).encode("utf-8"))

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
