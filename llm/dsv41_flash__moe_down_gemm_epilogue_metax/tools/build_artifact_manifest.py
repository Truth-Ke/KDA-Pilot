#!/usr/bin/env python3
"""Build the Gate 1A artifact manifest.

Hashes every task deliverable and records the branch, base commit, current
HEAD, the initial dirty/untracked state, and the initial absence of bench/,
baseline/, solution/, and tools/. The manifest is a provenance index; it does
not claim that any artifact ran on a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATTERNS = [
    "tools/**/*.py",
    "tools/**/*.json",
    "tools/**/*.patch",
    "bench/**/*.json",
    "bench/**/*.txt",
    "docs/**/*.md",
    "docs/evidence/*.json",
    "config.toml",
    "task.yaml",
    "prompt.md",
]
EXCLUDE_SUFFIXES = {".pyc"}
EXCLUDE_PARTS = {"__pycache__", ".humanize"}
EXCLUDE_NAMES = {"artifact_manifest_20261214.json"}
CITED_LOG_GLOB = ".humanize/kernel-agent/codex_*.log"
PROCESS_LOG_PATH = "docs/process.md"


def aggregate_payload(payload: dict) -> dict:
    """Return the payload the content hash covers.

    The process log, the untracked cited audit logs, and the volatile
    generation fields are excluded from the aggregate (but the logs stay
    hashed in the manifest) so the aggregate is reproducible from tracked
    files and the log can record the final aggregate without invalidating it.
    Every tracked artifact hash still contributes to the aggregate.
    """
    excluded = {"generated_at", "content_sha256", "current_head", "worktree_status", "cited_audit_logs"}
    content = {key: value for key, value in payload.items() if key not in excluded}
    files = payload.get("files")
    if isinstance(files, list):
        content["files"] = [entry for entry in files if entry.get("path") != PROCESS_LOG_PATH]
    return content


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_text(repo: Path, args: list[str]) -> str:
    completed = subprocess.run(["git", "-C", str(repo), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    return completed.stdout.strip() if completed.returncode == 0 else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("docs/evidence/artifact_manifest_20261214.json"))
    args = parser.parse_args(argv)

    root = args.root.resolve()
    files = []
    for pattern in DEFAULT_PATTERNS:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if any(part in EXCLUDE_PARTS for part in relative.parts):
                continue
            if path.suffix in EXCLUDE_SUFFIXES:
                continue
            if path.name in EXCLUDE_NAMES:
                continue
            files.append(
                {
                    "path": relative.as_posix(),
                    "sha256": sha256_file(path),
                    "size": path.stat().st_size,
                }
            )
    files.sort(key=lambda item: item["path"])

    cited_logs = [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path),
            "size": path.stat().st_size,
            "tracked": False,
            "note": "raw Codex log retained for provenance; untracked by policy, hashed here",
        }
        for path in sorted(root.glob(CITED_LOG_GLOB))
        if path.is_file()
    ]

    base_commit = "57cf4dfd5294401ac8207bf5c86e857f031a24ff"
    repo_root = Path(git_text(root, ["rev-parse", "--show-toplevel"]))
    prefix = git_text(root, ["rev-parse", "--show-prefix"])
    absent_at_base = {}
    for directory in ("bench", "baseline", "solution", "tools"):
        entries = git_text(repo_root, ["ls-tree", "-r", "--name-only", "--full-name", base_commit, "--", f"{prefix}{directory}"])
        absent_at_base[directory] = {"present": bool(entries), "entries": entries.splitlines()}
    docs_at_base = git_text(repo_root, ["ls-tree", "-r", "--name-only", "--full-name", base_commit, "--", f"{prefix}docs"])
    docs_at_b4fceaa = git_text(repo_root, ["ls-tree", "-r", "--name-only", "--full-name", "b4fceaa", "--", f"{prefix}docs"])

    payload = {
        "schema": "kda-artifact-manifest-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "task": "dsv41_flash__moe_down_gemm_epilogue_metax",
        "mode": "cpu_only_gate1a",
        "branch": git_text(root, ["rev-parse", "--abbrev-ref", "HEAD"]),
        "base_branch": "kda-base/dsv41_flash__moe_down_gemm_epilogue_metax-20261213-234836-3115677",
        "base_commit": base_commit,
        "current_head": git_text(root, ["rev-parse", "HEAD"]),
        "worktree_status": git_text(root, ["status", "--short"]).splitlines(),
        "worktree_status_note": (
            "captured immediately before this manifest was written. All hashed package files were "
            "clean at that moment; the manifest excludes itself, so regenerating it does not appear "
            "as a modification in this recorded status."
        ),
        "current_head_note": (
            "current_head is the HEAD at manifest generation; the manifest is committed in the next "
            "commit and cannot hash itself. A regeneration after a commit therefore records the "
            "previous HEAD, and the manifest's own content hash cannot be embedded in a file the "
            "manifest hashes."
        ),
        "content_sha256_note": (
            "content_sha256 covers this payload excluding generated_at, content_sha256, current_head, "
            "worktree_status, the docs/process.md entry in files, and cited_audit_logs (untracked raw "
            "Codex logs, hashed for provenance but not part of the tracked package). Every file, "
            "including docs/process.md, remains individually hashed in files; cited_audit_logs remains "
            "hashed separately. The exclusions let a clean checkout reproduce the aggregate and the "
            "process log record it without changing it."
        ),
        "initial_state": {
            "docs_tracked_at_base": bool(docs_at_base),
            "docs_present_at_docs_commit_b4fceaa": bool(docs_at_b4fceaa),
            "absent_at_base": absent_at_base,
            "note": "docs/ was untracked at Gate 1A start; bench/, baseline/, solution/, and tools/ were absent from the base tree.",
        },
        "files": files,
        "cited_audit_logs": cited_logs,
        "scope": (
            "files lists every tracked Gate 1A deliverable under tools/, bench/, and docs/, plus "
            "prompt.md, task.yaml, and config.toml; it excludes this manifest itself (it cannot hash "
            "its own bytes). cited_audit_logs hashes the untracked raw Codex logs retained for "
            "provenance. .humanize/ round state and ephemeral caches are excluded."
        ),
        "statement": (
            "Every listed artifact is CPU-only. No GPU command, service action, vendor contact, kernel "
            "candidate, or benchmark was used in Gate 1A. No GPU slot was requested. The fixed.measured_* "
            "values are reported external provenance, not Gate 1A measurements."
        ),
    }
    content = aggregate_payload(payload)
    payload["content_sha256"] = hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
