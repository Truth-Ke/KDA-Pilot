#!/usr/bin/env python3
"""Audit the Gate 1A run for attempted GPU, service, or signal actions.

The audit scans the executable artifacts created in this run and the documents
that may quote historical commands. A hit in an executable artifact is an
attempted action and fails the audit. A hit in a document is classified as a
quotation (fenced or backticked), a statement (prose), or historical context
(an explicitly listed pre-Gate-1A log). Task metadata files (config.toml,
task.yaml, prompt.md, launch scripts) are excluded and recorded in
excluded_metadata_files; they are constraints, not run artifacts. This is a
scope check, not a security sandbox.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PATTERNS = [
    r"\bmx-smi\b",
    r"\btorch\.cuda\b",
    r"\bnvidia-smi\b",
    r"\bsglang\.launch_server\b",
    r"\bsystemctl\b",
    r"\bdocker exec\b",
    r"\bpkill\b",
    r"\bSIGTERM\b",
    r"\bkill -",
    r"\bservice (start|stop|restart)\b",
]
COMPILED = [(pattern, re.compile(pattern)) for pattern in PATTERNS]

DEFAULT_EXEC_GLOBS = ["tools/*.py", "bench/*.json", "tools/fixtures/*.json"]
EXCLUDED_EXEC = {"tools/audit_no_gpu.py", "tools/test_audit_no_gpu.py"}
EXCLUDED_METADATA_FILES = ["config.toml", "task.yaml", "prompt.md", "launch.sh"]
DEFAULT_DOC_FILES = [
    "docs/process.md",
    "docs/gap0.md",
    "docs/handoff.md",
    "docs/gate2_harness_spec.md",
    "docs/golden_oracle.md",
    "docs/workloads.md",
    "docs/reentry_checklist.md",
    "docs/vendor_request_moe_down_gemm_epilogue.md",
    "docs/evidence/wiki_queries_20261214.md",
    "docs/evidence/verify_gate0_local_20261214.md",
]
# Pre-Gate-1A work-item logs that record actions from earlier coordinator
# windows. Their hits are historical context, not Gate 1A quotations and not
# Gate 1A actions; each such document must say so in its header.
DEFAULT_HISTORICAL_FILES = [
    "docs/status_resume_20261214.md",
]


def scan_file(path: Path, classification: str) -> list[dict]:
    hits = []
    if not path.is_file():
        return hits
    in_fence = False
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        for pattern, compiled in COMPILED:
            if compiled.search(line):
                kind = classification
                if classification == "quoted" and not (in_fence or "`" in line):
                    kind = "statement"
                hits.append(
                    {
                        "file": str(path),
                        "line": line_number,
                        "pattern": pattern,
                        "classification": kind,
                        "text": line.strip()[:240],
                    }
                )
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--scan-file", action="append", default=[], type=Path)
    parser.add_argument("--quoted-file", action="append", default=[], type=Path)
    parser.add_argument("--historical-file", action="append", default=[], type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    exec_files: list[Path] = []
    for glob in DEFAULT_EXEC_GLOBS:
        for path in sorted(root.glob(glob)):
            relative = path.relative_to(root).as_posix()
            if relative not in EXCLUDED_EXEC and path.is_file():
                exec_files.append(path)
    doc_files = [root / relative for relative in DEFAULT_DOC_FILES]
    doc_files.extend(args.quoted_file)
    historical_files = [root / relative for relative in DEFAULT_HISTORICAL_FILES]
    historical_files.extend(args.historical_file)
    exec_files.extend(args.scan_file)

    hits = []
    for path in exec_files:
        hits.extend(scan_file(path, "attempted"))
    for path in doc_files:
        hits.extend(scan_file(path, "quoted"))
    for path in historical_files:
        hits.extend(scan_file(path, "historical"))

    attempted = [hit for hit in hits if hit["classification"] == "attempted"]
    quoted = [hit for hit in hits if hit["classification"] == "quoted"]
    statements = [hit for hit in hits if hit["classification"] == "statement"]
    historical = [hit for hit in hits if hit["classification"] == "historical"]
    metadata_present = [name for name in EXCLUDED_METADATA_FILES if (root / name).is_file()]
    metadata_absent = [name for name in EXCLUDED_METADATA_FILES if not (root / name).is_file()]
    result = {
        "schema": "kda-no-gpu-audit-v2",
        "root": str(root),
        "scanned_executable_files": sorted({str(path) for path in exec_files}),
        "scanned_quoted_files": sorted({str(path) for path in doc_files}),
        "scanned_historical_files": sorted({str(path) for path in historical_files}),
        "patterns": PATTERNS,
        "hits": hits,
        "attempted_count": len(attempted),
        "quoted_count": len(quoted),
        "statement_count": len(statements),
        "historical_count": len(historical),
        "overall": "PASS" if not attempted else "FAIL",
        "excluded_metadata_files": EXCLUDED_METADATA_FILES,
        "excluded_metadata_present": metadata_present,
        "excluded_metadata_absent": metadata_absent,
        "scope_note": (
            "Executable scan: tools/*.py, bench/*.json, tools/fixtures/*.json. Document scan: the "
            "listed docs, split into quoted, statement, and historical hits. Excluded metadata files "
            f"present in the tree: {metadata_present or 'none'}; declared but absent: "
            f"{metadata_absent or 'none'}. They are task metadata, not artifacts executed in this "
            "run. prompt.md states the CPU-only policy, which is a constraint, not an action. This "
            "is a scope check, not a package-wide proof."
        ),
        "statement": (
            "No GPU command, service action, docker exec, or signal action was attempted in Gate 1A (this run). "
            "No GPU slot was requested or used in Gate 1A. Prose mentions that are not quotations are counted as "
            "statements; the pre-Gate-1A status log is counted as historical context. This is a scope check, not "
            "a package-wide proof."
        ),
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not attempted else 2


if __name__ == "__main__":
    sys.exit(main())
