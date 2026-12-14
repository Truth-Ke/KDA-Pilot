#!/usr/bin/env python3
"""Assert that every NV:/MX: source citation in the audit docs has a check row.

Reads docs/gap_matrix.md, docs/handoff.md and the two dossiers, extracts every
`NV:` / `MX:` (and combined `NV/MX:`) source-path citation, and matches it to a
row in docs/verification_log.md by (tree, basename). Elided paths are matched by
basename because the tree is explicit. Pathless ellipsis citations are reported
as errors: they must be expanded so the claim is machine-checkable.

Exit 0 = 100% coverage; exit 1 = uncovered citations or pathless tokens.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
CITED_DOCS = [
    DOCS / "gap_matrix.md",
    DOCS / "handoff.md",
    DOCS / "dossier_moe_down_gemm_sum_epilogue.md",
    DOCS / "dossier_prefill_consume_candidate_scan.md",
]
LOG = DOCS / "verification_log.md"
EVIDENCE = DOCS / "evidence_index.md"

# NV: path.ext[:lines] / MX: path.ext[:lines] / NV/MX: path.ext[:lines]
CITE_RE = re.compile(
    r"(?<![A-Za-z])(NV|MX)(/MX)?:\s*`?([A-Za-z0-9_./~-]+\.[A-Za-z0-9_]+)"
    r"(?::[0-9][0-9/,-]*)?`?"
)
# A citation that elides the path entirely: `NV: ...:715-728`
PATHLESS_RE = re.compile(r"(?<![A-Za-z])(NV|MX)(/MX)?:\s*`?\.\.\.:[0-9]")

# Verification-log row: | # | area | tree | `file` | ...
ROW_RE = re.compile(r"^\|\s*\d+\s*\|\s*([^|]*)\|\s*([^|]*)\|\s*`([^`]+)`\s*\|")

SOURCE_EXTS = {".py", ".cuh", ".cu", ".h", ".hpp", ".cc", ".cpp"}
HASH_ROW_RE = re.compile(r"^\| (NV|MX|mcoplib) \| `([^`]+)` \| `([0-9a-f]{64})` \|")


def basename(path: str) -> str:
    return path.rstrip("/").split("/")[-1].lstrip(".")


def main() -> int:
    text = ""
    per_file = {}
    for doc in CITED_DOCS:
        if not doc.exists():
            print(f"ERROR: missing cited doc {doc}", file=sys.stderr)
            return 1
        body = doc.read_text(encoding="utf-8")
        per_file[doc.name] = body
        text += body + "\n"

    citations: set[tuple[str, str]] = set()
    pathless: list[str] = []
    for m in PATHLESS_RE.finditer(text):
        pathless.append(m.group(0))

    for m in CITE_RE.finditer(text):
        tree, combined, path = m.group(1), m.group(2), m.group(3)
        ext = Path(path).suffix
        if ext not in SOURCE_EXTS:
            continue
        trees = [tree] + (["MX"] if combined else [])
        for t in trees:
            citations.add((t, basename(path)))

    if not LOG.exists():
        print(f"ERROR: missing verification log {LOG}", file=sys.stderr)
        return 1
    covered: set[tuple[str, str]] = set()
    for line in LOG.read_text(encoding="utf-8").splitlines():
        m = ROW_RE.match(line)
        if not m:
            continue
        tree_field, path = m.group(2).strip(), m.group(3).strip()
        if tree_field == "fs":
            continue
        trees = ["NV", "MX"] if tree_field == "NV/MX" else [tree_field]
        for t in trees:
            if t in {"NV", "MX", "MC"}:
                covered.add((t, basename(path)))

    uncovered = sorted(citations - covered)

    # AC-1: every cited source must also have a pinned sha256 row.
    hashed: set[tuple[str, str]] = set()
    if not EVIDENCE.exists():
        print(f"ERROR: missing evidence index {EVIDENCE}", file=sys.stderr)
        return 1
    for line in EVIDENCE.read_text(encoding="utf-8").splitlines():
        m = HASH_ROW_RE.match(line)
        if not m:
            continue
        tree = "MC" if m.group(1) == "mcoplib" else m.group(1)
        hashed.add((tree, basename(m.group(2))))
    unhashed = sorted({(t, b) for t, b in citations if (t, b) not in hashed})
    print(f"cited source keys: {len(citations)}")
    print(f"verification-log source keys: {len(covered)}")
    print(f"covered: {len(citations) - len(uncovered)}")
    print(f"hashed: {len(citations) - len(unhashed)}")

    if pathless:
        print("\nPATHLESS citations (expand to a real path):", file=sys.stderr)
        for p in pathless:
            print(f"  {p}", file=sys.stderr)
    if uncovered:
        print("\nUNCOVERED citations (tree, basename):", file=sys.stderr)
        for t, b in uncovered:
            print(f"  {t}: {b}", file=sys.stderr)

    if unhashed:
        print("\nUNHASHED citations (no sha256 row in evidence_index.md):", file=sys.stderr)
        for t, b in unhashed:
            print(f"  {t}: {b}", file=sys.stderr)
    if pathless or uncovered or unhashed:
        return 1
    print("CITATION_COVERAGE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
