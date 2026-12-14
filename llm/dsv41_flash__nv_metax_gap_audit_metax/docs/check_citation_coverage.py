#!/usr/bin/env python3
"""Assert that every NV:/MX:/NV/MX:/MX/NV: source citation resolves to an
exact audited path and has both a verification row and a pinned sha256 row.

Citations are read from docs/gap_matrix.md, docs/handoff.md and the two
dossiers. Each citation is resolved to a full tree-relative path:
- a full path (`kernels/ops/...`, `srt/...`) gets the `python/sglang/` prefix;
- an elided path (`.../dense_blocks.py`, `...fused_moe.py`) is resolved by
  suffix against the audited `NV_FILES`/`MX_FILES` arrays in
  `docs/collect_provenance.sh`; an ambiguous or unresolved elision fails.
Pathless ellipsis citations (`NV: ...:715-728`) are errors.

The resolved citation set is then intersected with the sha256 rows in
`docs/evidence_index.md`, so a cited audited path without a hash row fails the
gate independently of path resolution.

Coverage/hash keys are `(tree, full_path)`, not `(tree, basename)`, so
same-named files in different directories cannot mask a gap.

Exit 0 = exact-path coverage; exit 1 = any unresolved/ambiguous/uncovered or
unhashed citation.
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
PROVENANCE = DOCS / "collect_provenance.sh"

# NV: / MX: / NV/MX: / MX/NV: path.ext[:lines]
CITE_RE = re.compile(
    r"(?<![A-Za-z])(NV|MX)(/(?:MX|NV))?:\s*`?([A-Za-z0-9_./~-]+\.[A-Za-z0-9_]+)"
    r"(?::[0-9][0-9/,-]*)?`?"
)
# A citation that elides the path entirely: `NV: ...:715-728`
PATHLESS_RE = re.compile(r"(?<![A-Za-z])(NV|MX)(/(?:MX|NV))?:\s*`?\.\.\.:[0-9]")

# Verification-log row: | # | area | tree | `file` | ...
ROW_RE = re.compile(r"^\|\s*\d+\s*\|\s*([^|]*)\|\s*([^|]*)\|\s*`([^`]+)`\s*\|")

SOURCE_EXTS = {".py", ".cuh", ".cu", ".h", ".hpp", ".cc", ".cpp"}
HASH_ROW_RE = re.compile(r"^\| (NV|MX|mcoplib) \| `([^`]+)` \| `([0-9a-f]{64})` \|")


def load_known() -> dict[str, set[str]]:
    known: dict[str, set[str]] = {"NV": set(), "MX": set(), "MC": set()}
    for line in EVIDENCE.read_text(encoding="utf-8").splitlines():
        m = HASH_ROW_RE.match(line)
        if not m:
            continue
        tree = "MC" if m.group(1) == "mcoplib" else m.group(1)
        known[tree].add(m.group(2))
    return known


def load_audited() -> dict[str, set[str]]:
    """Parse the NV_FILES/MX_FILES arrays: the audited path universe."""
    text = PROVENANCE.read_text(encoding="utf-8")
    audited: dict[str, set[str]] = {"NV": set(), "MX": set(), "MC": set()}
    for tree, var in (("NV", "NV_FILES"), ("MX", "MX_FILES")):
        m = re.search(rf"^{var}=\(\n(.*?)^\)", text, re.S | re.M)
        if not m:
            raise SystemExit(f"ERROR: cannot parse {var} in {PROVENANCE}")
        for line in m.group(1).splitlines():
            path = line.strip()
            if path and not path.startswith("#"):
                audited[tree].add(path)
    return audited


def resolve(tree: str, raw: str, paths_by_tree: dict[str, set[str]]) -> tuple[str | None, str]:
    """Return (resolved_path, error)."""
    paths = paths_by_tree.get(tree, set())
    if raw.startswith("..."):
        suffix = raw[3:].lstrip("/")
        candidates = {p for p in paths if p == suffix or p.endswith("/" + suffix)}
        what = f"elided suffix {suffix!r}"
    else:
        full = raw if raw.startswith(("python/sglang/", "op/", "docs/")) else "python/sglang/" + raw
        if full in paths:
            return full, ""
        candidates = {p for p in paths if p == full or p.endswith("/" + full)}
        what = f"path {raw!r}"
    if len(candidates) == 1:
        return next(iter(candidates)), ""
    if not candidates:
        return None, f"unresolved {what} for {tree}"
    return None, f"ambiguous {what} for {tree}: {', '.join(sorted(candidates))}"


def main() -> int:
    text = ""
    for doc in CITED_DOCS:
        if not doc.exists():
            print(f"ERROR: missing cited doc {doc}", file=sys.stderr)
            return 1
        text += doc.read_text(encoding="utf-8") + "\n"

    if not LOG.exists() or not EVIDENCE.exists():
        print("ERROR: missing verification log or evidence index", file=sys.stderr)
        return 1

    known = load_known()
    audited = load_audited()
    if not audited["NV"] or not audited["MX"]:
        print("ERROR: empty NV_FILES/MX_FILES parse", file=sys.stderr)
        return 1
    citations: set[tuple[str, str]] = set()
    errors: list[str] = []
    pathless: list[str] = []

    for m in PATHLESS_RE.finditer(text):
        pathless.append(m.group(0))

    for m in CITE_RE.finditer(text):
        tree, combined, path = m.group(1), m.group(2), m.group(3)
        if Path(path).suffix not in SOURCE_EXTS:
            continue
        trees = [tree]
        other = combined.lstrip("/") if combined else None
        if other and other != tree:
            trees.append(other)
        for t in trees:
            resolved, err = resolve(t, path, audited)
            if resolved is None:
                errors.append(err)
            else:
                citations.add((t, resolved))

    covered: set[tuple[str, str]] = set()
    for line in LOG.read_text(encoding="utf-8").splitlines():
        m = ROW_RE.match(line)
        if not m:
            continue
        tree_field, path = m.group(2).strip(), m.group(3).strip()
        if tree_field == "fs" or Path(path).suffix not in SOURCE_EXTS:
            continue
        trees = ["NV", "MX"] if tree_field == "NV/MX" else [tree_field]
        for t in trees:
            if t in {"NV", "MX", "MC"}:
                covered.add((t, path))

    uncovered = sorted(citations - covered)
    hash_keys = {(t, p) for t, ps in known.items() for p in ps}
    hashed = set(citations) & hash_keys
    unhashed = sorted(citations - hashed)

    print(f"cited exact paths: {len(citations)}")
    print(f"verification-log exact paths: {len(covered)}")
    print(f"covered: {len(citations) - len(uncovered)}")
    print(f"hashed: {len(citations) - len(unhashed)}")

    if pathless:
        print("\nPATHLESS citations (expand to a real path):", file=sys.stderr)
        for p in pathless:
            print(f"  {p}", file=sys.stderr)
    if errors:
        print("\nUNRESOLVED/AMBIGUOUS citations:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
    if uncovered:
        print("\nUNCOVERED exact paths:", file=sys.stderr)
        for t, p in uncovered:
            print(f"  {t}: {p}", file=sys.stderr)
    if unhashed:
        print("\nUNHASHED exact paths (no sha256 row):", file=sys.stderr)
        for t, p in unhashed:
            print(f"  {t}: {p}", file=sys.stderr)

    if pathless or errors or uncovered or unhashed:
        return 1
    print("CITATION_COVERAGE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
