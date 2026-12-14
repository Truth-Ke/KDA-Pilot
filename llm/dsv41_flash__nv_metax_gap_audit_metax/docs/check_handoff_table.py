#!/usr/bin/env python3
"""Validate the handoff §1 owner-assignment table.

Requirements:
- five columns (header + separator + every data row);
- the header names exactly `gap / direction`, `type`, `status`,
  `owner / next action`, `rationale / boundary`;
- every data row has a non-empty owner/next-action cell (column 4) with no
  em-dash placeholder;
- every data row has a non-empty rationale cell (column 5);
- every GAP ID in `gap_matrix.md` §1 appears in the handoff table;
- cells are split escape-aware (`\\|` does not start a new column).

Exit 0 = OK; exit 1 = any violation.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent / "handoff.md"
MATRIX = Path(__file__).resolve().parent / "gap_matrix.md"
EXPECTED_HEADER = [
    "gap / direction",
    "type",
    "status",
    "owner / next action",
    "rationale / boundary",
]
GAP_ID_RE = re.compile(r"GAP-[A-Z]+-\d+")


def cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def parse_table(lines: list[str], heading: str, stop_at_heading: bool = True) -> list[tuple[int, list[str]]]:
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith(heading))
    except StopIteration:
        return []
    raw: list[tuple[int, str]] = []
    i = start + 1
    while i < len(lines) and not lines[i].startswith("|"):
        if stop_at_heading and lines[i].startswith("## "):
            return []
        i += 1
    while i < len(lines) and lines[i].startswith("|"):
        raw.append((i + 1, lines[i]))
        i += 1
    return [(n, cells(line)) for n, line in raw]


def matrix_gap_ids() -> set[str]:
    lines = MATRIX.read_text(encoding="utf-8").splitlines()
    ids: set[str] = set()
    for _, row in parse_table(lines, "## 1. Ranked unowned gaps"):
        if len(row) >= 2:
            m = GAP_ID_RE.search(row[1])
            if m:
                ids.add(m.group(0))
    return ids


def main() -> int:
    lines = DOC.read_text(encoding="utf-8").splitlines()
    table = parse_table(lines, "## 1. Owner assignments")
    if len(table) < 3:
        print("ERROR: §1 table not found or too short", file=sys.stderr)
        return 1

    errors: list[str] = []
    header = table[0][1]
    sep = table[1][1]
    if header != EXPECTED_HEADER:
        errors.append(f"line {table[0][0]}: header {header!r} != expected {EXPECTED_HEADER!r}")
    if len(sep) != 5:
        errors.append(f"line {table[1][0]}: separator has {len(sep)} columns, expected 5")

    data = table[2:]
    for lineno, row in data:
        if len(row) != 5:
            errors.append(f"line {lineno}: row has {len(row)} columns, expected 5")
            continue
        action, rationale = row[3], row[4]
        if not action or action == "—":
            errors.append(f"line {lineno}: empty/placeholder owner/action cell")
        if not rationale:
            errors.append(f"line {lineno}: empty rationale cell")

    hand_text = " ".join(row[0] for _, row in data)
    missing = sorted(gid for gid in matrix_gap_ids() if gid not in hand_text)
    if missing:
        errors.append(f"handoff table missing gap_matrix §1 IDs: {', '.join(missing)}")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"HANDOFF_TABLE_OK ({len(data)} rows, 5 columns)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
