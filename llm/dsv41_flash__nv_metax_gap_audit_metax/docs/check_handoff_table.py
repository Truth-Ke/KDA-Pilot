#!/usr/bin/env python3
"""Validate the handoff §1 owner-assignment table.

Requirements from the audit contract:
- five columns (header + separator + every data row),
- every data row has a non-empty owner/next-action cell (column 4),
- no em-dash placeholder in column 4.

Exit 0 = OK; exit 1 = any violation.
"""
from __future__ import annotations

import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent / "handoff.md"


def cells(line: str) -> list[str]:
    parts = line.strip().strip("|").split("|")
    return [p.strip() for p in parts]


def main() -> int:
    lines = DOC.read_text(encoding="utf-8").splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("## 1. Owner assignments"))
    except StopIteration:
        print("ERROR: §1 heading not found", file=sys.stderr)
        return 1
    table: list[tuple[int, str]] = []
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.startswith("## "):
            break
        if line.startswith("|"):
            table.append((i + 1, line))
        elif table:
            break
    if len(table) < 3:
        print("ERROR: §1 table not found", file=sys.stderr)
        return 1
    errors: list[str] = []
    header = cells(table[0][1])
    sep = cells(table[1][1])
    if len(header) != 5:
        errors.append(f"line {table[0][0]}: header has {len(header)} columns, expected 5")
    if len(sep) != 5:
        errors.append(f"line {table[1][0]}: separator has {len(sep)} columns, expected 5")
    for lineno, line in table[2:]:
        row = cells(line)
        if len(row) != 5:
            errors.append(f"line {lineno}: row has {len(row)} columns, expected 5")
            continue
        action = row[3]
        if not action or action == "—":
            errors.append(f"line {lineno}: empty/placeholder owner/action cell")
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"HANDOFF_TABLE_OK ({len(table) - 2} rows, 5 columns)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
