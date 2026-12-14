#!/usr/bin/env python3
"""Validate matrix §2: one contiguous eight-row OWNED-directions table.

Requirements:
- locate `## 2. OWNED directions`;
- require a header, a separator, and exactly eight contiguous data rows;
- every row has five columns;
- the first cell of the rows starts, in order, with the eight owner names;
- no non-table paragraph between table rows.

Exit 0 = OK; exit 1 = violation.
"""
from __future__ import annotations

import sys
import re
from pathlib import Path

DOC = Path(__file__).resolve().parent / "gap_matrix.md"
OWNERS = [
    "qk_norm_rope",
    "indexer_mask_topk",
    "rmsnorm_quant_prefill",
    "indexer_score_stream",
    "prefill_sparse_attn",
    "decode_attn",
    "mhc_pre",
    "comm_overlap",
]


def cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def main() -> int:
    lines = DOC.read_text(encoding="utf-8").splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("## 2. OWNED directions"))
    except StopIteration:
        print("ERROR: §2 heading not found", file=sys.stderr)
        return 1

    table: list[tuple[int, str]] = []
    i = start + 1
    # Skip blank lines/comments until the first table row.
    while i < len(lines) and not lines[i].startswith("|"):
        if lines[i].startswith("## "):
            print("ERROR: no table found in §2", file=sys.stderr)
            return 1
        i += 1
    while i < len(lines) and lines[i].startswith("|"):
        table.append((i + 1, lines[i]))
        i += 1

    errors: list[str] = []
    if len(table) < 3:
        print("ERROR: §2 table has fewer than 3 lines", file=sys.stderr)
        return 1
    header = cells(table[0][1])
    sep = cells(table[1][1])
    if len(header) != 5:
        errors.append(f"line {table[0][0]}: header has {len(header)} columns, expected 5")
    if len(sep) != 5:
        errors.append(f"line {table[1][0]}: separator has {len(sep)} columns, expected 5")
    data = table[2:]
    if len(data) != 8:
        errors.append(f"data rows: {len(data)}, expected 8")
    for idx, (lineno, line) in enumerate(data):
        row = cells(line)
        if len(row) != 5:
            errors.append(f"line {lineno}: row has {len(row)} columns, expected 5")
            continue
        first = row[0].replace("`", "")
        if idx < len(OWNERS) and not first.startswith(OWNERS[idx]):
            errors.append(
                f"line {lineno}: first cell starts with {first!r}, expected {OWNERS[idx]!r}"
            )
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"MATRIX_SECTION2_OK ({len(data)} rows, 5 columns)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
