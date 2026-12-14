#!/usr/bin/env python3
"""Consistency checker for the Gate 1A BLOCKED-VENDOR package.

Checks that the documents state the correct terminal state, contain no
unfilled template placeholders, carry the exact vendor numbers and oracle
formula, separate the operator-chain and e2e gates, pin the canonical harness,
correct the staging arithmetic, and do not make a false deployability or
capability claim.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DOC_FILES = [
    "docs/gap0.md",
    "docs/handoff.md",
    "docs/gate2_harness_spec.md",
    "docs/golden_oracle.md",
    "docs/workloads.md",
    "docs/reentry_checklist.md",
    "docs/vendor_request_moe_down_gemm_epilogue.md",
    "docs/plan_gate1_gate3.md",
    "docs/process.md",
    "docs/status_resume_20261214.md",
    "docs/evidence/probe_summary_49477_20261214.md",
    "docs/evidence/final_blocked_vendor_audit.md",
    "docs/evidence/classifier_dispatch_audit.md",
    "docs/evidence/oracle_contract_audit.md",
]

REQUIRED_ARTIFACTS = [
    "bench/workloads.json",
    "tools/golden_oracle.py",
    "tools/golden_vectors.json",
    "tools/classify_vendor_surface.py",
    "tools/verify_gate0_evidence.py",
    "docs/gate2_harness_spec.md",
    "docs/reentry_checklist.md",
    "docs/golden_oracle.md",
    "docs/workloads.md",
    "docs/evidence/verify_gate0_local_20261214.json",
    "docs/evidence/wiki_queries_20261214.md",
    "docs/evidence/workloads_validation_20261214.json",
    "docs/evidence/no_gpu_audit_20261214.json",
    "docs/evidence/artifact_manifest_20261214.json",
]

PLACEHOLDER_PATTERNS = [
    r"<Plan Title>",
    r"<First criterion>",
    r"<Clear, direct description",
    r"<Affirmative description",
    r"<Test case that should",
    r"<\.\.\.>",
    r"\[To be",
    r"\bTBD\b",
]

FALSE_CLAIM_PATTERNS = [
    r"(?i)(c550|xcore1000).{0,60}combine.{0,40}(exists|is available|ships|is instantiated)",
    r"(?i)(gap-moe-01|this task|the task).{0,30}(is|becomes)\s+deployable",
    r"(?i)(bundle|include|fuse)\s+the\s+tp\s+all-reduce",
    r"(?i)write\s+a\s+hand-written\s+cuda",
]
NEGATION = re.compile(r"(?i)\b(no|not|never|absent|blocked|reject|forbidden|cannot|does not|isn't|without|stop)\b")
CLAUSE_SPLIT = re.compile(r";\s*|,\s+|\s+\b(?:but|however|yet)\b\s+|(?<=[.!?])\s+", re.IGNORECASE)
# The process log quotes the placeholder and false-claim patterns it checks, so
# its own occurrence of a pattern is a record, not an unfilled placeholder.
PLACEHOLDER_QUOTING_DOCS = {"docs/process.md"}


def load_docs(root: Path) -> dict[str, str]:
    return {relative: (root / relative).read_text(encoding="utf-8") for relative in DOC_FILES if (root / relative).is_file()}


def check_docs(docs: dict[str, str], root: Path) -> list[str]:
    errors: list[str] = []
    for relative in DOC_FILES:
        if relative not in docs:
            errors.append(f"missing document: {relative}")

    for relative, text in docs.items():
        if relative in PLACEHOLDER_QUOTING_DOCS:
            continue
        for pattern in PLACEHOLDER_PATTERNS:
            if re.search(pattern, text):
                errors.append(f"{relative}: placeholder pattern {pattern!r} found")

    normalized = {
        relative: re.sub(r"\s+", " ", re.sub(r"(?<=\d),(?=\d)", "", re.sub(r"[`*]", "", text))).lower()
        for relative, text in docs.items()
    }
    terminal = "no usable c500/c550 (xcore1000) per-channel int8xint4 combine surface is currently available"
    for relative in ("docs/handoff.md", "docs/gap0.md"):
        if relative in normalized:
            if "blocked-vendor" not in normalized[relative]:
                errors.append(f"{relative}: BLOCKED-VENDOR is missing")
            if terminal not in normalized[relative]:
                errors.append(f"{relative}: the exact 'no usable C500/C550 ...' wording is missing")

    vendor = normalized.get("docs/vendor_request_moe_down_gemm_epilogue.md", "")
    vendor_raw = docs.get("docs/vendor_request_moe_down_gemm_epilogue.md", "")
    for value in ("176", "2539", "8368", "16384", "topk=6", "n=5120", "k=288", "bf16_rne", "topk_weights", "comm_overlap c7"):
        if value not in vendor:
            errors.append(f"vendor request: missing {value!r}")
    if "mul_routed_weight=true" not in vendor:
        errors.append("vendor request: contract A weight point is missing")
    for value in ("fast-staged", "fast-atomic", "max_abs_diff == 0", "same bf16", "measured band", "reported external"):
        if value not in vendor_raw:
            errors.append(f"vendor request: missing mode-specific acceptance or qualification {value!r}")
    if "bitwise stable (or reject for graph capture)" in re.sub(r"\s+", " ", vendor_raw):
        errors.append("vendor request: the stale blanket bitwise graph-capture sentence is present")
    if "(measured" in vendor_raw:
        errors.append("vendor request: an unqualified '(measured' claim is present")

    gate2 = docs.get("docs/gate2_harness_spec.md", "")
    for value in ("M*topk*N*4", "312.0 MB", "at least 0.9", "at least 0.5", "1.012x", "887c31e6276f68a1e3af45a97959aadeb84ed0e9172fad959a986cc2278976c4"):
        if value not in gate2:
            errors.append(f"gate2 spec: missing {value!r}")
    for value in ("bench/workloads.json", "tools/golden_oracle.py", "tools/classify_vendor_surface.py", "tools/verify_gate0_evidence.py"):
        if value not in gate2:
            errors.append(f"gate2 spec: missing artifact reference {value!r}")

    gap0 = docs.get("docs/gap0.md", "")
    if "official_api_compare.py" not in gap0:
        errors.append("gap0: the 35-shape citation must name the mhc_pre official_api_compare.py source")
    if "dossier_moe_down_gemm_sum_epilogue.md:165-176" in gap0:
        errors.append("gap0: the old dossier line-range citation is still present")

    workloads = docs.get("docs/workloads.md", "")
    if "official_api_compare.py" not in workloads:
        errors.append("workloads doc: the 35-shape source is missing")
    if "specification, not measurements" not in workloads.lower() and "not measurements" not in workloads.lower():
        errors.append("workloads doc: the specification-not-measurement statement is missing")
    if "599,818,240" not in workloads:
        errors.append("workloads doc: the corrected M=8368 traffic (599,818,240 B) is missing")
    if "599,858,944" in workloads:
        errors.append("workloads doc: the wrong M=8368 traffic (599,858,944 B) is still present")
    if "reported external" not in workloads.lower():
        errors.append("workloads doc: the measured provenance must be labeled reported external")

    plan = docs.get("docs/plan_gate1_gate3.md", "")
    if "report §11.4 serving shapes" in plan:
        errors.append("plan: the report §11.4 serving-shape citation is still present")
    if "fast-atomic" not in plan:
        errors.append("plan: the fast-atomic graph-capture rule is missing")

    probe = docs.get("docs/evidence/probe_summary_49477_20261214.md", "")
    if "pinned `a5817cbe` snapshot" not in probe:
        errors.append("probe summary: the pinned a5817cbe qualification is missing")
    if "15ec9fce" not in probe:
        errors.append("probe summary: the shared-checkout drift is missing")

    status = docs.get("docs/status_resume_20261214.md", "")
    if "Historical context, not Gate 1A evidence" not in status:
        errors.append("status resume: the historical-context label is missing")

    handoff = docs.get("docs/handoff.md", "")
    if "SHA-256 of every deliverable." in handoff:
        errors.append("handoff: the unqualified 'SHA-256 of every deliverable' claim is still present")
    if "reported external" not in handoff.lower():
        errors.append("handoff: the measured prize must be labeled reported external")

    process = docs.get("docs/process.md", "")
    if "(pending)" in process:
        errors.append("process log: a stale '(pending)' marker is present")

    if "fast-atomic" not in docs.get("docs/gap0.md", ""):
        errors.append("gap0: the fast-atomic graph-capture rule is missing")

    for relative, text in docs.items():
        for line_number, line in enumerate(text.splitlines(), start=1):
            for clause in CLAUSE_SPLIT.split(line):
                if not clause.strip():
                    continue
                for pattern in FALSE_CLAIM_PATTERNS:
                    if re.search(pattern, clause) and not NEGATION.search(clause):
                        errors.append(f"{relative}:{line_number}: false or unqualified claim: {clause.strip()[:160]}")

    for relative in REQUIRED_ARTIFACTS:
        if not (root / relative).is_file():
            errors.append(f"required artifact missing: {relative}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    docs = load_docs(root)
    errors = check_docs(docs, root)
    result = {
        "root": str(root),
        "documents_checked": sorted(docs),
        "required_artifacts": REQUIRED_ARTIFACTS,
        "overall": "PASS" if not errors else "FAIL",
        "errors": errors,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 2


if __name__ == "__main__":
    sys.exit(main())
