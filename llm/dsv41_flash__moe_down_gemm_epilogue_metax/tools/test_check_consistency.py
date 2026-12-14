#!/usr/bin/env python3
"""Tests for the Gate 1A consistency checker."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
TASK_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_consistency as checker


class ConsistencyCheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = checker.load_docs(TASK_ROOT)

    def test_real_docs_pass(self) -> None:
        self.assertEqual(checker.check_docs(self.docs, TASK_ROOT), [])

    def test_placeholder_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/handoff.md"] += "\n<First criterion>\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("placeholder" in error for error in errors), errors)

    def test_false_c550_combine_claim_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/gap0.md"] += "\nA C550 per-channel combine exists in this wheel.\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("false or unqualified claim" in error for error in errors), errors)

    def test_deployability_claim_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/handoff.md"] += "\nThis task is deployable now.\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("false or unqualified claim" in error for error in errors), errors)

    def test_bundled_all_reduce_claim_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/vendor_request_moe_down_gemm_epilogue.md"] += "\nBundle the TP all-reduce into this request.\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("false or unqualified claim" in error for error in errors), errors)

    def test_hand_written_cuda_claim_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/gap0.md"] += "\nWrite a hand-written CUDA candidate for this epilogue.\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("false or unqualified claim" in error for error in errors), errors)

    def test_old_dossier_citation_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/gap0.md"] += "\nSee dossier_moe_down_gemm_sum_epilogue.md:165-176.\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("old dossier" in error for error in errors), errors)

    def test_missing_vendor_number_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/vendor_request_moe_down_gemm_epilogue.md"] = docs["docs/vendor_request_moe_down_gemm_epilogue.md"].replace("176", "M-one")
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("missing '176'" in error for error in errors), errors)

    def test_missing_staging_formula_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/gate2_harness_spec.md"] = docs["docs/gate2_harness_spec.md"].replace("M*topk*N*4", "staging")
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("M*topk*N*4" in error for error in errors), errors)

    def test_stale_vendor_graph_capture_sentence_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/vendor_request_moe_down_gemm_epilogue.md"] += (
            "\n2. Graph capture + 10 replays: bitwise stable (or reject for graph capture).\n"
        )
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("blanket bitwise" in error for error in errors), errors)

    def test_unqualified_measured_vendor_claim_fails(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/vendor_request_moe_down_gemm_epilogue.md"] += "\n| 2,539 | 15,234 | 182.0 MB (measured 1.17 %) |\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("(measured" in error for error in errors), errors)

    def test_clause_level_negation_does_not_mask_a_false_claim(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/gap0.md"] += "\nNo C550 combine exists; however a C550 per-channel combine is available.\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("false or unqualified claim" in error for error in errors), errors)

    def test_comma_clause_negation_does_not_mask_a_false_claim(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/gap0.md"] += "\nNo C550 combine, but a C550 per-channel combine is available.\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("false or unqualified claim" in error for error in errors), errors)

    def test_evidence_audit_docs_are_placeholder_scanned(self) -> None:
        docs = copy.deepcopy(self.docs)
        docs["docs/evidence/final_blocked_vendor_audit.md"] += "\nTBD\n"
        errors = checker.check_docs(docs, TASK_ROOT)
        self.assertTrue(any("placeholder" in error for error in errors), errors)

    def test_missing_artifact_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in checker.DOC_FILES:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(self.docs[relative], encoding="utf-8")
            errors = checker.check_docs(self.docs, root)
            self.assertTrue(any("required artifact missing" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
