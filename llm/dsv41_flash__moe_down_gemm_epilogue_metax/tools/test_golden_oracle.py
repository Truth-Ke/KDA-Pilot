#!/usr/bin/env python3
"""Tests for the CPU contract oracle.

The tests are stdlib-only and run on a machine without NumPy or Torch. They
cover the two independent bf16 rounders, the reducer contract, both weight
contracts, sentinel rows, route order, strided buffers, and the frozen golden
vectors.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import golden_oracle as oracle

TASK_ROOT = TOOLS_DIR.parent
VECTORS = TASK_ROOT / "tools" / "golden_vectors.json"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def vector_payload(vector: dict) -> dict:
    return {key: value for key, value in vector.items() if key != "sha256"}


class Bf16RounderTests(unittest.TestCase):
    def test_all_bf16_patterns_roundtrip(self) -> None:
        for bits in range(65536):
            value = oracle.bf16_bits_to_float(bits)
            bit_result = oracle.bf16_rne_bits(value)
            exact_result = oracle.bf16_rne_bits_exact(value)
            exponent = (bits >> 7) & 0xFF
            mantissa = bits & 0x7F
            if exponent == 0xFF and mantissa != 0:
                self.assertEqual((bit_result >> 7) & 0xFF, 0xFF)
                self.assertNotEqual(bit_result & 0x7F, 0)
                self.assertEqual((exact_result >> 7) & 0xFF, 0xFF)
                self.assertNotEqual(exact_result & 0x7F, 0)
            else:
                self.assertEqual(bit_result, bits, f"bit method failed for {bits:#06x}")
                self.assertEqual(exact_result, bits, f"exact method failed for {bits:#06x}")

    def test_all_bf16_midpoints_agree(self) -> None:
        previous = None
        for bits in range(65536):
            exponent = (bits >> 7) & 0xFF
            if exponent == 0xFF:
                continue
            current = oracle.bf16_bits_to_float(bits)
            if previous is not None:
                midpoint = (previous + current) / 2.0
                for value in (midpoint, math.nextafter(midpoint, -math.inf), math.nextafter(midpoint, math.inf)):
                    self.assertEqual(oracle.bf16_rne_bits(value), oracle.bf16_rne_bits_exact(value), (previous, current, value))
            previous = current

    def test_random_float32_agrees(self) -> None:
        generator = random.Random(20261214)
        for _ in range(10000):
            bits = generator.getrandbits(32)
            value = oracle.f32_from_bits(bits)
            bit_result = oracle.bf16_rne_bits(value)
            exact_result = oracle.bf16_rne_bits_exact(value)
            exponent = (bits >> 23) & 0xFF
            mantissa = bits & 0x7FFFFF
            if exponent == 0xFF and mantissa != 0:
                self.assertEqual((bit_result >> 7) & 0xFF, 0xFF)
                self.assertEqual((exact_result >> 7) & 0xFF, 0xFF)
            else:
                self.assertEqual(bit_result, exact_result, hex(bits))

    def test_special_values(self) -> None:
        self.assertEqual(oracle.bf16_rne_bits(0.0), 0x0000)
        self.assertEqual(oracle.bf16_rne_bits(-0.0), 0x8000)
        self.assertEqual(oracle.bf16_rne_bits(float("inf")), 0x7F80)
        self.assertEqual(oracle.bf16_rne_bits(-float("inf")), 0xFF80)
        quiet = oracle.bf16_rne_bits(float("nan"))
        self.assertEqual((quiet >> 7) & 0xFF, 0xFF)
        self.assertNotEqual(quiet & 0x7F, 0)
        self.assertEqual(oracle.bf16_rne_bits(1e-45), 0x0000)
        self.assertEqual(oracle.bf16_rne_bits(-1e-45), 0x8000)

    def test_subnormal_and_overflow_boundaries(self) -> None:
        self.assertEqual(oracle.bf16_rne_bits(2.0 ** -133), 0x0001)
        self.assertEqual(oracle.bf16_rne_bits(2.0 ** -134), 0x0000)
        self.assertEqual(oracle.bf16_rne_bits(1.0), 0x3F80)
        max_finite = oracle.bf16_bits_to_float(0x7F7F)
        self.assertEqual(oracle.bf16_rne_bits(max_finite), 0x7F7F)
        self.assertEqual(oracle.bf16_rne_bits(3.4028234663852886e38), 0x7F80)

    def test_oracle_does_not_import_gpu_or_framework_modules(self) -> None:
        tree = ast.parse((TASK_ROOT / "tools" / "golden_oracle.py").read_text(encoding="utf-8"))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        for forbidden in {"torch", "numpy", "sglang", "mctlassEx"}:
            self.assertNotIn(forbidden, roots)


class ReducerTests(unittest.TestCase):
    def test_exact_contract_a(self) -> None:
        contributions = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]
        expected = oracle.combine_exact(contributions, 1.5)
        self.assertEqual(expected, oracle.combine_contract_a(contributions, 1.5, None, "exact"))
        self.assertEqual(expected, oracle.combine_contract_a(contributions, 1.5, [1.0] * 6, "exact"))

    def test_scale_after_sum_matters(self) -> None:
        contributions = [2.0 ** 24, 1.0, 1.0, 1.0, 1.0, 1.0]
        correct = oracle.combine_exact_accumulator(contributions, 3.0)
        scale_first = 0.0
        for contribution in contributions:
            scale_first = oracle.f32_add(scale_first, oracle.f32_mul(contribution, 3.0))
        self.assertNotEqual(correct, scale_first)
        self.assertEqual(correct, oracle.f32_mul(2.0 ** 24, 3.0))

    def test_double_scale_differs(self) -> None:
        contributions = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]
        self.assertNotEqual(oracle.combine_exact(contributions, 1.5), oracle.combine_exact(contributions, 2.25))

    def test_descending_k_changes_accumulator(self) -> None:
        contributions = [2.0 ** 24, 1.0, 1.0, 1.0, 1.0, 1.0]
        ascending = oracle.combine_exact_accumulator(contributions, 1.0)
        descending = 0.0
        for contribution in reversed(contributions):
            descending = oracle.f32_add(descending, oracle.bf16_bits_to_float(oracle.bf16_rne_bits(contribution)))
        self.assertNotEqual(ascending, descending)

    def test_bf16_accumulation_in_fast_mode_differs(self) -> None:
        contributions = [1.0 + 2.0 ** -8] * 6
        fast = oracle.combine_fast_accumulator(contributions, 1.5)
        bf16_accumulated = 0.0
        for contribution in contributions:
            bf16_accumulated = oracle.bf16_bits_to_float(oracle.bf16_rne_bits(oracle.f32_add(bf16_accumulated, contribution)))
        bf16_accumulated = oracle.f32_mul(bf16_accumulated, 1.5)
        self.assertNotEqual(fast, bf16_accumulated)
        self.assertNotEqual(oracle.combine_fast(contributions, 1.5), oracle.bf16_rne_bits(bf16_accumulated))

    def test_contract_a_rejects_nonunit_weights(self) -> None:
        with self.assertRaises(oracle.ContractError):
            oracle.combine_contract_a([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1.5, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "exact")

    def test_contract_b_fast_mode_applies_weights(self) -> None:
        contributions = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        accumulator = 0.0
        for contribution, weight in zip(contributions, weights):
            accumulator = oracle.f32_add(accumulator, oracle.f32_mul(contribution, weight))
        expected = oracle.bf16_rne_bits(oracle.f32_mul(accumulator, 1.5))
        self.assertEqual(expected, oracle.combine_contract_b(contributions, 1.5, weights, "fast"))

    def test_contract_b_exact_mode_rejected(self) -> None:
        with self.assertRaises(oracle.ContractError):
            oracle.combine_contract_b([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1.5, [1.0] * 6, "exact")

    def test_double_weight_detected(self) -> None:
        weighted = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]
        weights = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
        double = oracle.combine_contract_b(weighted, 1.5, weights, "fast")
        single = oracle.combine_exact(weighted, 1.5)
        self.assertNotEqual(double, single)

    def test_sentinel_rows_contribute_nothing(self) -> None:
        base = [
            {"token": 0, "k": 0, "values": [1.0, 2.0]},
            {"token": 0, "k": 1, "values": [0.5, 0.25]},
            {"token": 0, "k": 2, "values": [0.25, 0.5]},
        ]
        with_sentinels = base + [
            {"token": -1, "k": 3, "values": [1e30, 1e30]},
            {"token": -1, "k": 4, "values": [99.0, 99.0]},
        ]
        self.assertEqual(
            oracle.combine_sorted_rows(base, 1.5, "exact"),
            oracle.combine_sorted_rows(with_sentinels, 1.5, "exact"),
        )

    def test_route_order_is_k_ascending(self) -> None:
        rows = [
            {"token": 0, "k": 2, "values": [0.25, 0.5]},
            {"token": 0, "k": 0, "values": [1.0, 2.0]},
            {"token": 0, "k": 1, "values": [0.5, 0.25]},
        ]
        shuffled = [rows[1], rows[2], rows[0]]
        self.assertEqual(
            oracle.combine_sorted_rows(rows, 1.5, "exact"),
            oracle.combine_sorted_rows(shuffled, 1.5, "exact"),
        )

    def test_strided_buffer_matches_contiguous(self) -> None:
        width, topk, num_tokens = 2, 3, 2
        contiguous = [1.0, 2.0, 0.5, 0.25, 0.25, 0.5, 2.0, 1.0, 0.5, 0.5, 0.25, 0.25]
        token_stride, topk_stride = topk * width + 2, width + 1
        strided = [0.0] * (num_tokens * token_stride)
        for token in range(num_tokens):
            for k in range(topk):
                for column in range(width):
                    strided[token * token_stride + k * topk_stride + column] = contiguous[token * topk * width + k * width + column]
        self.assertEqual(
            oracle.combine_token_major(contiguous, num_tokens, topk, width, 1.5, "exact"),
            oracle.combine_token_major(strided, num_tokens, topk, width, 1.5, "exact", token_stride=token_stride, topk_stride=topk_stride),
        )

    def test_nonzero_out_rejected(self) -> None:
        with self.assertRaises(oracle.ContractError):
            oracle.combine_token_major([1.0] * 6, 1, 6, 1, 1.5, "exact", out=[1])


class GoldenVectorTests(unittest.TestCase):
    def test_vector_file_hashes_and_recomputation(self) -> None:
        payload = json.loads(VECTORS.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "kda-golden-vectors-v1")
        expected_content = sha256_text(json.dumps([vector_payload(vector) for vector in payload["vectors"]], sort_keys=True))
        self.assertEqual(payload["content_sha256"], expected_content)
        for vector in payload["vectors"]:
            self.assertEqual(vector["sha256"], sha256_text(json.dumps(vector_payload(vector), sort_keys=True)), vector["id"])
            expected = vector["expected"]
            kind = vector["kind"]
            if kind == "combine_exact":
                contributions = [oracle.hex_to_float(value) for value in vector["contributions"]]
                actual = [oracle.bf16_bits_to_hex(oracle.combine_exact(contributions, oracle.hex_to_float(vector["scale"])))]
            elif kind == "combine_fast":
                contributions = [oracle.hex_to_float(value) for value in vector["contributions"]]
                actual = [oracle.bf16_bits_to_hex(oracle.combine_fast(contributions, oracle.hex_to_float(vector["scale"])))]
            elif kind == "contract_b":
                contributions = [oracle.hex_to_float(value) for value in vector["contributions"]]
                weights = [oracle.hex_to_float(value) for value in vector["weights"]]
                actual = [oracle.bf16_bits_to_hex(oracle.combine_contract_b(contributions, oracle.hex_to_float(vector["scale"]), weights, vector["mode"]))]
            elif kind == "sorted_rows":
                rows = [
                    {"token": row["token"], "k": row["k"], "values": [oracle.hex_to_float(value) for value in row["values"]]}
                    for row in vector["rows"]
                ]
                actual = [oracle.bf16_bits_to_hex(bits) for bits in oracle.combine_sorted_rows(rows, oracle.hex_to_float(vector["scale"]), vector["mode"])]
            elif kind == "token_major":
                buffer = [oracle.hex_to_float(value) for value in vector["buffer"]]
                actual = [
                    oracle.bf16_bits_to_hex(bits)
                    for bits in oracle.combine_token_major(
                        buffer,
                        vector["num_tokens"],
                        vector["topk"],
                        vector["width"],
                        oracle.hex_to_float(vector["scale"]),
                        vector["mode"],
                        token_stride=vector["token_stride"],
                        topk_stride=vector["topk_stride"],
                    )
                ]
            else:
                self.fail(f"unknown vector kind {kind}")
            self.assertEqual(expected, actual, vector["id"])
            if "accumulator" in vector:
                contributions = [oracle.hex_to_float(value) for value in vector["contributions"]]
                expected_accumulator = oracle.combine_exact_accumulator(contributions, oracle.hex_to_float(vector["scale"]))
                if kind == "combine_fast":
                    expected_accumulator = oracle.combine_fast_accumulator(contributions, oracle.hex_to_float(vector["scale"]))
                self.assertEqual(vector["accumulator"], oracle.float_to_hex(expected_accumulator), vector["id"])
            if "contiguous_expected" in vector:
                self.assertEqual(vector["contiguous_expected"], vector["expected"], vector["id"])


if __name__ == "__main__":
    unittest.main()
