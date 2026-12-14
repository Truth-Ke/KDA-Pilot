#!/usr/bin/env python3
"""Generate the frozen golden-vector file for tools/golden_oracle.py.

The expected values are computed by the oracle and then frozen. The test
recomputes them; a change in the oracle or the vectors makes the test fail.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import golden_oracle as oracle


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def vector_sha256(vector: dict) -> str:
    payload = {key: value for key, value in vector.items() if key != "sha256"}
    return sha256_text(json.dumps(payload, sort_keys=True))


def floats(values):
    return [oracle.float_to_hex(value) for value in values]


def bits_list(values):
    return [oracle.bf16_bits_to_hex(value) for value in values]


def main() -> None:
    vectors = []

    contributions = [0.5, 0.5, 2.0 ** -8, 0.0, 0.0, 0.0]
    vectors.append(
        {
            "id": "tie_even_to_even",
            "kind": "combine_exact",
            "contributions": floats(contributions),
            "scale": oracle.float_to_hex(1.0),
            "expected": bits_list([oracle.combine_exact(contributions, 1.0)]),
            "note": "The scaled sum is exactly the midpoint between 1.0 and 1+2^-7; ties-to-even selects 1.0.",
        }
    )

    contributions = [2.0 ** 24, 1.0, 1.0, 1.0, 1.0, 1.0]
    vectors.append(
        {
            "id": "scale_after_sum_fp32",
            "kind": "combine_exact",
            "contributions": floats(contributions),
            "scale": oracle.float_to_hex(3.0),
            "expected": bits_list([oracle.combine_exact(contributions, 3.0)]),
            "accumulator": oracle.float_to_hex(oracle.combine_exact_accumulator(contributions, 3.0)),
            "note": "Scaling before the sum loses low bits; the contract scales after the k-sum.",
        }
    )

    contributions = [1.0 + 2.0 ** -8] * 6
    vectors.append(
        {
            "id": "fast_vs_exact_rounding_exact",
            "kind": "combine_exact",
            "contributions": floats(contributions),
            "scale": oracle.float_to_hex(1.5),
            "expected": bits_list([oracle.combine_exact(contributions, 1.5)]),
            "accumulator": oracle.float_to_hex(oracle.combine_exact_accumulator(contributions, 1.5)),
        }
    )
    vectors.append(
        {
            "id": "fast_vs_exact_rounding_fast",
            "kind": "combine_fast",
            "contributions": floats(contributions),
            "scale": oracle.float_to_hex(1.5),
            "expected": bits_list([oracle.combine_fast(contributions, 1.5)]),
            "accumulator": oracle.float_to_hex(oracle.combine_fast_accumulator(contributions, 1.5)),
            "note": "Exact mode rounds each contribution to bf16 first; fast mode does not.",
        }
    )

    contributions = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]
    vectors.append(
        {
            "id": "contract_a_weight_inside_c",
            "kind": "combine_exact",
            "contributions": floats(contributions),
            "scale": oracle.float_to_hex(1.5),
            "expected": bits_list([oracle.combine_exact(contributions, 1.5)]),
            "note": "Contract A: the routed weight is already inside each contribution.",
        }
    )

    contributions = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    vectors.append(
        {
            "id": "contract_b_weights",
            "kind": "contract_b",
            "contributions": floats(contributions),
            "weights": floats(weights),
            "scale": oracle.float_to_hex(1.5),
            "mode": "fast",
            "expected": bits_list([oracle.combine_contract_b(contributions, 1.5, weights, "fast")]),
            "note": "Contract B is fast-mode only; exact mode would not match the deployed rounding point.",
        }
    )

    contributions = [-0.0, 0.0, -0.0, 0.0, -0.0, 0.0]
    vectors.append(
        {
            "id": "negative_zero",
            "kind": "combine_exact",
            "contributions": floats(contributions),
            "scale": oracle.float_to_hex(1.5),
            "expected": bits_list([oracle.combine_exact(contributions, 1.5)]),
            "note": "Signed zero is preserved by the bf16 rounder and the fp32 add.",
        }
    )

    contributions = [2.0 ** -133, 2.0 ** -133, 0.0, 0.0, 0.0, 0.0]
    vectors.append(
        {
            "id": "subnormal",
            "kind": "combine_exact",
            "contributions": floats(contributions),
            "scale": oracle.float_to_hex(1.0),
            "expected": bits_list([oracle.combine_exact(contributions, 1.0)]),
            "note": "The smallest bf16 subnormal contributes; the sum stays in the subnormal range.",
        }
    )

    contributions = [3.0e38, 3.0e38, 0.0, 0.0, 0.0, 0.0]
    vectors.append(
        {
            "id": "overflow_to_inf",
            "kind": "combine_fast",
            "contributions": floats(contributions),
            "scale": oracle.float_to_hex(1.5),
            "expected": bits_list([oracle.combine_fast(contributions, 1.5)]),
            "note": "The rounded result exceeds the bf16 finite range and becomes infinity.",
        }
    )

    float_rows = [
        {"token": -1, "k": 0, "values": [99.0, 99.0]},
        {"token": 0, "k": 2, "values": [0.25, 0.5]},
        {"token": 0, "k": 0, "values": [1.0, 2.0]},
        {"token": 0, "k": 1, "values": [0.5, 0.25]},
        {"token": -1, "k": 3, "values": [99.0, 99.0]},
    ]
    rows = [{"token": row["token"], "k": row["k"], "values": floats(row["values"])} for row in float_rows]
    vectors.append(
        {
            "id": "sentinel_and_route_order",
            "kind": "sorted_rows",
            "rows": rows,
            "mode": "exact",
            "scale": oracle.float_to_hex(1.5),
            "expected": bits_list(oracle.combine_sorted_rows(float_rows, 1.5, "exact", topk=3)),
            "note": "Sentinel rows (-1) contribute nothing; rows are accumulated in ascending k.",
        }
    )

    width = 2
    topk = 3
    num_tokens = 2
    contiguous = [
        1.0, 2.0,
        0.5, 0.25,
        0.25, 0.5,
        2.0, 1.0,
        0.5, 0.5,
        0.25, 0.25,
    ]
    pad = 2
    token_stride = topk * width + pad
    topk_stride = width + 1
    strided = [0.0] * (num_tokens * token_stride)
    for token in range(num_tokens):
        for k in range(topk):
            for column in range(width):
                strided[token * token_stride + k * topk_stride + column] = contiguous[token * topk * width + k * width + column]
    vectors.append(
        {
            "id": "strided_token_major",
            "kind": "token_major",
            "buffer": floats(strided),
            "num_tokens": num_tokens,
            "topk": topk,
            "width": width,
            "token_stride": token_stride,
            "topk_stride": topk_stride,
            "mode": "exact",
            "scale": oracle.float_to_hex(1.5),
            "expected": bits_list(
                oracle.combine_token_major(
                    strided,
                    num_tokens,
                    topk,
                    width,
                    1.5,
                    "exact",
                    token_stride=token_stride,
                    topk_stride=topk_stride,
                )
            ),
            "contiguous_expected": bits_list(oracle.combine_token_major(contiguous, num_tokens, topk, width, 1.5, "exact")),
            "note": "Padded token/topk strides must produce the same result as the contiguous buffer.",
        }
    )

    for vector in vectors:
        vector["sha256"] = vector_sha256(vector)
    payload = {
        "schema": "kda-golden-vectors-v1",
        "generated_by": "tools/generate_golden_vectors.py",
        "note": "Frozen vectors for the CPU contract oracle; not hardware evidence.",
        "vectors": vectors,
    }
    payload["content_sha256"] = sha256_text(json.dumps([{k: v for k, v in vector.items() if k != "sha256"} for vector in vectors], sort_keys=True))
    output = Path(__file__).resolve().parent / "golden_vectors.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {output} with {len(vectors)} vectors; content_sha256={payload['content_sha256']}")


if __name__ == "__main__":
    main()
