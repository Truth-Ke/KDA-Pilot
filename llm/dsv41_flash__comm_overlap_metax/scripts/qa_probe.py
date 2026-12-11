#!/usr/bin/env python3
"""Greedy QA probe: 10 factual prompts, byte-identical text requirement.

Matches the coordinator's probe set (/tmp/dsv41-0522/qa-base*.json).  Run
against the baseline service and the candidate service with the same script;
promotion requires byte-identical text on all 10 prompts otherwise.

Usage:
  python3 scripts/qa_probe.py --out qa_candidate.json
  python3 scripts/qa_probe.py --out qa_candidate.json --baseline qa_base.json
Exit code 0 only when all prompts succeeded and (if given) match the baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

PROMPTS = [
    "The capital of France is",
    "The chemical symbol for gold is",
    "2 + 2 =",
    "The first president of the United States was",
    "Water boils at 100 degrees Celsius at sea level. True or false? Answer:",
    "Translate 'good morning' into Chinese:",
    "The largest planet in the solar system is",
    "What is the square root of 144? Answer:",
    "The author of 'Pride and Prejudice' is",
    "def add(a, b):\n    return",
]


def post_json(url, body, timeout=300):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args(argv)

    out = []
    for i, prompt in enumerate(PROMPTS):
        resp = post_json(args.url + "/generate", {
            "text": prompt,
            "sampling_params": {"temperature": 0.0,
                                "max_new_tokens": args.max_new_tokens},
        })
        text = resp.get("text", "")
        out.append({
            "id": i,
            "prompt": prompt,
            "text": text,
            "completion_tokens": resp.get("meta_info", {}).get("completion_tokens"),
        })

    result = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "url": args.url,
        "max_new_tokens": args.max_new_tokens,
        "prompts": len(PROMPTS),
        "results": out,
        "match": None,
        "mismatches": [],
    }
    rc = 0
    if args.baseline:
        base = json.loads(open(args.baseline).read())
        base_results = base if isinstance(base, list) else base.get("results", [])
        by_id = {b["id"]: b for b in base_results}
        for item in out:
            b = by_id.get(item["id"])
            if b is None or b.get("text") != item["text"]:
                result["mismatches"].append({
                    "id": item["id"],
                    "baseline": None if b is None else b.get("text"),
                    "candidate": item["text"],
                })
        result["match"] = not result["mismatches"]
        rc = 0 if result["match"] else 1
        print(f"QA match: {result['match']} ({len(result['mismatches'])} mismatches)")
    else:
        print("QA baseline captured (no comparison requested)")

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
