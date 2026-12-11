#!/usr/bin/env python3
"""Single /generate trigger for the MHC_EXT_HIT dump marker (policy 7.4).

Create the marker path (SGLANG_OPT_MHC_PRE_BITWISE_EXT_DUMP) after the
timing window, run this once, and the wrapper prints the per-shape counter
to stderr/launch log and removes the marker.  No curl on the host.
"""

from __future__ import annotations

import argparse
import json
import urllib.request


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--text", default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=1)
    args = ap.parse_args()
    payload = {
        "text": args.text,
        "sampling_params": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": 0,
        },
    }
    req = urllib.request.Request(
        f"http://{args.host}:{args.port}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        body = r.read(600)
        print("HTTP", r.status, body[:500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
