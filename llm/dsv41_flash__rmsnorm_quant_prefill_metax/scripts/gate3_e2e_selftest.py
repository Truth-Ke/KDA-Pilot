"""CPU-only self-test of scripts/gate3_e2e.py against a fake SSE server.

No GPU, no real service: a local HTTP server on 127.0.0.1:39471 implements
/health, /flush_cache and /v1/completions (streaming SSE with meta_info).
Checks the normalized row, per-request TTFT/TPOT, finish_reason and
spec_accept_length capture.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/flush_cache":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")
            return
        if self.path != "/v1/completions":
            self.send_response(404)
            self.end_headers()
            return
        max_tokens = int(body.get("max_tokens", 4))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(max_tokens):
            ch = {"choices": [{"text": f" tok{i}", "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        final = {"choices": [{"text": "", "finish_reason": "length",
                              "meta_info": {"spec_accept_length": 2.5,
                                            "spec_block_accept_length": 1.75,
                                            "spec_verify_ct": 8,
                                            "spec_accepted_tokens": 20}}],
                 "usage": {"completion_tokens": max_tokens, "prompt_tokens": 7}}
        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 39471), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    out = "/tmp/gate3_e2e_selftest.json"
    cmd = [sys.executable, os.path.join(ROOT, "scripts/gate3_e2e.py"),
           "--base-url", "http://127.0.0.1:39471", "--label", "selftest",
           "--rounds", "1", "--warmup", "0", "--requests", "2",
           "--concurrency", "2", "--max-tokens", "4", "--flush-cache",
           "--server-command", "python -m sglang.launch_server "
                              "--speculative-algorithm DSPARK", "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    print(r.stdout[-800:])
    print(r.stderr[-400:])
    ok = True
    try:
        doc = json.load(open(out))
        norm = doc["normalized"]
        reqs = [o for rd in doc["rounds"] for o in rd["responses"]]
        checks = {
            "status_ok": norm["status"] == "ok",
            "two_requests": len(reqs) == 2,
            "ttft_present": all(o["ttft_s"] is not None for o in reqs),
            "tpot_present": all(o["tpot_s"] is not None for o in reqs),
            "finish_length": all(o["finish_reason"] == "length" for o in reqs),
            "spec_accept_2.5": abs((norm["spec_decode"]["mean_accept_length"] or 0)
                                   - 2.5) < 1e-9,
            "source_real": norm["spec_decode"]["mean_accept_length_source"]
                           == "real_meta_info",
            "normalized_fields": all(k in norm for k in (
                "framework_version", "candidate_id", "model", "status",
                "measurement_kind", "hardware", "workload", "sla", "metrics",
                "server_command", "benchmark_command", "artifacts")),
            "per_request_fields": all(("success" in o and "error" in o
                                       and "finish_reason" in o) for o in reqs),
        }
        for k, v in checks.items():
            print(k, v)
            ok = ok and v
    except Exception as e:  # noqa: BLE001
        print("SELFTEST ERROR", repr(e))
        ok = False
    srv.shutdown()
    print("E2E_SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
