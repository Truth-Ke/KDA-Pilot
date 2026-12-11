#!/usr/bin/env python3
"""Tests for the shape-guarded dispatch policy.

Run: python3 eval/test_comm_dispatch.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import comm_dispatch as d  # noqa: E402


class DispatchTest(unittest.TestCase):
    def test_default_off_always_mccl(self):
        for bs in d.DECODE_GRAPH_BUCKETS:
            self.assertEqual(
                d.select_allreduce_impl(d.decode_payload_bytes(bs), env_on=False),
                "mccl")

    def test_empty_allowlist_is_noop_even_when_on(self):
        for bs in d.DECODE_GRAPH_BUCKETS:
            self.assertEqual(
                d.select_allreduce_impl(d.decode_payload_bytes(bs), env_on=True),
                "mccl")

    def test_allowlisted_exact_size_only(self):
        allow = frozenset({153600})
        self.assertEqual(d.select_allreduce_impl(153600, env_on=True, allowlist=allow), "c6")
        # adjacent unmeasured sizes must not be routed by a range
        for n in (143360, 122880, 153601, 153599):
            self.assertEqual(d.select_allreduce_impl(n, env_on=True, allowlist=allow), "mccl")

    def test_prefill_never_routed(self):
        allow = frozenset(d.PREFILL_PAYLOAD_BYTES)
        for n in d.PREFILL_PAYLOAD_BYTES:
            self.assertEqual(d.select_allreduce_impl(n, env_on=True, allowlist=allow), "mccl")

    def test_gsp_actual_chunk_is_covered(self):
        # Gate 3 lesson (2026-12-11): the GSP workload's actual prefill chunk is
        # m=8368, not the nominal 8192. Prefill is forced to MCCL by phase, so
        # token coverage does not depend on guessing the byte payload.
        gsp = d.classify_token_count(d.GSP_CHUNK_TOKENS)
        self.assertEqual(gsp["payload_bytes"], 8368 * d.PREFILL_BYTES_PER_TOKEN)
        self.assertEqual(gsp["phase"], "prefill")
        self.assertTrue(gsp["measured"])
        self.assertFalse(d.classify_token_count(8192)["measured"])
        self.assertEqual(
            d.dispatch_and_record(153600, env_on=True,
                                  allowlist=frozenset({153600}),
                                  phase="prefill"), "mccl")

    def test_dispatch_counters_and_buckets(self):
        d.reset_dispatch_stats()
        allow = frozenset({153600})
        d.dispatch_and_record(153600, env_on=True, allowlist=allow)
        d.dispatch_and_record(143360, env_on=True, allowlist=allow)
        d.dispatch_and_record(8368 * d.PREFILL_BYTES_PER_TOKEN, env_on=True,
                              allowlist=allow, phase="prefill")
        d.dispatch_and_record(153600, env_on=False)
        d.dispatch_and_record(153600, env_on=True, allowlist=allow,
                              phase="prefill")
        s = d.get_dispatch_stats()
        self.assertEqual(s["candidate"], {"153600": 1})
        self.assertEqual(s["mccl_unmeasured"], {"143360": 1})
        self.assertEqual(s["mccl_prefill"], {"42844160": 1, "153600": 1})
        self.assertEqual(s["mccl_env_off"], {"153600": 1})
        d.reset_dispatch_stats()

    def test_debug_marker_logs(self):
        import contextlib
        import io
        d.reset_dispatch_stats()
        buf = io.StringIO()
        old = os.environ.get(d.ENV_DEBUG)
        os.environ[d.ENV_DEBUG] = "1"
        try:
            with contextlib.redirect_stdout(buf):
                d.dispatch_and_record(153600, env_on=True,
                                      allowlist=frozenset({153600}))
        finally:
            if old is None:
                os.environ.pop(d.ENV_DEBUG, None)
            else:
                os.environ[d.ENV_DEBUG] = old
        out = buf.getvalue()
        self.assertIn(d.LOG_MARKER, out)
        self.assertIn("impl=c6", out)
        self.assertIn("payload=153600", out)
        d.reset_dispatch_stats()

    def test_token_count_classification(self):
        gsp = d.classify_token_count(d.GSP_CHUNK_TOKENS)
        self.assertEqual(gsp["payload_bytes"], 42844160)
        self.assertEqual(gsp["phase"], "prefill")
        self.assertTrue(gsp["measured"])
        nominal = d.classify_token_count(8192)
        self.assertFalse(nominal["measured"])
        self.assertIn("unmeasured", nominal["fallback"])

    def test_all_decode_buckets_have_unique_payloads(self):
        payloads = [d.decode_payload_bytes(bs) for bs in d.DECODE_GRAPH_BUCKETS]
        self.assertEqual(len(payloads), len(set(payloads)))
        self.assertEqual(payloads[0], 10240)
        self.assertEqual(payloads[-1], 153600)

    def test_table_covers_decode_and_prefill(self):
        rows = d.dispatch_table_rows()
        phases = {r["phase"] for r in rows}
        self.assertIn("decode_verify", phases)
        self.assertIn("decode_draft", phases)
        self.assertIn("prefill_chunk", phases)


if __name__ == "__main__":
    unittest.main(verbosity=2)
