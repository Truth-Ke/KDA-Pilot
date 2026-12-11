#!/usr/bin/env python3
"""Self-checks for eval/trace_exposure.py using synthetic chrome traces.

These tests validate the measurement logic, not any performance claim.
Run: python3 eval/test_trace_exposure.py
"""

import json
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_exposure as te  # noqa: E402


def kernel(name, ts, dur, stream=1, cat="kernel", **args):
    return {
        "ph": "X", "cat": cat, "name": name, "pid": 0, "tid": stream,
        "ts": float(ts), "dur": float(dur), "args": {"stream": stream, **args},
    }


def cpu(name, ts, dur, ext=None, stack=None):
    args = {}
    if ext is not None:
        args["External id"] = ext
    if stack is not None:
        args["stack"] = stack
    return {
        "ph": "X", "cat": "cpu_op", "name": name, "pid": 1, "tid": 1,
        "ts": float(ts), "dur": float(dur), "args": args,
    }


REGEX = re.compile(te.DEFAULT_COLLECTIVE_REGEX)


class ExposureTest(unittest.TestCase):
    def test_overlap_on_other_stream_is_hidden(self):
        events = [
            cpu("record_param_comms", 950, 50, ext=1),
            kernel("mcclKernel_AllReduce_FC8_Sum_mccl_bfloat16(fcinfo)",
                   1000, 1000, stream=1, **{"External id": 1, "In msg nelems": 76800}),
            kernel("mcclKernel_AllReduce_FC8_Sum_mccl_bfloat16(fcinfo)",
                   5000, 1000, stream=1),
            kernel("compute_a", 1200, 300, stream=2),
            kernel("compute_b", 1800, 100, stream=2),
        ]
        rep = te.analyze_events(events, REGEX, steps=1)
        self.assertEqual(rep["n_collectives"], 2)
        # first: 1000 - (300+100) = 600 exposed; second: 1000 exposed
        self.assertAlmostEqual(rep["collective_exposed_ms"], 1.6, places=3)
        self.assertAlmostEqual(rep["collective_hidden_ms"], 0.4, places=3)
        self.assertAlmostEqual(rep["hidden_pct"], 20.0, places=3)
        self.assertAlmostEqual(rep["per_step"]["exposed_ms"], 1.6, places=3)
        self.assertAlmostEqual(rep["per_step"]["collective_calls"], 2.0)

    def test_same_stream_compute_does_not_hide(self):
        events = [
            kernel("mcclKernel_AllReduce_FC2_Sum_mccl_bfloat16(fcinfo)", 1000, 500, stream=3),
            kernel("compute_same_stream", 1100, 200, stream=3),
        ]
        rep = te.analyze_events(events, REGEX, steps=1)
        self.assertAlmostEqual(rep["collective_hidden_ms"], 0.0, places=6)
        self.assertAlmostEqual(rep["collective_exposed_ms"], 0.5, places=3)

    def test_args_based_collective_detection(self):
        events = [
            kernel("some_comm_kernel(fcinfo)", 1000, 100, stream=1,
                   **{"Collective name": "allreduce"}),
            kernel("mcclKernel_AllReduce_FC4_LL_Sum_mccl_bfloat16(fcinfo)", 2000, 50),
        ]
        rep = te.analyze_events(events, REGEX, steps=1)
        self.assertEqual(rep["n_collectives"], 2)

    def test_bucket_attribution_from_stack(self):
        attn_stack = [{"filename": "deepseek_v4.py", "line": 2684,
                       "name": "DeepseekV4Attention._project_wo_b"}]
        moe_stack = [{"filename": "deepseek_v2.py", "line": 1438,
                      "name": "DeepseekV2MoE.forward"},
                     {"filename": "deepseek_v4.py", "line": 3495,
                      "name": "DeepseekV4DecoderLayer.forward"}]
        engram_stack = [{"filename": "engram.py", "line": 921,
                         "name": "Engram._reduce_owned_rows"}]
        draft_stack = [{"filename": "deepseek_v4_dspark.py", "line": 700,
                        "name": "DSparkV4Stage._run_ffn"}]
        events = [
            cpu("record_param_comms", 900, 50, ext=10, stack=attn_stack),
            cpu("record_param_comms", 1900, 50, ext=11, stack=moe_stack),
            cpu("record_param_comms", 2900, 50, ext=12, stack=engram_stack),
            cpu("record_param_comms", 3900, 50, ext=13, stack=draft_stack),
            kernel("mcclKernel_AllReduce_FC8_Sum_a", 1000, 100, **{"External id": 10}),
            kernel("mcclKernel_AllReduce_FC8_Sum_b", 2000, 100, **{"External id": 11}),
            kernel("mcclKernel_AllReduce_FC2_Sum_c", 3000, 100, **{"External id": 12}),
            kernel("mcclKernel_AllReduce_FC2_Sum_d", 4000, 100, **{"External id": 13}),
        ]
        rep = te.analyze_events(events, REGEX, steps=1)
        buckets = {k: v["calls"] for k, v in rep["by_bucket"].items()}
        self.assertEqual(buckets, {"attention": 1, "moe": 1, "engram": 1, "draft": 1})
        # launch wait: kernel ts - cpu record ts
        self.assertAlmostEqual(rep["launch_wait_us"]["median"], 100.0, places=3)

    def test_steps_only_from_annotations(self):
        events = [
            kernel("mcclKernel_AllReduce_FC8_Sum", 1000, 100),
            {"ph": "X", "cat": "user_annotation", "name": "step[DECODE bs=15]",
             "ts": 500.0, "dur": 1.0, "pid": 1, "tid": 1},
            {"ph": "X", "cat": "user_annotation", "name": "step[DECODE bs=15]",
             "ts": 2500.0, "dur": 1.0, "pid": 1, "tid": 1},
        ]
        rep = te.analyze_events(events, REGEX, steps=None)
        self.assertEqual(rep["steps"], 2)
        self.assertAlmostEqual(rep["per_step"]["exposed_ms"], 0.05, places=3)
        rep2 = te.analyze_events(events, REGEX, steps=10)
        self.assertEqual(rep2["steps"], 10)

    def test_gzip_cli_roundtrip(self):
        import gzip
        events = [
            kernel("mcclKernel_AllReduce_FC8_Sum", 1000, 500, stream=1),
            kernel("compute", 1100, 100, stream=2),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x-DECODE.trace.json.gz")
            with gzip.open(path, "wt") as f:
                json.dump({"traceEvents": events,
                           "distributedInfo": {"rank": 0, "world_size": 8}}, f)
            out = os.path.join(tmp, "out.json")
            rc = te.main(["--trace", path, "--steps", "1", "--json", out])
            self.assertEqual(rc, 0)
            with open(out) as f:
                doc = json.load(f)
            self.assertEqual(doc["n_collectives"], 1)
            self.assertAlmostEqual(doc["collective_exposed_ms"], 0.4, places=3)
            self.assertEqual(doc["rank"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
