#!/usr/bin/env python3
"""Sample XCORE while a command runs, so the clock ramp is in the record.

XCORE goes 428 MHz idle -> 1125 MHz under load on C500, with a visible delay.
A benchmark whose warmup is shorter than that delay measures the idle clock,
and a profile taken during the ramp cannot be compared with one taken after it.

    # wrap any command
    python clock_watch.py -- python my_harness.py
    python clock_watch.py --gpu 2 --interval 0.3 -- python my_harness.py

    # or just sample the current state for N seconds
    python clock_watch.py --seconds 5 --gpu 2

Prints the observed range, median and time of the first peak sample, then
exits with the wrapped command's status.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import threading
import time


def selected_gpu() -> str:
    """Use the physical id of a single-card task for mx-smi."""
    for key in ("KDA_GPU_ID", "REMOTE_GPU_ID", "CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES"):
        if os.getenv(key):
            return os.environ[key]
    return "0"


def read_clock(gpu: int) -> int | None:
    try:
        out = subprocess.check_output(
            ["mx-smi", "--show-clock", "-i", str(gpu)], text=True, timeout=15
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"XCORE\s*:\s*(\d+)\s*MHz", out)
    return int(m.group(1)) if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=selected_gpu())
    ap.add_argument("--interval", type=float, default=0.3)
    ap.add_argument("--seconds", type=float, default=None,
                    help="sample for this long instead of wrapping a command")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd

    samples: list[tuple[float, int]] = []
    stop = threading.Event()

    def sampler() -> None:
        t0 = time.time()
        while not stop.is_set():
            c = read_clock(args.gpu)
            if c is not None:
                samples.append((time.time() - t0, c))
            stop.wait(args.interval)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    if args.seconds is not None:
        time.sleep(args.seconds)
        stop.set()
        th.join(timeout=2)
        rc = 0
    else:
        if not cmd:
            print("nothing to run; pass a command after --", file=sys.stderr)
            stop.set()
            return 2
        t0 = time.time()
        rc = subprocess.call(cmd)
        elapsed = time.time() - t0
        stop.set()
        th.join(timeout=2)
        print(f"\nwrapped command: rc={rc} wall={elapsed:.2f}s")

    if not samples:
        print("no clock samples (is mx-smi available?)")
        return rc
    vals = [c for _, c in samples]
    print(f"samples={len(vals)} min={min(vals)} max={max(vals)} "
          f"median={int(statistics.median(vals))} MHz")
    peak_time = samples[vals.index(max(vals))][0]
    print(f"first={vals[0]} last={vals[-1]} MHz, first observed peak at t+{peak_time:.2f}s")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
