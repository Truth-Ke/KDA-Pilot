"""During-run NUMA/memory monitor for e2e arms (policy §8.3).

Run on the GPU host while an arm is active:
  python3 scripts/gate3_numastat.py --pid auto --rounds 3 --interval 60 \
      --out runs/gate3c/numastat.jsonl

Each round records `numactl --hardware`, `numastat -m`, `numastat -p <pid>`,
`free -g` and /proc/pressure/memory, computes each NUMA node's free headroom,
and prints/records STOP when any node has <10% free (policy: stop adding
load).  `--pid auto` finds the service child via
`pgrep -f 'python -m sglang.launch_server'` (the pidfile PID is the subreaper
supervisor, not the service).

Never binds memory: this script only reads counters.
"""
import argparse
import json
import os
import re
import subprocess
import time


def run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return {"rc": out.returncode, "out": out.stdout.strip(),
                "err": out.stderr.strip()[:1000]}
    except Exception as exc:  # noqa: BLE001
        return {"rc": None, "out": "", "err": repr(exc)}


def service_pid():
    got = run(["pgrep", "-f", "python -m sglang.launch_server"])
    if got["rc"] == 0 and got["out"]:
        return int(got["out"].split()[0])
    return None


def node_headroom(hw_out):
    """Parse numactl --hardware 'node N size/free' lines."""
    sizes, frees = {}, {}
    for line in hw_out.splitlines():
        m = re.match(r"node (\d+) size:\s+(\d+) MB", line)
        if m:
            sizes[int(m.group(1))] = int(m.group(2))
            continue
        m = re.match(r"node (\d+) free:\s+(\d+) MB", line)
        if m:
            frees[int(m.group(1))] = int(m.group(2))
    nodes = {}
    for n, size in sizes.items():
        free = frees.get(n, 0)
        nodes[n] = {"size_mb": size, "free_mb": free,
                    "free_ratio": round(free / size, 4) if size else None}
    return nodes


def one_round(pid, out_path):
    hw = run(["numactl", "--hardware"])
    nodes = node_headroom(hw["out"])
    ratios = [v["free_ratio"] for v in nodes.values()
              if v["free_ratio"] is not None]
    min_ratio = min(ratios) if ratios else None
    stop = min_ratio is not None and min_ratio < 0.10
    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pid": pid,
        "nodes": nodes,
        "min_free_ratio": min_ratio,
        "stop": bool(stop),
        "numactl_hardware": hw,
        "numastat_m": run(["numastat", "-m"]),
        "numastat_p": run(["numastat", "-p", str(pid)]) if pid else None,
        "free_g": run(["free", "-g"]),
        "pressure_memory": run(["sh", "-c",
                                "cat /proc/pressure/memory 2>/dev/null"]),
    }
    with open(out_path, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps({"ts": rec["timestamp"], "pid": pid,
                      "min_free_ratio": min_ratio, "stop": stop,
                      "nodes": nodes}))
    return stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", default="auto")
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pid = None if args.pid == "auto" else int(args.pid)
    for i in range(args.rounds):
        if args.pid == "auto":
            pid = service_pid()
        stop = one_round(pid, args.out)
        if stop:
            print("STOP: a NUMA node has <10% free (policy §8.3)")
            raise SystemExit(2)
        if i + 1 < args.rounds:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
