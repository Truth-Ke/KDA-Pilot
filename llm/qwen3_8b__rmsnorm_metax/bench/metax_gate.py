"""Program-level MetaX gates for the standalone benchmark.

KDA-Pilot's discipline is that "same arch, same card, idle, symmetric both
sides" is a PRECONDITION for data validity, and the parts that can be enforced
in code must be -- a prompt rule the agent skips is not a gate. On NVIDIA this
lives in benchmark.py as a REMOTE_GPU_ID / nvidia-smi check. This is the MACA
equivalent, kept in its own module so bench/benchmark.py stays a near-verbatim
copy of the shared template.

Three gates:
  * device identity: REMOTE_GPU_ID must be set and equal the single token of
    CUDA_VISIBLE_DEVICES, so results cannot be attributed to the wrong card.
  * idle: no foreign compute process, utilization <= 5%, memory <= 2 GiB, both
    before and after. Inside a container PIDs cannot be attributed to an owner,
    so memory-only pollution is rejected too.
  * isolation: no sglang module may be loaded in the measurement process.
"""

from __future__ import annotations

import hashlib
import os
import re
import socket
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

UTIL_MAX_PCT = 5.0
MEM_MAX_MIB = 2048.0

_DEVICE_ROW = re.compile(r"^\|\s*(\d+)\s+MetaX\s+\S+\s*\|")
_UTIL = re.compile(r"\|\s*(\d+)%\s")
_MEM = re.compile(r"\|\s*(\d+)/(\d+)\s*MiB\s*\|")
_PROC_ROW = re.compile(r"^\|\s*(\d+)\s+(\d+)\s+(.+?)\s+(\d+)\s*\|")


def run_identity(task_dir: Path) -> dict:
    """Identify a run and the task code used in a task-only remote bundle."""
    code = hashlib.sha256()
    bench = task_dir / "bench"
    sources = [bench / name for name in ("benchmark.py", "adapter.py", "metax_gate.py")]
    for arm in ("baseline", "solution"):
        root = task_dir / arm
        sources.extend(
            path for path in root.rglob("*")
            if path.suffix in {".py", ".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".cuh"}
            and not any(part.startswith(".") for part in path.relative_to(root).parts)
        )
    for path in sorted(sources):
        if path.is_file():
            code.update(path.relative_to(task_dir).as_posix().encode() + b"\0")
            code.update(hashlib.sha256(path.read_bytes()).digest())

    packages = {}
    for package in ("flashinfer", "sglang-kernel", "triton", "mcoplib"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    return {
        "run_id": uuid4().hex,
        "mode": "AA" if os.environ.get("KDA_AA") == "1" else "AB",
        "task_code_sha256": code.hexdigest(),
        "runtime_packages": packages,
        "hostname": socket.gethostname(),
    }


def host_load() -> dict:
    """CPU contention, which the GPU-idle gate cannot see.

    A mcTriton candidate is Python-dispatch-bound, so concurrent benchmarks on
    OTHER GPUs still inflate its wall time while barely touching a C++ baseline.
    Measured on this container: with sibling workers at 400%+ CPU, the decode
    row read 13.9 us instead of 8.2 us -- an asymmetric, artefactual regression.
    Record it so a reviewer can tell contention from a real slowdown.
    """
    try:
        with open("/proc/loadavg", encoding="utf-8") as handle:
            parts = handle.read().split()
        return {"load1": float(parts[0]), "load5": float(parts[1]),
                "nproc": os.cpu_count() or 0}
    except (OSError, ValueError, IndexError):
        return {"load1": None, "load5": None, "nproc": os.cpu_count() or 0}


def xcore_clock(physical_id: int) -> int | None:
    """XCORE MHz for one card.

    Measured on this C500: idle 428 MHz, sustained load 1125 MHz -- a 2.63x
    ratio, with a visible ramp latency (the first sample under load was still
    428). A benchmark whose warmup is too short to reach boost measures a
    different machine than one that does. Record it so a reviewer can tell.
    Cross-validated by two independent sources: the reference kda backend's
    idle/boost thresholds (<500 / >=900 MHz) and the MetaX skill index's
    mx-performance-env-check / host-perf-preset requirements.
    """
    try:
        out = subprocess.check_output(
            ["mx-smi", "--show-clock", "-i", str(physical_id)],
            text=True, timeout=15,
        )
        match = re.search(r"XCORE\s*:\s*(\d+)\s*MHz", out)
        return int(match.group(1)) if match else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def power_mode(physical_id: int) -> str | None:
    """Normal vs High. This machine reports Normal; changing it is a host-wide
    action affecting other tenants, so it is recorded, never set."""
    try:
        out = subprocess.check_output(
            ["mx-smi", "--show-power-mode", "-i", str(physical_id)],
            text=True, timeout=15,
        )
        match = re.search(r"mode\s*:\s*(\S+)", out)
        return match.group(1) if match else None
    except (OSError, subprocess.SubprocessError):
        return None


def device_state(physical_id: int) -> dict:
    """Parse mx-smi for one physical GPU."""
    text = subprocess.check_output(["mx-smi"], text=True, timeout=30)
    lines = text.splitlines()
    util = mem_used = mem_total = None
    for i, line in enumerate(lines):
        match = _DEVICE_ROW.match(line)
        if not match or int(match.group(1)) != physical_id:
            continue
        u = _UTIL.search(line)
        util = float(u.group(1)) if u else None
        for follow in lines[i + 1 : i + 3]:
            m = _MEM.search(follow)
            if m:
                mem_used, mem_total = float(m.group(1)), float(m.group(2))
                break
        break
    procs = []
    for line in lines:
        p = _PROC_ROW.match(line)
        if p and int(p.group(1)) == physical_id:
            procs.append({"pid": int(p.group(2)), "name": p.group(3).strip(),
                          "mem_mib": float(p.group(4))})
    return {"physical_id": physical_id, "util_pct": util, "mem_used_mib": mem_used,
            "mem_total_mib": mem_total, "compute_processes": procs,
            "host_load": host_load(),
            "xcore_mhz": xcore_clock(physical_id),
            "power_mode": power_mode(physical_id)}


def assert_device_identity() -> int:
    remote = os.environ.get("REMOTE_GPU_ID")
    if remote is None:
        raise SystemExit("REMOTE_GPU_ID must be set to the physical MetaX GPU id")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    maca_visible = os.environ.get("MACA_VISIBLE_DEVICES", "").strip()
    if visible.strip() != remote or (maca_visible and maca_visible != remote):
        raise SystemExit(
            f"REMOTE_GPU_ID={remote} does not match single-device visibility "
            f"(CUDA_VISIBLE_DEVICES={visible!r}, MACA_VISIBLE_DEVICES={maca_visible!r}); "
            "refusing to measure on an ambiguous device"
        )
    return int(remote)


def _own_pids() -> set[int]:
    """This process and its children. The end-of-run check must reject FOREIGN
    compute apps, not the benchmark itself."""
    pids = {os.getpid()}
    try:
        out = subprocess.check_output(
            ["ps", "-o", "pid=", "--ppid", str(os.getpid())], text=True, timeout=10
        )
        pids.update(int(tok) for tok in out.split())
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return pids


def assert_idle(physical_id: int, stage: str) -> dict:
    state = device_state(physical_id)
    own = _own_pids()
    state["compute_processes"] = [
        p for p in state["compute_processes"] if p["pid"] not in own
    ]
    problems = []
    if state["util_pct"] is None:
        problems.append("could not read utilization from mx-smi")
    elif state["util_pct"] > UTIL_MAX_PCT:
        problems.append(f"utilization {state['util_pct']}% > {UTIL_MAX_PCT}%")
    if state["mem_used_mib"] is None:
        problems.append("could not read memory from mx-smi")
    elif state["mem_used_mib"] > MEM_MAX_MIB:
        problems.append(f"memory {state['mem_used_mib']} MiB > {MEM_MAX_MIB} MiB")
    if state["compute_processes"]:
        names = ", ".join(p["name"] for p in state["compute_processes"])
        problems.append(f"compute processes present: {names}")
    if problems:
        raise SystemExit(f"GPU {physical_id} not idle at {stage}: " + "; ".join(problems))
    return state


def assert_no_banned_imports() -> None:
    import sys

    banned = [m for m in sys.modules if m == "sglang" or m.startswith("sglang.")]
    if banned:
        raise SystemExit(
            "task-local isolation violated; sglang modules loaded: "
            + ", ".join(sorted(banned)[:5])
        )
