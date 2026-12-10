"""Program-level MetaX gates for the standalone benchmark.

KDA-Pilot's discipline is that "same arch, same card, idle, symmetric both
sides" is a PRECONDITION for data validity, and the parts that can be enforced
in code must be -- a prompt rule the agent skips is not a gate. On NVIDIA this
lives in benchmark.py as a REMOTE_GPU_ID / nvidia-smi check. This is the MACA
equivalent, kept in its own module so bench/benchmark.py stays a near-verbatim
copy of the shared template.

Three gates:
  * device identity: REMOTE_GPU_ID must be set and equal the first token of
    CUDA_VISIBLE_DEVICES, so results cannot be attributed to the wrong card.
  * idle: no foreign compute process, utilization <= 5%, memory <= 2 GiB, both
    before and after. Inside a container PIDs cannot be attributed to an owner,
    so memory-only pollution is rejected too.
  * isolation: no sglang module may be loaded in the measurement process.
"""

from __future__ import annotations

import os
import re
import subprocess

UTIL_MAX_PCT = 5.0
MEM_MAX_MIB = 2048.0

_DEVICE_ROW = re.compile(r"^\|\s*(\d+)\s+MetaX\s+\S+\s*\|")
_UTIL = re.compile(r"\|\s*(\d+)%\s")
_MEM = re.compile(r"\|\s*(\d+)/(\d+)\s*MiB\s*\|")
_PROC_ROW = re.compile(r"^\|\s*(\d+)\s+(\d+)\s+(.+?)\s+(\d+)\s*\|")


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
            "mem_total_mib": mem_total, "compute_processes": procs}


def assert_device_identity() -> int:
    remote = os.environ.get("REMOTE_GPU_ID")
    if remote is None:
        raise SystemExit("REMOTE_GPU_ID must be set to the physical MetaX GPU id")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    first = visible.split(",")[0].strip() if visible else ""
    if first != str(remote):
        raise SystemExit(
            f"REMOTE_GPU_ID={remote} does not match CUDA_VISIBLE_DEVICES={visible!r}; "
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


def _normalise_uuid(value: object) -> str:
    text = str(value).strip()
    return text[4:] if text.upper().startswith("GPU-") else text


def mx_smi_uuid(physical_id: int) -> str | None:
    """Physical UUID of one GPU from `mx-smi -L` (the identity source of truth)."""
    text = subprocess.check_output(["mx-smi", "-L"], text=True, timeout=30)
    prefix = f"GPU#{physical_id} "
    for line in text.splitlines():
        if line.startswith(prefix):
            marker = "UUID: "
            if marker in line:
                return line.split(marker, 1)[1].split(")", 1)[0].strip()
    return None


def assert_runtime_device(physical_id: int) -> dict:
    """The runtime's visible device 0 must be the pinned physical GPU.

    CUDA_VISIBLE_DEVICES renumbers the card to logical cuda:0, so a visibility
    mix-up would silently attribute a run to the wrong physical device. The
    UUID survives the renumbering; compare it with the mx-smi identity.
    """
    import torch

    expected = mx_smi_uuid(physical_id)
    if expected is None:
        raise SystemExit(f"could not read the UUID of physical GPU {physical_id} from mx-smi -L")
    props = torch.cuda.get_device_properties(0)
    got = _normalise_uuid(getattr(props, "uuid", ""))
    if got != _normalise_uuid(expected):
        raise SystemExit(
            f"runtime device 0 UUID {got!r} != mx-smi physical GPU {physical_id} "
            f"UUID {expected!r}; refusing to attribute measurements"
        )
    return {"physical_id": physical_id, "uuid": expected, "name": props.name}


def assert_no_banned_imports() -> None:
    import sys

    banned = [m for m in sys.modules if m == "sglang" or m.startswith("sglang.")]
    if banned:
        raise SystemExit(
            "task-local isolation violated; sglang modules loaded: "
            + ", ".join(sorted(banned)[:5])
        )