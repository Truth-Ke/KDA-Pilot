# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Modified for KDA-Pilot. Derived from the MetaX backend in Truth-Ke/kda
# (https://github.com/Truth-Ke/kda, platforms/metax.py), which is a fork of
# NVlabs/kda. Upstream source code is Apache-2.0; see platforms/NOTICE.md.
#
# Changes from upstream: this is a deliberately reduced backend. It keeps only
# environment preparation and device probing. The upstream snapshot, XCORE
# clock, mcTracer/mcProfiler and RSI machinery is intentionally NOT ported --
# KDA-Pilot tasks own their own build, correctness and benchmark contracts.
# Added: MACA_CLANG_PATH / CUCC_CMAKE_ENTRY, ucx + mxdriver library paths,
# interpreter-bin PATH repair, optional (non-fatal) cucc discovery, cmake_maca
# discovery, and an mx-smi provenance string for the benchmark harness.

"""MetaX MACA environment preparation and device probing for KDA-Pilot tasks.

Scope is intentionally narrow: merge the MACA SDK into a child environment,
find the compilers a task may need, and identify one physical GPU. Build,
correctness and workload rules live in the task directory, not here.

Two entry points cover the task loop:

    from platforms.metax import prepare_env, probe, device_env

    env = prepare_env(os.environ)      # merged PATH / LD_LIBRARY_PATH / SDK vars
    info = probe()                     # chip, devices, toolchain versions
    with device_env(2):                # physical GPU 2 -> logical cuda:0
        run_benchmark()

Nothing here imports torch, so it is usable from the launcher and from
provenance scripts on a machine that has no accelerator runtime.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Mapping, Sequence

DEFAULT_MACA_PATH = "/opt/maca"
TOOL_TIMEOUT_S = 30.0

PATH_ENV_KEYS = (
    "MACA_PATH",
    "CUCC_PATH",
    "CUDA_PATH",
    "MACA_CLANG_PATH",
    "PATH",
    "LD_LIBRARY_PATH",
)
DEVICE_ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES")
ENV_KEYS = PATH_ENV_KEYS + DEVICE_ENV_KEYS

# mx-smi -L lines look like:
#   GPU#0    MXC500      0000:08:00.0   Available (UUID: GPU-f0e27b94-...)
_DEVICE_RE = re.compile(r"^GPU#(\d+)\s+(\S+)\s+(.*)$")
_UUID_RE = re.compile(r"UUID:\s*([^\s)]+)")
_PCI_RE = re.compile(r"\b([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])\b")
_VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.]+)?")
_CHIP_ALIASES = {"MXC500": "C500", "MXC550": "C550"}


@dataclass(frozen=True)
class ToolRun:
    """Result of one tool invocation. stdout and stderr are kept separately."""

    stdout: str
    stderr: str
    returncode: int | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.returncode == 0

    @property
    def output(self) -> str:
        # Compilers frequently print their version banner to stderr.
        return self.stdout + self.stderr


@dataclass
class MetaXProbe:
    chip: str | None = None
    devices: tuple[dict[str, str], ...] = ()
    selected: dict[str, str] | None = None
    versions: dict[str, str | None] = field(default_factory=dict)
    tools: dict[str, str | None] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    problems: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "chip": self.chip,
            "devices": list(self.devices),
            "selected": self.selected,
            "versions": dict(self.versions),
            "tools": dict(self.tools),
            "problems": list(self.problems),
        }


def _run(
    command: Sequence[str],
    env: Mapping[str, str],
    timeout: float = TOOL_TIMEOUT_S,
) -> ToolRun:
    try:
        proc = subprocess.run(
            list(command),
            env=dict(env),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        return ToolRun("", "", None, f"not found: {exc}")
    except PermissionError as exc:
        return ToolRun("", "", None, f"not executable: {exc}")
    except subprocess.TimeoutExpired:
        return ToolRun("", "", None, f"timed out after {timeout:.0f} s")
    except OSError as exc:
        return ToolRun("", "", None, str(exc))
    return ToolRun(proc.stdout or "", proc.stderr or "", proc.returncode)


def _first_line(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _prepend_unique(existing: str, entries: Sequence[str]) -> str:
    """Put entries at the front of a path list, keeping every original entry.

    Unlike the upstream helper, an entry that is already present is *promoted*
    to its requested position rather than left where it was. KDA-Pilot needs
    the SDK and the active interpreter to win over whatever a login shell left
    behind; a stale earlier entry silently shadowing the SDK is exactly the
    failure this backend exists to prevent.
    """
    parts = [part for part in existing.split(os.pathsep) if part]
    for entry in reversed([entry for entry in entries if entry]):
        if entry in parts:
            parts.remove(entry)
        parts.insert(0, entry)
    return os.pathsep.join(parts)


def _interpreter_bin() -> str | None:
    """Directory holding the running Python.

    The MetaX SGLang container does NOT put /opt/conda/bin on PATH. Tasks invoke
    /opt/conda/bin/python by absolute path so a non-login shell still gets the
    container's PyTorch -- but that leaves sibling tools such as `ninja`
    unreachable, and every SGLang JIT kernel path shells out to ninja. Observed
    on the target container as a RoPE JIT FileNotFoundError during model
    forward. Prepending the interpreter's own bin dir repairs that.
    """
    candidate = os.path.dirname(os.path.abspath(sys.executable))
    return candidate if os.path.isdir(candidate) else None


def prepare_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of base_env with the MACA SDK merged in.

    Existing SDK variables are preserved; only directories that actually exist
    are added to PATH / LD_LIBRARY_PATH. A variable that is set but points at a
    missing directory is an error, because silently falling back would hide a
    misconfigured container.
    """
    env = dict(os.environ if base_env is None else base_env)

    explicit_maca = env.get("MACA_PATH")
    if explicit_maca:
        maca = explicit_maca
        if not os.path.isdir(maca):
            raise RuntimeError(f"MACA_PATH does not exist: {maca}")
    elif os.path.isdir(DEFAULT_MACA_PATH):
        maca = DEFAULT_MACA_PATH
    else:
        raise RuntimeError(
            "MACA_PATH is not set and /opt/maca does not exist; "
            "set MACA_PATH to the MXMACA install directory"
        )

    explicit_bridge = env.get("CUCC_PATH")
    bridge = explicit_bridge or os.path.join(maca, "tools", "cu-bridge")
    if explicit_bridge and not os.path.isdir(bridge):
        raise RuntimeError(f"CUCC_PATH does not exist: {bridge}")

    explicit_cuda = env.get("CUDA_PATH")
    if explicit_cuda and not os.path.isdir(explicit_cuda):
        raise RuntimeError(f"CUDA_PATH does not exist: {explicit_cuda}")
    # On the target container CUDA_PATH is the cu-bridge compatibility dir,
    # NOT an NVIDIA CUDA Toolkit.
    cuda = explicit_cuda or bridge

    clang = env.get("MACA_CLANG_PATH") or os.path.join(maca, "mxgpu_llvm", "bin")
    if env.get("MACA_CLANG_PATH") and not os.path.isdir(clang):
        raise RuntimeError(f"MACA_CLANG_PATH does not exist: {clang}")

    env["MACA_PATH"] = maca
    env["CUCC_PATH"] = bridge
    env["CUDA_PATH"] = cuda
    if os.path.isdir(clang):
        env["MACA_CLANG_PATH"] = clang
    # cu-bridge CMake entry point. Only meaningful when a CMake build is used;
    # setting it unconditionally matches mcoplib's env.sh and is inert otherwise.
    env.setdefault("CUCC_CMAKE_ENTRY", "2")

    path_entries = []
    interp_bin = _interpreter_bin()
    if interp_bin:
        path_entries.append(interp_bin)
    for optional in (
        os.path.join(bridge, "bin"),
        os.path.join(maca, "bin"),
        os.path.join(maca, "mxgpu_llvm", "bin"),
        os.path.join(bridge, "tools"),
        os.path.join(maca, "ompi", "bin"),
        os.path.join(maca, "ucx", "bin"),
    ):
        if os.path.isdir(optional):
            path_entries.append(optional)
    env["PATH"] = _prepend_unique(env.get("PATH", ""), path_entries)

    lib_entries = []
    for optional in (
        os.path.join(maca, "lib"),
        os.path.join(maca, "ompi", "lib"),
        os.path.join(maca, "mxgpu_llvm", "lib"),
        os.path.join(maca, "ucx", "lib"),
        "/opt/mxdriver/lib",
    ):
        if os.path.isdir(optional):
            lib_entries.append(optional)
    env["LD_LIBRARY_PATH"] = _prepend_unique(env.get("LD_LIBRARY_PATH", ""), lib_entries)

    return env


def _tool_version(
    executable: str | None,
    env: Mapping[str, str],
    flag: str = "--version",
) -> str | None:
    if not executable or not os.path.exists(executable):
        return None
    run = _run([executable, flag], env)
    if not run.ok:
        return None
    # Some SDK wrappers exit 0 even when they failed (cmake_maca prints
    # "cmake: command not found" and returns 0). An error banner is not a version.
    if re.search(r"command not found|No such file|not recognized", run.output):
        return None
    for line in run.output.splitlines():
        match = _VERSION_RE.search(line)
        if match:
            return match.group(0)
    return _first_line(run.output)


def _discover(name: str, env: Mapping[str, str]) -> str | None:
    """Find a tool by PATH first, then by known SDK locations.

    A missing tool is a recorded fact, never an exception: a runtime-only
    container has working GPUs and no compiler, and probe() must still report
    the devices.
    """
    found = shutil.which(name, path=env.get("PATH", ""))
    if found:
        return found
    maca = env.get("MACA_PATH", "")
    for candidate in (
        os.path.join(env.get("CUCC_PATH", ""), "bin", name),
        os.path.join(env.get("CUCC_PATH", ""), "tools", name),
        os.path.join(maca, "mxgpu_llvm", "bin", name),
        os.path.join(maca, "bin", name),
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def _normalize_chip(raw: str | None) -> str | None:
    if raw is None:
        return None
    return _CHIP_ALIASES.get(raw, raw)


def _parse_devices(text: str) -> tuple[str | None, tuple[dict[str, str], ...]]:
    devices: dict[int, dict[str, str]] = {}
    unrecognized: list[str] = []
    unavailable: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _DEVICE_RE.match(line)
        if not match:
            # mx-smi prints a version banner before the device list.
            if not line.startswith("GPU#"):
                continue
            unrecognized.append(line)
            continue
        index = int(match.group(1))
        model = match.group(2)
        rest = match.group(3)
        if "not available" in rest.lower() or "unavailable" in rest.lower():
            unavailable.append(line)
            continue
        uuid_match = _UUID_RE.search(rest)
        if uuid_match is None:
            raise ValueError(f"GPU#{index} has no UUID and is not usable: {line}")
        bus_match = _PCI_RE.search(rest)
        entry = {
            "index": str(index),
            "model": model,
            "pci_bus_id": bus_match.group(1) if bus_match else "",
            "uuid": uuid_match.group(1),
        }
        if index in devices and devices[index]["model"] != model:
            raise ValueError(
                f"GPU#{index} reported with two models: "
                f"{devices[index]['model']} and {model}"
            )
        devices[index] = entry
    if not devices:
        if unrecognized:
            raise ValueError(f"unrecognized output: {unrecognized[0]}")
        if unavailable:
            raise ValueError(
                "no usable MetaX devices; first is not available: " + unavailable[0]
            )
        return None, ()
    models = sorted({entry["model"] for entry in devices.values()})
    chip = models[0] if len(models) == 1 else "mixed"
    return _normalize_chip(chip), tuple(devices[i] for i in sorted(devices))


def _parse_versions(text: str) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for key, pattern in (
        ("maca", r"MACA\s*:\s*(\S+)"),
        ("kmd", r"KMD\s*:\s*(\S+)"),
        ("bios", r"BIOS\s*:\s*(\S+)"),
    ):
        match = re.search(pattern, text)
        versions[key] = match.group(1) if match else None
    return versions


def _select_device(
    devices: Sequence[dict[str, str]], ambient_env: Mapping[str, str]
) -> dict[str, str] | None:
    """Resolve the visibility variables to one physical device.

    Returns None when the selection is ambiguous (more than one token, or two
    variables disagreeing about which card is meant). Ambiguity is reported,
    never guessed: a benchmark attributed to the wrong GPU is worse than no
    benchmark.
    """
    by_index = {entry["index"]: entry for entry in devices}
    by_uuid = {entry["uuid"]: entry for entry in devices}
    filters: list[tuple[str, str, dict[str, str]]] = []
    for name in DEVICE_ENV_KEYS:
        if name not in ambient_env:
            continue
        tokens = [t.strip() for t in ambient_env[name].split(",") if t.strip()]
        if len(tokens) != 1:
            return None
        entry = by_index.get(tokens[0]) or by_uuid.get(tokens[0])
        if entry is None:
            return None
        filters.append((name, ambient_env[name], entry))
    if not filters:
        selected = dict(by_index.get("0", devices[0])) if devices else None
        if selected is not None:
            selected["visibility"] = "unset"
            selected["visibility_vars"] = {}
        return selected
    identities = {entry["pci_bus_id"] or entry["uuid"] for _, _, entry in filters}
    if len(identities) > 1:
        return None
    name, value, entry = filters[0]
    selected = dict(entry)
    selected["visibility"] = f"{name}={value}"
    selected["visibility_vars"] = {
        key: ambient_env[key] for key in DEVICE_ENV_KEYS if key in ambient_env
    }
    return selected


def probe(base_env: Mapping[str, str] | None = None) -> MetaXProbe:
    """Collect chip, device list, toolchain paths and SDK versions."""
    ambient = dict(os.environ if base_env is None else base_env)
    env = prepare_env(ambient)
    problems: list[str] = []

    mx_smi = _discover("mx-smi", env)
    if not mx_smi:
        raise RuntimeError("mx-smi not found; cannot identify MetaX devices")
    listing = _run([mx_smi, "-L"], env)
    if not listing.ok:
        raise RuntimeError(f"mx-smi -L failed: {listing.error or listing.output}")
    chip, devices = _parse_devices(listing.output)
    if not devices:
        raise RuntimeError("mx-smi -L reported no usable MetaX devices")

    version_run = _run([mx_smi, "--show-version"], env)
    versions = _parse_versions(version_run.output) if version_run.ok else {}
    versions["mx-smi"] = _tool_version(mx_smi, env)

    tools: dict[str, str | None] = {"mx-smi": mx_smi}
    for name in ("mxcc", "cucc", "cmake_maca", "ninja"):
        tools[name] = _discover(name, env)
    tool_versions = {
        name: _tool_version(path, env) for name, path in tools.items() if path
    }
    for name in ("mxcc", "cucc"):
        if tools.get(name) is None:
            problems.append(f"{name} not found (needed only for source builds)")

    selected = _select_device(devices, ambient)
    if selected is None and any(k in ambient for k in DEVICE_ENV_KEYS):
        problems.append(
            "device visibility is ambiguous; set exactly one physical id in "
            "CUDA_VISIBLE_DEVICES and MACA_VISIBLE_DEVICES"
        )

    return MetaXProbe(
        chip=chip,
        devices=devices,
        selected=selected,
        versions=versions,
        tools={**tools, **{f"{k}_version": v for k, v in tool_versions.items()}},
        env={key: env.get(key, "") for key in PATH_ENV_KEYS},
        problems=tuple(problems),
    )


def apply_device(env: Mapping[str, str], device: int | str | None) -> dict[str, str]:
    """Pin both visibility variables for a child process.

    A one-token filter renumbers the chosen physical card to logical 0, so the
    runner always uses `cuda:0`. Record the physical id / PCI bus / UUID from
    probe() as provenance -- never the logical index.
    """
    merged = dict(env)
    if device is None:
        return merged
    for key in DEVICE_ENV_KEYS:
        merged[key] = str(device)
    return merged


@contextmanager
def device_env(device: int | str | None):
    """Pin the visibility variables while a backend reads os.environ."""
    if device is None:
        yield
        return
    saved = {key: os.environ.get(key) for key in DEVICE_ENV_KEYS}
    try:
        for key in DEVICE_ENV_KEYS:
            os.environ[key] = str(device)
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def mx_smi_summary(env: Mapping[str, str] | None = None) -> str:
    """Device-state string for benchmark provenance (replaces nvidia-smi).

    Fails soft: provenance must never be the reason a benchmark run dies.
    """
    try:
        merged = prepare_env(env)
        mx_smi = _discover("mx-smi", merged)
        if not mx_smi:
            return "unavailable: mx-smi not found"
        run = _run([mx_smi], merged, timeout=10.0)
        if not run.ok:
            return f"unavailable: {run.error or run.output.strip()[:200]}"
        return run.output.strip()
    except Exception as exc:  # provenance is best-effort by contract
        return f"unavailable: {exc}"


def _main(argv: Sequence[str]) -> int:
    import argparse
    import json
    import shlex

    parser = argparse.ArgumentParser(description="Probe the MetaX MACA platform.")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--device", help="physical GPU id to resolve")
    parser.add_argument("--env", action="store_true", help="print merged env as shell exports")
    args = parser.parse_args(list(argv))

    ambient = dict(os.environ)
    if args.device is not None:
        ambient = apply_device(ambient, args.device)
    if args.env:
        for key, value in prepare_env(ambient).items():
            if key in ENV_KEYS:
                print(f"export {key}={shlex.quote(value)}")
        return 0
    info = probe(ambient)
    if args.json:
        print(json.dumps(info.as_dict(), indent=2))
        return 0
    print(f"chip:     {info.chip}")
    print(f"devices:  {len(info.devices)}")
    for entry in info.devices:
        print(f"  GPU#{entry['index']} {entry['model']} {entry['pci_bus_id']} {entry['uuid']}")
    print(f"versions: {info.versions}")
    for name in ("mxcc", "cucc", "cmake_maca", "ninja"):
        print(f"{name + ':':10s}{info.tools.get(name)}")
    if info.selected:
        print(f"selected: physical {info.selected['index']} ({info.selected['pci_bus_id']})")
    for problem in info.problems:
        print(f"problem:  {problem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))