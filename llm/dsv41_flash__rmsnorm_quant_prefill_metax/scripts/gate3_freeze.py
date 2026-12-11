"""Gate 3 freeze manifest (policy 12 §7.1). CPU-only read of the serving host.

Records the compared objects: source identity, start script and patched
layernorm.py hashes, patch manifest, library/image facts, model/config hash,
server command and the key deployment settings. Run once per window (or per
arm) on the service host; never starts/stops the service.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys


def sha256(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pkg_version(name):
    try:
        return md.version(name)
    except Exception:
        return None


def source_base_version(source_path):
    """BASE_VERSION from python/sglang/_build_version.py (0.5.22 on this tree).

    The installed dist metadata says 0.5.21+detached...; at runtime
    sglang.version.with_base_version() rewrites the leading version to
    BASE_VERSION, so the serving framework reports 0.5.22+detached...
    """
    p = os.path.join(source_path, "python", "sglang", "_build_version.py")
    if not os.path.exists(p):
        return None
    import re
    with open(p) as f:
        m = re.search(r'BASE_VERSION\s*=\s*"([^"]+)"', f.read())
    return m.group(1) if m else None


def runtime_version(dist, base):
    if not dist or not base:
        return dist
    import re
    return re.sub(r"^\d+\.\d+\.\d+", base, dist, count=1)


def read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:
        return None


def meminfo():
    txt = read_text("/proc/meminfo")
    if not txt:
        return None
    out = {}
    for line in txt.splitlines():
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemFree", "MemAvailable", "SwapTotal",
                 "SwapFree"):
            out[k] = v.strip()
    return out


def numactl_hardware():
    """policy 12 §8.2: record nodes/per-node memory before service start."""
    try:
        r = subprocess.run(["numactl", "--hardware"], capture_output=True,
                           text=True, timeout=10)
        return r.stdout.strip() or r.stderr.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e!r}"


def git_info(path):
    if not os.path.isdir(os.path.join(path, ".git")):
        return {"git": "absent", "note": "serving tree has no .git; local "
                "mirror HEAD a5817cbe (merge of release/v0.5.22-cr1-v1, "
                "operator change c30e4a83)"}
    out = {}
    for key, cmd in (("head", ["git", "-C", path, "rev-parse", "HEAD"]),
                     ("status_porcelain",
                      ["git", "-C", path, "status", "--porcelain"])):
        try:
            out[key] = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            out[key] = f"error: {e!r}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="/root/metax_sglang")
    ap.add_argument("--start-script", default="/root/metax_sglang_start_0522.sh")
    ap.add_argument("--layer-norm",
                    default="/root/metax_sglang/python/sglang/srt/layers/"
                            "layernorm.py")
    ap.add_argument("--patch-file", default="")
    ap.add_argument("--model-config",
                    default="/mx-data/models/DeepSeek-V4.1-Flash-W4A8-"
                            "PerChannel/config.json")
    ap.add_argument("--server-command", default="")
    ap.add_argument("--server-log", default="")
    ap.add_argument("--service-pid", type=int, default=0)
    args = ap.parse_args()

    model = {}
    if os.path.exists(args.model_config):
        with open(args.model_config) as f:
            cfg = json.load(f)
        tc = cfg.get("text_config", cfg)
        model = {"config_path": args.model_config,
                 "config_sha256": sha256(args.model_config),
                 "hidden_size": tc.get("hidden_size"),
                 "rms_norm_eps": tc.get("rms_norm_eps"),
                 "moe_intermediate_size": tc.get("moe_intermediate_size"),
                 "n_routed_experts": tc.get("n_routed_experts"),
                 "num_experts_per_tok": tc.get("num_experts_per_tok"),
                 "quant_method": (cfg.get("compression_config", {}) or {}).get(
                     "quant_method")}

    server_command = args.server_command
    env_keys = {}
    if args.service_pid and os.path.exists(f"/proc/{args.service_pid}/cmdline"):
        with open(f"/proc/{args.service_pid}/cmdline", "rb") as f:
            server_command = server_command or f.read().replace(b"\0", b" ").decode(
                errors="ignore").strip()
        with open(f"/proc/{args.service_pid}/environ", "rb") as f:
            for kv in f.read().split(b"\0"):
                if b"=" in kv:
                    k, v = kv.split(b"=", 1)
                    k = k.decode(errors="ignore")
                    if k.startswith(("MX_", "SGLANG_", "MCCL_", "CUDA_")):
                        env_keys[k] = v.decode(errors="ignore")

    doc = {
        "timestamp": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": {"hostname": platform.node(), "uname": platform.uname()._asdict(),
                 "os_release": open("/etc/os-release").read()
                 if os.path.exists("/etc/os-release") else None},
        "source": {"path": args.source, **git_info(args.source),
                   "start_script": args.start_script,
                   "start_script_sha256": sha256(args.start_script),
                   "layernorm_py": args.layer_norm,
                   "layernorm_sha256": sha256(args.layer_norm),
                   "patch_file": args.patch_file,
                   "patch_sha256": sha256(args.patch_file)},
        "versions": {
            "sglang_dist": pkg_version("sglang"),
            "sglang_source_base_version": source_base_version(args.source),
            "sglang_runtime_version": runtime_version(
                pkg_version("sglang"), source_base_version(args.source)),
            "sglang_kernel": pkg_version("sglang_kernel"),
            "torch": pkg_version("torch"),
            "triton": pkg_version("triton"),
            "mcoplib": pkg_version("mcoplib"),
            "flashinfer": pkg_version("flashinfer"),
            "maca_runtime": "3.10.0.10 (torch 2.10.0+metax3.10.0.4.dsv41)",
        },
        "model": model,
        "deployment": {"tp": 8, "pp": 1, "dp": 1, "ep": 1,
                       "server_command": server_command,
                       "env_selected": env_keys,
                       "server_log": args.server_log,
                       "service_cgroup": read_text(
                           f"/proc/{args.service_pid}/cgroup")
                       if args.service_pid else None},
        "memory": {
            "meminfo": meminfo(),
            "cgroup_memory_max": read_text("/sys/fs/cgroup/memory.max"),
            "pressure_memory": read_text("/proc/pressure/memory"),
            "numactl_hardware": numactl_hardware(),
        },
        "hardware": {"gpu_model": "MetaX C550-PL", "gpu_count": 8,
                     "pci": "see mx-smi --show-inventory"},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print(json.dumps(doc, indent=2)[:1200])
    print("FREEZE ->", args.out)


if __name__ == "__main__":
    sys.exit(main())
