"""Freeze the compared objects for an e2e window (evidence contract §7.1).

Runs on the GPU host (where the service and the tree live) and writes
``<outdir>/freeze.json`` plus ``<outdir>/benchmark_help.txt``.  ``git`` is not
installed on this host, so the source identity is the sglang version string
printed by the start log plus sha256 hashes of the patched files, the start
script and the patch manifest; the absence of git is recorded explicitly.

Usage (host):
  /opt/conda/bin/python3 scripts/gate3_freeze.py runs/gate3c \
      --log /root/metax_sglang/launch.gate3c-aa1.log
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time


TREE = "/root/metax_sglang"
PATCHED = [
    "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py",
    "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py",
    "python/sglang/srt/environ.py",
    "python/sglang/kernels/jit/utils/compile/toolchain.py",
    "python/sglang/benchmark/serving.py",
]


def sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, cwd=None):
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                             timeout=60)
        return {"cmd": cmd, "rc": out.returncode,
                "out": out.stdout.strip(), "err": out.stderr.strip()[:2000]}
    except Exception as exc:  # noqa: BLE001
        return {"cmd": cmd, "rc": None, "out": "", "err": repr(exc)}


def parse_log(path):
    if not path or not os.path.exists(path):
        return {}
    keys = ("sglang", "sgl_kernel", "mcoplib", "Mcoplib_Version",
            "Build_Maca_Version", "Build_Torch_Version",
            "Min_Compatibility_Maca_Version", "GIT_BRANCH", "GIT_COMMIT",
            "Vllm Op Version", "SGlang Op Version", "Torch version",
            "WARNING: Release maca")
    found = {}
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip()
            for k in keys:
                if k in line and k not in found:
                    found[k] = line.strip()
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--tree", default=TREE)
    ap.add_argument("--log", default=None,
                    help="launch log to parse for versions")
    ap.add_argument("--patch-manifest",
                    default="docs/patches/0001-hashes.txt")
    ap.add_argument("--phase", choices=("pre", "post"), default="post",
                    help="pre = before the service starts (host memory "
                         "snapshot required by policy 8.2); post = with the "
                         "service up (also captures the server command)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    tree = args.tree

    server = run(["pgrep", "-af", "python -m sglang.launch_server"])
    server_cmd = None
    if server["rc"] == 0 and server["out"]:
        server_cmd = server["out"].splitlines()[0].split(" ", 1)[-1]
    pid = None
    if server["rc"] == 0 and server["out"]:
        pid = int(server["out"].split()[0])

    manifest = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "phase": args.phase,
                "hostname": os.uname().nodename,
                "uname": " ".join(os.uname()),
                "git_available": shutil.which("git") is not None,
                "tree": tree,
                "start_script_sha256": sha256(os.path.join(
                    tree, "start_0522.sh")),
                "subreaper_sha256": sha256(
                    "/root/kda-tasks/tools/subreaper_exec.py"),
                "tree_files": {p: sha256(os.path.join(tree, p))
                               for p in PATCHED},
                "patch_manifest": {
                    "path": args.patch_manifest,
                    "sha256": sha256(args.patch_manifest),
                    "content": (open(args.patch_manifest).read()
                                if os.path.exists(args.patch_manifest) else None),
                },
                "launch_log": args.log,
                "launch_log_versions": parse_log(args.log),
                "server_command": server_cmd,
                "server_pid_at_freeze": pid,
                "os_release": run(["sh", "-c",
                                   ". /etc/os-release; echo $PRETTY_NAME"]),
                "maca": run(["sh", "-c",
                             "ls /opt/maca-3.10.0/version 2>/dev/null; "
                             "cat /opt/maca-3.10.0/version 2>/dev/null"]),
                "mx_smi_version": run(["mx-smi", "--version"]),
                "pip_mcoplib": run(["/opt/conda/bin/pip", "show", "mcoplib"]),
                "python_version": run(["/opt/conda/bin/python3", "--version"]),
                # Policy §8.2: host memory / NUMA snapshot before the service
                # starts.  The host OOM incident (2026-12-11 ~03:00) came from
                # a single-NUMA membind; these fields prove the environment we
                # measured and the headroom available to the 8-rank service.
                "host_memory": {
                    "numactl_hardware": run(["numactl", "--hardware"]),
                    "cgroup_memory_max": run(["sh", "-c",
                        "cat /sys/fs/cgroup/memory.max 2>/dev/null || "
                        "cat /sys/fs/cgroup/memory/memory.limit_in_bytes "
                        "2>/dev/null"]),
                    "free_g": run(["free", "-g"]),
                    "pressure_memory": run(["sh", "-c",
                        "cat /proc/pressure/memory 2>/dev/null"]),
                    "numastat_m": run(["numastat", "-m"]),
                    "uptime": run(["uptime"]),
                    "pid1": run(["ps", "-o", "pid,comm,args", "-p", "1"]),
                    "oom_dmesg_tail": run(["sh", "-c",
                        "dmesg 2>/dev/null | grep -i -E "
                        "'out of memory|oom-kill|killed process' | tail -20"]),
                },
                }
    if manifest["git_available"]:
        manifest["git"] = {
            "rev": run(["git", "-C", tree, "rev-parse", "HEAD"]),
            "status": run(["git", "-C", tree, "status", "--porcelain"]),
        }
    else:
        manifest["git"] = None
        manifest["git_note"] = (
            "git is not installed on this host; source identity is the "
            "sglang version string + per-file sha256 in tree_files")

    # Benchmark help snapshot (artifact required by §7.2).
    help_out = run(["/opt/conda/bin/python3", "-m",
                    "sglang.benchmark.serving", "--help"])
    help_path = os.path.join(args.outdir, "benchmark_help.txt")
    with open(help_path, "w") as f:
        f.write(help_out["out"] + "\n" + help_out["err"])
    manifest["benchmark_help"] = {
        "path": help_path, "sha256": sha256(help_path),
        "rc": help_out["rc"]}

    freeze_name = "freeze_pre.json" if args.phase == "pre" else "freeze.json"
    freeze_path = os.path.join(args.outdir, freeze_name)
    json.dump(manifest, open(freeze_path, "w"), indent=2)
    print(freeze_path)


if __name__ == "__main__":
    main()
