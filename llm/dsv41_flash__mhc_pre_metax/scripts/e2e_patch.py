#!/usr/bin/env python3
"""Auditable e2e patch for the mHC pre bitwise epilogue (candidate E).

What it does (--apply):
  1. deploy src/mhc_pre_ext.py to
     <service-python>/sglang/kernels/ops/layernorm/mhc_pre_ext.py
  2. insert the env-gated hook (default OFF) into
     <service-python>/sglang/srt/models/deepseek_v4_mhc.py
  3. add SGLANG_OPT_MHC_PRE_BITWISE_EXT = EnvBool(False) to
     <service-python>/sglang/srt/environ.py
  4. py_compile the patched files, verify the hook/env/wrapper/.so, and write
     a manifest with sha256 + backups + the exact launch commands.

--revert restores the manifest's backups (and removes a wrapper that the
patch created).  --check verifies the current state without writing.

The patch never starts/stops the service.  --apply refuses while a
sglang.launch_server process is running unless --force is given; the
coordinator's window sequence is: apply -> validate -> start baseline.

Default OFF: the model hook is gated by SGLANG_OPT_MHC_PRE_BITWISE_EXT
(EnvBool False); the baseline leaves every candidate env unset/0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_SERVICE = Path("/root/metax_sglang/python")
DEFAULT_WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_SO = Path(
    "/root/kda-tasks/mhc-pre-plain-c550/build/mhc_ext/mhc_pre_epilogue.so"
)
# The start script defaults PIDFILE to $ROOT/sglang_0522.${PORT}.pid; the
# pidfile holds the subreaper supervisor PID, not the service child.
DEFAULT_PIDFILE = Path("/root/metax_sglang/sglang_0522.30000.pid")

HOOK_START = "    # [e2e_patch] SGLANG_OPT_MHC_PRE_BITWISE_EXT hook (default OFF)\n"
HOOK_END = "    # [e2e_patch] end SGLANG_OPT_MHC_PRE_BITWISE_EXT hook\n"

HOOK_BODY = '''\
    if envs.SGLANG_OPT_MHC_PRE_BITWISE_EXT.get() and quant_mode != "none":
        _ext_m = x.numel() // (4 * 5120)
        if 0 < _ext_m <= 16384:
            from sglang.kernels.ops.layernorm.mhc_pre_ext import (
                mhc_pre_candidate_ext,
            )

            next_pre = torch.empty_like(previous_pre)
            post_mix, comb, layer_input, *extras = mhc_pre_candidate_ext(
                residual=x,
                fn=hc.fn,
                hc_scale=hc.scale,
                hc_base=hc.base,
                rms_eps=cfg.rms_eps,
                hc_pre_eps=cfg.eps,
                hc_sinkhorn_eps=cfg.eps,
                hc_post_mult_value=2.0,
                sinkhorn_repeat=cfg.sinkhorn_iters,
                norm_weight=norm.weight,
                norm_eps=norm.variance_epsilon,
                pre_mix_in=previous_pre,
                pre_mix_out=next_pre,
                quant_mode=quant_mode,
            )
            state.stats = (next_pre, post_mix.squeeze(-1), comb)
            if quant_mode == "int8":
                scale, rows = extras
                return layer_input, scale, rows
            scale, rows, int8_rows = extras
            return layer_input, rows, (int8_rows, scale)
        else:
            import sys as _ext_sys
            print(
                f"MHC_EXT_FALLBACK reason=range m={_ext_m}",
                file=_ext_sys.stderr,
                flush=True,
            )
'''

MODEL_ANCHOR = (
    "        state.stats = (next_pre, post_mix.squeeze(-1), comb)\n"
    "        return layer_input\n"
    "\n"
    "    next_pre = torch.empty_like(previous_pre)\n"
    "    post_mix, comb, layer_input, *extras = mhc_pre(\n"
)
MODEL_INSERT = (
    "        state.stats = (next_pre, post_mix.squeeze(-1), comb)\n"
    "        return layer_input\n"
    "\n"
    + HOOK_START
    + HOOK_BODY
    + HOOK_END
    + "\n"
    "    next_pre = torch.empty_like(previous_pre)\n"
    "    post_mix, comb, layer_input, *extras = mhc_pre(\n"
)

ENV_ANCHOR = "    SGLANG_OPT_MHC_PRE_CANDIDATE = EnvBool(False)\n"
ENV_INSERT = (
    "    SGLANG_OPT_MHC_PRE_CANDIDATE = EnvBool(False)\n"
    "    # Route the H=5120, HC=4 BF16 quantized mhc_pre through the\n"
    "    # task-workspace bitwise INT8/pack epilogue (default OFF).\n"
    "    SGLANG_OPT_MHC_PRE_BITWISE_EXT = EnvBool(False)\n"
)

BASELINE_LAUNCH = """\
unset SGLANG_OPT_MHC_PRE_BITWISE_EXT SGLANG_OPT_MHC_PRE_BITWISE_EXT_DEBUG \\
      SGLANG_OPT_MHC_PRE_BITWISE_EXT_LIB SGLANG_OPT_MHC_PRE_BITWISE_EXT_DUMP \\
      SGLANG_OPT_MHC_PRE_CANDIDATE
export SGLANG_OPT_DSV4_CAND_TOPK_JIT=0 SGLANG_OPT_DSV4_TOKEN_TOPK_V2=0
export SGLANG_USE_SUBREAPER=1   # default; fallback 0 if supervisor start fails
ACTION=status /root/metax_sglang_start_0522.sh
ACTION=stop /root/metax_sglang_start_0522.sh
ACTION=start /root/metax_sglang_start_0522.sh
"""


def candidate_launch(so: Path) -> str:
    return f"""\
unset SGLANG_OPT_MHC_PRE_CANDIDATE
export SGLANG_OPT_MHC_PRE_BITWISE_EXT=1
export SGLANG_OPT_MHC_PRE_BITWISE_EXT_DEBUG=1
export SGLANG_OPT_MHC_PRE_BITWISE_EXT_LIB={so}
export SGLANG_OPT_MHC_PRE_BITWISE_EXT_DUMP=/tmp/mhc_ext_dump
export SGLANG_OPT_DSV4_CAND_TOPK_JIT=0 SGLANG_OPT_DSV4_TOKEN_TOPK_V2=0
export SGLANG_USE_SUBREAPER=1   # default; fallback 0 if supervisor start fails
ACTION=status /root/metax_sglang_start_0522.sh
ACTION=stop /root/metax_sglang_start_0522.sh
ACTION=start /root/metax_sglang_start_0522.sh
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def service_running() -> bool:
    # The subreaper supervisor's cmdline does not contain this string; this
    # matches the real service child only (policy 5.1a).
    try:
        out = subprocess.run(
            ["pgrep", "-f", "python -m sglang.launch_server"],
            capture_output=True, text=True, check=False,
        )
        return bool(out.stdout.strip())
    except FileNotFoundError:
        return False


def supervisor_running(pidfile: Path) -> bool:
    try:
        pid = int(pidfile.read_text().strip())
    except Exception:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    try:
        state = stat.read_text().split()[2]
    except Exception:
        return False
    return state != "Z"


def py_compile(paths: list[Path]) -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "py_compile", *map(str, paths)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def paths(service: Path, workspace: Path):
    return {
        "model": service / "sglang/srt/models/deepseek_v4_mhc.py",
        "environ": service / "sglang/srt/environ.py",
        "layer_dir": service / "sglang/kernels/ops/layernorm",
        "wrapper_src": workspace / "src/mhc_pre_ext.py",
        "wrapper_dst": service / "sglang/kernels/ops/layernorm/mhc_pre_ext.py",
    }


def check_state(service: Path, workspace: Path, so: Path,
                pidfile: Path) -> dict:
    p = paths(service, workspace)
    problems: list[str] = []
    model = p["model"].read_text() if p["model"].exists() else ""
    environ = p["environ"].read_text() if p["environ"].exists() else ""
    hook = HOOK_START in model and "SGLANG_OPT_MHC_PRE_BITWISE_EXT" in model
    envbool = "SGLANG_OPT_MHC_PRE_BITWISE_EXT = EnvBool(False)" in environ
    wrapper_ok = p["wrapper_dst"].exists()
    wrapper_hash = sha256(p["wrapper_dst"]) if wrapper_ok else ""
    src_ok = p["wrapper_src"].exists()
    src_hash = sha256(p["wrapper_src"]) if src_ok else ""
    so_ok = so.exists()
    if not hook:
        problems.append("model hook missing")
    if not envbool:
        problems.append("environ EnvBool missing")
    if not wrapper_ok:
        problems.append("deployed wrapper missing")
    elif src_ok and wrapper_hash != src_hash:
        problems.append("deployed wrapper hash != src/mhc_pre_ext.py")
    if not so_ok:
        problems.append(f".so missing: {so}")
    compile_ok, compile_log = (False, "missing files")
    if hook and envbool and wrapper_ok:
        compile_ok, compile_log = py_compile(
            [p["model"], p["environ"], p["wrapper_dst"]]
        )
        if not compile_ok:
            problems.append("py_compile failed")
    return {
        "hook": hook,
        "envbool": envbool,
        "wrapper_exists": wrapper_ok,
        "wrapper_sha256": wrapper_hash,
        "wrapper_src_sha256": src_hash,
        "wrapper_matches_src": wrapper_ok and src_ok and wrapper_hash == src_hash,
        "so": str(so),
        "so_exists": so_ok,
        "py_compile": compile_ok,
        "py_compile_log": compile_log,
        "service_running": service_running(),
        "pidfile": str(pidfile),
        "supervisor_running": supervisor_running(pidfile),
        "problems": problems,
    }


def backup(path: Path, ts: str) -> Path:
    bak = path.with_name(path.name + f".bak-e2e-patch-{ts}")
    shutil.copy2(path, bak)
    return bak


def apply(service: Path, workspace: Path, so: Path, pidfile: Path,
          force: bool) -> int:
    p = paths(service, workspace)
    for key in ("model", "environ", "wrapper_src"):
        if not p[key].exists():
            print(f"FATAL: missing {key}: {p[key]}")
            return 2
    if not p["layer_dir"].is_dir():
        print(f"FATAL: missing layernorm dir: {p['layer_dir']}")
        return 2
    if not so.exists():
        print(f"FATAL: missing .so: {so}")
        return 2
    if (service_running() or supervisor_running(pidfile)) and not force:
        print("FATAL: service child or subreaper supervisor is running; "
              "ACTION=stop first or pass --force")
        return 2

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest_dir = workspace / "runs" / "e2e_patch"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"manifest-{ts}.json"

    model_text = p["model"].read_text()
    env_text = p["environ"].read_text()
    if HOOK_START in model_text:
        print("FATAL: model hook marker already present; use --revert or "
              "--check first")
        return 2
    if model_text.count(MODEL_ANCHOR) != 1:
        print(f"FATAL: model insertion anchor count = "
              f"{model_text.count(MODEL_ANCHOR)} (expected 1)")
        return 2
    if env_text.count(ENV_ANCHOR) != 1:
        print(f"FATAL: environ anchor count = "
              f"{env_text.count(ENV_ANCHOR)} (expected 1)")
        return 2

    files = []
    model_before = sha256(p["model"])
    env_before = sha256(p["environ"])
    model_bak = backup(p["model"], ts)
    env_bak = backup(p["environ"], ts)
    wrapper_existed = p["wrapper_dst"].exists()
    wrapper_bak = ""
    wrapper_before = ""
    if wrapper_existed:
        wrapper_before = sha256(p["wrapper_dst"])
        wrapper_bak = str(backup(p["wrapper_dst"], ts))

    p["model"].write_text(model_text.replace(MODEL_ANCHOR, MODEL_INSERT))
    p["environ"].write_text(env_text.replace(ENV_ANCHOR, ENV_INSERT))
    shutil.copy2(p["wrapper_src"], p["wrapper_dst"])

    compile_ok, compile_log = py_compile(
        [p["model"], p["environ"], p["wrapper_dst"]]
    )
    state = check_state(service, workspace, so, pidfile)
    manifest = {
        "timestamp": ts,
        "action": "apply",
        "service_python": str(service),
        "workspace": str(workspace),
        "so": str(so),
        "wrapper_src": str(p["wrapper_src"]),
        "wrapper_src_sha256": sha256(p["wrapper_src"]),
        "files": [
            {"path": str(p["model"]), "existed": True,
             "backup": str(model_bak), "sha256_before": model_before,
             "sha256_after": sha256(p["model"])},
            {"path": str(p["environ"]), "existed": True,
             "backup": str(env_bak), "sha256_before": env_before,
             "sha256_after": sha256(p["environ"])},
            {"path": str(p["wrapper_dst"]), "existed": wrapper_existed,
             "backup": wrapper_bak, "sha256_before": wrapper_before,
             "sha256_after": sha256(p["wrapper_dst"])},
        ],
        "checks": state,
        "py_compile": {"ok": compile_ok, "log": compile_log},
        "launch": {
            "baseline": BASELINE_LAUNCH,
            "candidate": candidate_launch(so),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"\nMANIFEST {manifest_path}")
    if not compile_ok:
        print("APPLY FAILED: py_compile failed; run --revert")
        return 1
    if state["problems"]:
        print("APPLY INCOMPLETE: " + "; ".join(state["problems"]))
        return 1
    print("APPLY READY: hook/envbool/wrapper/.so verified; default OFF")
    print("\nBASELINE LAUNCH:\n" + BASELINE_LAUNCH)
    print("\nCANDIDATE E LAUNCH:\n" + candidate_launch(so))
    return 0


def deploy_wrapper(service: Path, workspace: Path, so: Path) -> int:
    """Deploy src/mhc_pre_ext.py to the service tree (takes effect on the
    next service restart).  Backs up an existing wrapper and writes a
    manifest with the before/after hashes."""
    p = paths(service, workspace)
    if not p["wrapper_src"].exists():
        print(f"FATAL: missing wrapper src: {p['wrapper_src']}")
        return 2
    if not p["layer_dir"].is_dir():
        print(f"FATAL: missing layernorm dir: {p['layer_dir']}")
        return 2
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest_dir = workspace / "runs" / "e2e_patch"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"manifest-{ts}-wrapper.json"
    wrapper_existed = p["wrapper_dst"].exists()
    before = sha256(p["wrapper_dst"]) if wrapper_existed else ""
    bak = str(backup(p["wrapper_dst"], ts)) if wrapper_existed else ""
    shutil.copy2(p["wrapper_src"], p["wrapper_dst"])
    compile_ok, compile_log = py_compile([p["wrapper_dst"]])
    state = check_state(service, workspace, so, DEFAULT_PIDFILE)
    manifest = {
        "timestamp": ts,
        "action": "deploy-wrapper",
        "service_python": str(service),
        "workspace": str(workspace),
        "so": str(so),
        "wrapper_src": str(p["wrapper_src"]),
        "wrapper_src_sha256": sha256(p["wrapper_src"]),
        "files": [
            {"path": str(p["wrapper_dst"]), "existed": wrapper_existed,
             "backup": bak, "sha256_before": before,
             "sha256_after": sha256(p["wrapper_dst"])},
        ],
        "checks": state,
        "py_compile": {"ok": compile_ok, "log": compile_log},
        "launch": {
            "baseline": BASELINE_LAUNCH,
            "candidate": candidate_launch(so),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"\nMANIFEST {manifest_path}")
    if not compile_ok:
        print("DEPLOY FAILED: py_compile failed")
        return 1
    print("WRAPPER DEPLOYED; takes effect on the next service restart")
    return 0


def latest_manifest(workspace: Path) -> Path | None:
    d = workspace / "runs" / "e2e_patch"
    if not d.is_dir():
        return None
    ms = sorted(d.glob("manifest-*.json"))
    return ms[-1] if ms else None


def revert(service: Path, workspace: Path, so: Path, pidfile: Path,
           manifest_path: Path | None) -> int:
    mp = manifest_path or latest_manifest(workspace)
    if mp is None or not mp.exists():
        print("FATAL: no manifest found for --revert")
        return 2
    manifest = json.loads(mp.read_text())
    for f in reversed(manifest["files"]):
        path = Path(f["path"])
        bak = Path(f["backup"]) if f["backup"] else None
        if f["existed"]:
            if bak is None or not bak.exists():
                print(f"FATAL: backup missing for {path}: {bak}")
                return 2
            shutil.copy2(bak, path)
            print(f"restored {path} <- {bak}")
        else:
            if path.exists():
                path.unlink()
                print(f"removed {path} (created by patch)")
    compile_ok, compile_log = py_compile(
        [Path(f["path"]) for f in manifest["files"]
         if Path(f["path"]).exists() and f["path"].endswith(".py")]
    )
    print(f"py_compile: {'OK' if compile_ok else 'FAILED'}")
    if compile_log:
        print(compile_log)
    state = check_state(service, workspace, so, pidfile)
    print("STATE " + json.dumps(state, indent=2))
    manifest["action"] = "revert"
    manifest["reverted_at"] = datetime.now().isoformat(timespec="seconds")
    mp.write_text(json.dumps(manifest, indent=2))
    print(f"REVERTED {mp}")
    return 0 if compile_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--service-python", type=Path, default=DEFAULT_SERVICE)
    ap.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    ap.add_argument("--so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--pidfile", type=Path, default=DEFAULT_PIDFILE)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--revert", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--deploy-wrapper", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="allow --apply while a launch_server process runs")
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args()

    if args.deploy_wrapper:
        return deploy_wrapper(args.service_python, args.workspace, args.so)
    if args.apply:
        return apply(args.service_python, args.workspace, args.so,
                     args.pidfile, args.force)
    if args.revert:
        return revert(args.service_python, args.workspace, args.so,
                      args.pidfile, args.manifest)
    state = check_state(args.service_python, args.workspace, args.so,
                        args.pidfile)
    print(json.dumps(state, indent=2))
    print("READY" if not state["problems"] else
          "NOT READY: " + "; ".join(state["problems"]))
    return 0 if not state["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
