#!/usr/bin/env python3
"""Gate 3 integration helper: env-gated KV-chain candidate in the served tree.

Applies (or reverts) a minimal, reversible edit to
`/root/metax_sglang/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`:

  set_swa_key_buffer_radix_fused_norm_rope(), bf16 branch
    deployed: kv.contiguous() -> fused_norm_rope_inplace -> set_swa..._fused
    candidate (only when QK_NORM_ROPE_CANDIDATE=1 and the guard passes):
    one Triton kernel `kv_norm_rope_store` reading the stride-1792 slice and
    writing the paged store directly; falls back to the deployed chain on any
    guard failure or exception.

The candidate module and its native kernel are installed next to the
sglang package root (`qk_norm_rope_candidate.py` and `csrc/`; the service's
PYTHONPATH is $SOURCE_DIR).

The service process must be started with:
  QK_NORM_ROPE_CANDIDATE=1
  QK_CAND_KV_IMPL=auto              # native C++ at 4096/8192, Triton at 16384
  QK_CAND_ALLOWED_M_KV=4096,8192,16384
  QK_CAND_ALLOWED_M_QLORA=none
The extension is loaded from the build cache
(/root/.cache/qk_torch_ext, populated by the KDA build stage); if it is
missing, kv_cxx builds it through the cu-bridge nvcc on first call.

This script never starts/stops the service; the coordinator restarts it.

Usage (on the host):
  python3 scripts/e2e_patch.py --apply  --source /root/metax_sglang/python
  python3 scripts/e2e_patch.py --revert --source /root/metax_sglang/python
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

MARK_BEGIN = "        # QK_NORM_ROPE_CANDIDATE_BEGIN\n"
MARK_END = "        # QK_NORM_ROPE_CANDIDATE_END\n"
TARGET_REL = "sglang/srt/mem_cache/deepseek_v4_memory_pool.py"
ANCHOR = """        if kv_dtype == torch.bfloat16:
            # The FlashMLA fused writer requires the packed FP8/uint8 layout.
            # BF16 pages hold plain KV rows; normalize/rotate first, then use
            # the dtype-aware store. Fused QKV projection slices need a copy
            # to satisfy the in-place norm/RoPE and BF16 store stride checks.
            kv = kv.contiguous()
            fused_norm_rope_inplace(
                kv, kv_weight, eps, freqs_cis, positions.to(torch.int64).contiguous()
            )
            self.set_swa_key_buffer_radix_fused(layer_id, swa_loc, kv)
            return
"""
PATCH = """        if kv_dtype == torch.bfloat16:
            # QK_NORM_ROPE_CANDIDATE_BEGIN
            if __import__("os").environ.get("QK_NORM_ROPE_CANDIDATE", "0") == "1":
                try:
                    import qk_norm_rope_candidate as _qk

                    _freqs = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
                    if _qk.kv_norm_rope_store(
                        kv,
                        kv_weight,
                        eps,
                        _freqs,
                        positions.to(torch.int64).contiguous(),
                        self.get_swa_raw_buffer(layer_id),
                        swa_loc,
                        self.swa_page_size,
                    ):
                        return
                except Exception:
                    pass
            # QK_NORM_ROPE_CANDIDATE_END
            # The FlashMLA fused writer requires the packed FP8/uint8 layout.
            # BF16 pages hold plain KV rows; normalize/rotate first, then use
            # the dtype-aware store. Fused QKV projection slices need a copy
            # to satisfy the in-place norm/RoPE and BF16 store stride checks.
            kv = kv.contiguous()
            fused_norm_rope_inplace(
                kv, kv_weight, eps, freqs_cis, positions.to(torch.int64).contiguous()
            )
            self.set_swa_key_buffer_radix_fused(layer_id, swa_loc, kv)
            return
"""


def apply(source: str) -> int:
    target = os.path.join(source, TARGET_REL)
    text = open(target, encoding="utf-8").read()
    if MARK_BEGIN in text:
        print("already patched")
        return 0
    if ANCHOR not in text:
        print("anchor not found; refusing to patch", file=sys.stderr)
        return 2
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cand_src = os.path.join(root, "src", "candidate.py")
    cand_dst = os.path.join(source, "qk_norm_rope_candidate.py")
    shutil.copyfile(cand_src, cand_dst)
    csrc_dst = os.path.join(source, "csrc")
    os.makedirs(csrc_dst, exist_ok=True)
    for name in ("__init__.py", "kv_cxx.py", "kv_norm_rope_store.cu"):
        shutil.copyfile(os.path.join(root, "csrc", name),
                        os.path.join(csrc_dst, name))
    shutil.copyfile(target, target + ".qk_prepatch")
    open(target, "w", encoding="utf-8").write(text.replace(ANCHOR, PATCH))
    print(f"patched {target}; candidate installed at {cand_dst}")
    return 0


def revert(source: str) -> int:
    target = os.path.join(source, TARGET_REL)
    backup = target + ".qk_prepatch"
    if os.path.exists(backup):
        shutil.copyfile(backup, target)
        print(f"reverted {target} from {backup}")
    else:
        print("no backup found", file=sys.stderr)
        return 2
    cand = os.path.join(source, "qk_norm_rope_candidate.py")
    if os.path.exists(cand):
        os.unlink(cand)
    csrc_dst = os.path.join(source, "csrc")
    if os.path.isdir(csrc_dst):
        shutil.rmtree(csrc_dst)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/root/metax_sglang/python")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--apply", action="store_true")
    group.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    return apply(args.source) if args.apply else revert(args.source)


if __name__ == "__main__":
    sys.exit(main())
