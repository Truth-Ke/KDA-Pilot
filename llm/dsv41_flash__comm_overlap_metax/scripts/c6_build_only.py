#!/usr/bin/env python3
"""Compile-only build of the C6 extension (no kernels, no collectives).

Builds src/c6/c550_custom_ar.cu with the same torch cpp_extension path the
probe uses, then prints the Signal size. This needs no GPU work: the process
may initialize a CUDA context for arch detection, so run it with
CUDA_VISIBLE_DEVICES set to an owned, idle GPU.

Usage: python3 scripts/c6_build_only.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from c6_pcie_ar_probe import build_extension  # noqa: E402

ext = build_extension(ROOT)
print(f"BUILD_OK meta_size={ext.meta_size()}")
print(f"all_reduce_bf16 doc: {ext.all_reduce_bf16.__doc__}")
