"""Build the MCTlass candidate with the MACA toolchain.

torch's cpp_extension on this MetaX build already resolves
CUDA_HOME=/opt/maca/tools/cu-bridge, so the cu-bridge compiler drives the
build. No NVIDIA -gencode flags are emitted; MACA targets are selected by the
toolchain, not by an sm_XX string.

The build directory is task-local and keyed by device, because a binary built
for one card is not valid on another.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch
from torch.utils import cpp_extension

SOLUTION_DIR = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=None)
def load(device_index: int | None = None):
    if device_index is None:
        device_index = torch.cuda.current_device()
    build_dir = SOLUTION_DIR / ".build" / f"dev{device_index}"
    build_dir.mkdir(parents=True, exist_ok=True)
    # First compile must run in the tensor's device context.
    with torch.cuda.device(device_index):
        return cpp_extension.load(
            name="dense_gemm_mctlass",
            sources=[str(SOLUTION_DIR / "dense_gemm_mctlass.cu")],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-O3", "-std=c++17", "-Wno-macro-redefined",
                "--maca-path=/opt/maca",
            ],
            extra_ldflags=["-lmcruntime"],
            build_directory=str(build_dir),
            verbose=False,
        )