"""ctypes binding for the C++/cucc candidate-block mask (src/cuda_mask.cu).

Builds the shared object once with the MACA cu-bridge compiler (mxcc via
nvcc) and launches on the current torch stream, so it is CUDA-graph
capturable.  Never patches vendor binaries; the kernel lives in this
workspace.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "cuda_mask.cu")
_BUILD_DIR = os.path.join(os.path.dirname(_HERE), ".build")
_CUCC = os.environ.get("CUCC_PATH", "/opt/maca-3.10.0/tools/cu-bridge")
_LIB = None
_FNS = {}
_LAUNCHERS = {"half": "mask_blocks_launch_half",
              "block": "mask_blocks_launch_block",
              "diag": "mask_blocks_launch_diag"}


def build_library() -> str:
    """Compile cuda_mask.cu (content-addressed) and return the .so path."""
    with open(_SRC, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]
    os.makedirs(_BUILD_DIR, exist_ok=True)
    lib = os.path.join(_BUILD_DIR, f"libmask_{sha}.so")
    if os.path.exists(lib):
        return lib
    nvcc = os.path.join(_CUCC, "bin", "nvcc")
    cmd = [
        nvcc, "-shared", "-Xcompiler", "-fPIC", "-O3",
        "-I" + os.path.join(_CUCC, "include"),
        "-I" + os.path.join(os.environ.get("MACA_PATH", "/opt/maca-3.10.0"),
                            "include"),
        "-o", lib, _SRC,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"cuda_mask build failed ({proc.returncode}):\n{proc.stderr[-4000:]}")
    return lib


def _ensure() -> None:
    global _LIB
    if _LIB is not None:
        return
    _LIB = ctypes.CDLL(build_library())
    for mode, name in _LAUNCHERS.items():
        fn = getattr(_LIB, name)
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ]
        _FNS[mode] = fn


def mask_scores_cuda(scores: torch.Tensor, keep: torch.Tensor,
                     lens: torch.Tensor, block_size: int = 8,
                     splits: int = 8, topk_blocks: int = 2048,
                     mode: str = "half", diag_mode: int = 0) -> None:
    """In-place mask: -inf on every active column of a non-kept block."""
    assert block_size == 8, "cuda_mask is specialized for block_size=8"
    assert mode in _LAUNCHERS, mode
    assert scores.dtype == torch.float32 and scores.dim() == 2
    assert scores.stride(1) == 1, "scores must be row-contiguous"
    assert (scores.stride(0) * scores.element_size()) % 16 == 0, \
        "row stride must keep float4 alignment"
    assert lens.dtype == torch.int64
    keep = keep.contiguous()
    lens = lens.contiguous()
    _ensure()
    stream = torch.cuda.current_stream(scores.device).cuda_stream
    rc = _FNS[mode](
        ctypes.c_void_p(scores.data_ptr()), ctypes.c_void_p(keep.data_ptr()),
        ctypes.c_void_p(lens.data_ptr()), scores.shape[0], scores.stride(0),
        keep.stride(0), int(topk_blocks), int(splits),
        ctypes.c_void_p(stream), diag_mode)
    if rc != 0:
        raise RuntimeError(f"mask_scores_cuda launch failed rc={rc}")
