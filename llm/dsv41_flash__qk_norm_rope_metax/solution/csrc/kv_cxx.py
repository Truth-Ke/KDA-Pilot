"""Loader for the env-gated C++ KV-chain prototype (csrc/).

The extension is JIT-built with torch cpp_extension through the MACA
cu-bridge nvcc (the same toolchain the deployed sglang JIT uses). It is only
used when QK_CAND_KV_IMPL=cxx; the default path stays Triton.
"""

import os

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "kv_norm_rope_store.cu")
_DECL = (
    "int64_t kv_norm_rope_store_cxx(torch::Tensor kv, torch::Tensor weight, "
    "double eps, torch::Tensor cos_sin, torch::Tensor positions, "
    "torch::Tensor cache, torch::Tensor loc, int64_t page_size, "
    "bool write_back, int64_t warps);"
)
_mod = None


def load():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_EXTENSIONS_DIR",
                              "/root/.cache/qk_torch_ext")
        with open(_SRC, encoding="utf-8") as fh:
            src = fh.read()
        _mod = load_inline(
            name="qk_kv_cxx",
            cpp_sources=_DECL,
            cuda_sources=src,
            functions=["kv_norm_rope_store_cxx"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _mod


def kv_norm_rope_store_cxx(*args, **kwargs):
    return load().kv_norm_rope_store_cxx(*args, **kwargs)
