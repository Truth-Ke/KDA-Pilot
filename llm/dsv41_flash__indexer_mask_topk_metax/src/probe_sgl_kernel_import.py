"""Which import registers torch.ops.sgl_kernel.fast_topk in this deployment."""
import json

import torch

out = {}


def probe(tag):
    ns = getattr(torch.ops, "sgl_kernel", None)
    out[tag] = {
        "namespace": ns is not None,
        "fast_topk": ns is not None and hasattr(ns, "fast_topk"),
        "topk_transform_v1": ns is not None and hasattr(ns, "topk_transform_v1"),
    }


probe("after_torch")
try:
    import sgl_kernel  # noqa: F401
    out["sgl_kernel_file"] = getattr(sgl_kernel, "__file__", None)
except Exception as exc:
    out["sgl_kernel_error"] = str(exc)[:200]
probe("after_sgl_kernel")
try:
    import mcoplib.sgl_kernel  # noqa: F401
    out["mcoplib_file"] = mcoplib.sgl_kernel.__file__
except Exception as exc:
    out["mcoplib_error"] = str(exc)[:200]
probe("after_mcoplib")
print(json.dumps(out, indent=2, default=str))
