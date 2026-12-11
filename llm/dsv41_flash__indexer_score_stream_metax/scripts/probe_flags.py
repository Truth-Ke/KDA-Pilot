import json, inspect
import deep_gemm
out = {"deep_gemm": deep_gemm.__file__, "version": getattr(deep_gemm, "__version__", None)}
try:
    from sglang.srt.layers.deep_gemm_wrapper import configurer as C
    out["DEEPGEMM_PAGED_SPARSE_MQA_LOGITS"] = C.DEEPGEMM_PAGED_SPARSE_MQA_LOGITS
    out["DEEPGEMM_BLACKWELL"] = getattr(C, "DEEPGEMM_BLACKWELL", None)
    out["_is_maca"] = getattr(C, "_is_maca", None)
except Exception as e:
    out["configurer_error"] = repr(e)
try:
    from sglang.srt.layers.attention.dsv4.index_cache_kind import dsv4_index_cache_kind
    k = dsv4_index_cache_kind()
    out["index_cache_kind"] = str(k)
    out["is_int8"] = bool(getattr(k, "is_int8", None))
    out["is_fp4"] = bool(getattr(k, "is_fp4", None))
except Exception as e:
    out["kind_error"] = repr(e)
try:
    from sglang.srt.layers.attention.dsv4.v41_indexer import (
        _use_deep_gemm_prefill, ENABLE_DEEPGEMM_INDEXER)
    out["use_deep_gemm_prefill"] = bool(_use_deep_gemm_prefill())
    out["ENABLE_DEEPGEMM_INDEXER"] = bool(ENABLE_DEEPGEMM_INDEXER)
except Exception as e:
    out["prefill_error"] = repr(e)
try:
    from sglang.srt.layers.attention.dsv4.v41_indexer import __init__ as _i
    import sglang.srt.utils as U
    out["is_maca"] = bool(U.is_maca())
except Exception as e:
    out["maca_error"] = repr(e)
print(json.dumps(out, indent=1))
