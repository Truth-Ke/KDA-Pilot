import json
import deep_gemm
import sglang.srt.layers.deep_gemm_wrapper.configurer as C
from sglang.srt.utils import is_maca
try:
    from sglang.srt.layers.attention.dsv4.index_cache_kind import dsv4_index_cache_kind
    kind = dsv4_index_cache_kind()
    kerr = None
except Exception as e:
    kind, kerr = None, repr(e)
out = {
 "C_module": C.__file__,
 "C._is_maca": getattr(C, "_is_maca", None),
 "is_maca()": bool(is_maca()),
 "kind": str(kind), "kind_error": kerr,
 "kind_is_int8": bool(getattr(kind, "is_int8", False)),
 "fn_paged_sparse_meta": callable(getattr(deep_gemm, "get_paged_sparse_mqa_logits_metadata", None)),
 "fn_int8_paged_sparse": callable(getattr(deep_gemm, "int8_paged_sparse_mqa_logits", None)),
 "fn_fp8_fp4_paged_sparse": callable(getattr(deep_gemm, "fp8_fp4_paged_sparse_mqa_logits", None)),
 "supports_now": None,
}
try:
    out["supports_now"] = bool(C._supports_paged_sparse_mqa_logits())
except Exception as e:
    out["supports_error"] = repr(e)
out["flag_at_import"] = bool(C.DEEPGEMM_PAGED_SPARSE_MQA_LOGITS)
print(json.dumps(out, indent=1))
