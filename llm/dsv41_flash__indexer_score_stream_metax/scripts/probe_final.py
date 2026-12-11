import json, sys
import deep_gemm
def check(tag):
    d = {"tag": tag, "dg_file": deep_gemm.__file__, "ver": getattr(deep_gemm, "__version__", None),
         "in_dir": "int8_paged_sparse_mqa_logits" in dir(deep_gemm),
         "has": hasattr(deep_gemm, "int8_paged_sparse_mqa_logits")}
    o = getattr(deep_gemm, "int8_paged_sparse_mqa_logits", None)
    d["type"] = str(type(o)); d["callable"] = callable(o); d["repr"] = repr(o)[:120]
    for n in ("int8_sparse_mqa_logits", "fp8_fp4_paged_sparse_mqa_logits",
              "get_paged_sparse_mqa_logits_metadata", "int8_mqa_logits"):
        d[n] = callable(getattr(deep_gemm, n, None))
    return d
out = [check("before_sglang_import")]
try:
    import sglang.srt.layers.deep_gemm_wrapper.configurer as C
    out.append(check("after_sglang_import"))
    out.append({"flag": bool(C.DEEPGEMM_PAGED_SPARSE_MQA_LOGITS)})
except Exception as e:
    out.append({"sglang_error": repr(e)})
print(json.dumps(out, indent=1))
