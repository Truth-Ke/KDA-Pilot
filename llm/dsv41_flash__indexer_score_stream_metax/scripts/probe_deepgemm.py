import inspect, json
import deep_gemm
res = {"module": deep_gemm.__file__, "has": {}, "signatures": {}}
names = [n for n in dir(deep_gemm) if "mqa_logits" in n or "schedule" in n.lower() or "metadata" in n.lower()]
res["names"] = sorted(names)
for n in names:
    obj = getattr(deep_gemm, n)
    try:
        res["signatures"][n] = str(inspect.signature(obj))
    except Exception as e:
        res["signatures"][n] = "ERR " + repr(e)
# look for the non-paged API specifically
for n in ("int8_mqa_logits", "fp8_mqa_logits", "fp8_fp4_mqa_logits",
          "int8_paged_mqa_logits", "int8_paged_sparse_mqa_logits",
          "get_paged_sparse_mqa_logits_metadata", "get_mqa_logits_metadata",
          "get_paged_mqa_logits_metadata"):
    if hasattr(deep_gemm, n):
        res["has"][n] = True
        try: res["signatures"][n] = str(inspect.signature(getattr(deep_gemm, n)))
        except Exception as e: res["signatures"][n] = "ERR " + repr(e)
print(json.dumps(res, indent=1))
