import json, inspect
import deep_gemm
name = "int8_paged_sparse_mqa_logits"
obj = getattr(deep_gemm, name, "MISSING")
info = {"type": str(type(obj)), "repr": repr(obj)[:300],
        "callable": callable(obj),
        "has_call_attr": hasattr(obj, "__call__"),
        "has_int8_mqa": callable(getattr(deep_gemm, "int8_mqa_logits", None)),
        "has_int8_sparse": callable(getattr(deep_gemm, "int8_sparse_mqa_logits", None)),
        "has_int8_sparse_paged": None}
try:
    info["signature"] = str(inspect.signature(obj))
except Exception as e:
    info["signature_error"] = repr(e)
try:
    src = inspect.getsourcefile(obj); info["sourcefile"] = src
except Exception as e:
    info["sourcefile_error"] = repr(e)
try:
    info["module_attr"] = getattr(obj, "__module__", None)
    info["name_attr"] = getattr(obj, "__name__", None)
except Exception as e:
    info["attrs_error"] = repr(e)
# the int8 sparse paged name in the wheel
import pkgutil
print(json.dumps(info, indent=1))
# search the deep_gemm package text for the symbol
import os
root = os.path.dirname(deep_gemm.__file__)
hits = []
for dp, _, fns in os.walk(root):
    for fn in fns:
        if fn.endswith(".py"):
            p = os.path.join(dp, fn)
            try: s = open(p, errors="ignore").read()
            except: continue
            if "int8_paged_sparse_mqa_logits" in s:
                hits.append(p.replace(root, ""))
print("PY HITS", hits)
