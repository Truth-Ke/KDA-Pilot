import inspect, json, os, re
import deep_gemm
res = {"module": deep_gemm.__file__, "version": getattr(deep_gemm, "__version__", None)}
def src(fn):
    try: return inspect.getsource(fn)
    except Exception as e: return "ERR " + repr(e)
res["get_mqa_logits_metadata"] = src(deep_gemm.get_mqa_logits_metadata)
res["int8_mqa_logits"] = src(deep_gemm.int8_mqa_logits)
print(json.dumps(res, indent=1)[:8000])
# grep the package for schedule_meta / metadata kernel sources
root = os.path.dirname(deep_gemm.__file__)
hits = []
for dp, _, fns in os.walk(root):
    for fn in fns:
        if fn.endswith((".py", ".cuh", ".h", ".cu", ".cpp")):
            p = os.path.join(dp, fn)
            try: s = open(p, errors="ignore").read()
            except Exception: continue
            if "schedule_meta" in s or "get_mqa_logits_metadata" in s:
                hits.append((p.replace(root, ""), len(s), s.count("schedule_meta")))
print(json.dumps(hits, indent=1)[:4000])
