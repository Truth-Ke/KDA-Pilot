import inspect, os
import deep_gemm
root = os.path.dirname(deep_gemm.__file__)
print("MODULE", deep_gemm.__file__, "VER", getattr(deep_gemm, "__version__", None))
for name in ("get_mqa_logits_metadata", "int8_mqa_logits"):
    fn = getattr(deep_gemm, name)
    print("=====", name, "FILE", inspect.getsourcefile(fn))
    print(inspect.getsource(fn)[:4000])
