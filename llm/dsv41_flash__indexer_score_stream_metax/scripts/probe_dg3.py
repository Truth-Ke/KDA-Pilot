import inspect, os, json
import deep_gemm
from deep_gemm.kernels.mqa import layout as L
print("LAYOUT FILE", inspect.getsourcefile(L))
src = inspect.getsource(L)
print("LEN", len(src))
# print build_mqa_logits_metadata and the route/crossover docs
import re
for name in ("build_mqa_logits_metadata", "MqaLogitsMetadata"):
    if hasattr(L, name):
        print("=====", name)
        print(inspect.getsource(getattr(L, name))[:6000])
# find crossover / sparse route mentions
for kw in ("wide_window_dense_crossover", "sparse route", "sparse_route", "window"):
    idxs = [m.start() for m in re.finditer(kw, src)][:3]
    for i in idxs:
        print("---", kw, "ctx:", src[max(0,i-400):i+400].replace("\n", " ")[:800])
