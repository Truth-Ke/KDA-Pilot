# Harness: reuse the task's own callables

There is no `.cu` harness template on this path. The task already has a
baseline adapter and a candidate, both with the same signature, and the whole
point is to profile **that** code — not a re-implementation of it.

```python
# profile/<run_name>/harness.py
import sys, torch
sys.path.insert(0, "<repo>/llm/<task>")
from baseline.deployed_rmsnorm import rmsnorm_baseline
from solution.rmsnorm_mctriton import rmsnorm_candidate

M, N = 1024, 4096
x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
ob, oc = torch.empty_like(x), torch.empty_like(x)

for _ in range(20):                       # illustrative warmup
    rmsnorm_baseline(x, w, 1e-6, ob)
    rmsnorm_candidate(x, w, 1e-6, oc)
torch.cuda.synchronize()
```

Requirements the harness must meet:

1. **Representative inputs** from the frozen workload. Include a contrasting
   path where it helps distinguish competing explanations.
2. **Steady state** verified with repeated timings and `scripts/clock_watch.py`.
3. **Match the deployed output contract** on both sides, including allocation
   when the interface returns a fresh output.
4. **No SGLang import.** Task-local isolation applies to profiling too.

For in-place operators (e.g. `fused_add_rmsnorm`) the harness must give each
profiled call a fresh initial state, exactly as `bench/adapter.py` does;
otherwise you profile a different workload each iteration.
