# MetaX (MACA) LLM Kernel Optimization Rules

These rules apply to every task whose `config.toml` sets `arch = "c500"` or
`arch = "c550"`. They **replace** `llm_kernel_optimization_rules.md` for those
tasks. Where this document is silent, the NVIDIA document's *platform-neutral*
rules still apply (workload freezing, timing fairness, PR scope, evidence bar).

Read together with:

- `llm/docs/standalone_llm_benchmark.md` — harness and ABI contract (still binding)
- `llm/docs/llm_correctness_contract.md` — oracle and tolerance rules (still binding)

Rules that conflict are resolved **in favour of this document**. The conflicts
are listed explicitly in §1 so an agent never has to guess.

---

## 1. What this document overrides

| NVIDIA rule | MetaX replacement |
| --- | --- |
| Candidate must be native CUDA; Triton/TileLang/DSL forbidden | Candidate route is **MCTlass family first by operator dataflow** (§3); complex production candidates must use MCTlass family, mcTriton only for simple operators or proofs |
| Resolve latest upstream `sgl-project/sglang` `main` | Baseline comes from the **deployed MetaX build** actually running on the target container (§4) |
| Inspect `nvidia-smi`, pick an idle B200/H200 | Inspect **`mx-smi`**, use an idle card of the requested C500 or C550 model (§6) |
| Copy the generic LLM benchmark template | Start new tasks from `standalone_metax_benchmark_template.py` and `metax_bench_common/`. Keep the existing runner and fresh-state hooks for in-place tasks. |
| Read `external/KernelWiki`, `ncu-report-skill`, `warp-specialization-report-skill` | Read `external/MetaX-KernelWiki` (§7) and use `external/metax-profile-skill/` for profiling (§8). NCU and warp-specialization timelines do not exist on MACA |
| `nvcc` / `-gencode arch=compute_XX` | **`mxcc`**, or `cucc`/`cmake_maca` when a cu-bridge build is required (§5) |
| NCU evidence required for a no-go | A named active bound from measurement (§8); profiling via `external/metax-profile-skill/` |

Everything else in the NVIDIA rules — no SGLang import/patch during benchmark,
one idle GPU, frozen workloads, symmetric timing, per-shape dispatch with
baseline fallback, no fabricated evidence — is unchanged.

Carry the task's priorities, conditional alternatives, oracle and target into
the plan. Apply §3 to new candidates even when an older card lists other
routes. Respect any tighter task restriction. If they conflict, identify the
blocked implementation and continue the feasible work.

---

## 2. Platform facts must be probed, never assumed

Do not hardcode an SDK version, a Triton version, or a library path from a wiki
snapshot or from this document. Record what the target container actually
reports:

```bash
python platforms/metax.py --json --device "$KDA_GPU_ID"
```

Record in `docs/baseline_source.md`: MACA SDK / KMD / BIOS, PyTorch, mcTriton,
SGLang build string, mcoplib version, the physical GPU id **and** its PCI bus id
and UUID, and the loaded `.so` path of every baseline you call.

A wiki page is a **lead**, not evidence. A header declaration does not prove the
binary instantiated that specialization. See §5.

---

## 3. Choose MCTlass first for every operator

Trace the inputs, intermediate state and output ownership across the whole
call. Check MCTlassEx for an exact match of dtype, layouts, strides, alignment,
scales, grouping, SDK version and binary instantiation. Otherwise examine
MCTlass Base specializations and supported compositions. Include any extra
passes, packing and synchronization in the comparison.

**Complex production kernels require MCTlassEx or MCTlass Base.** Judge
complexity by the work that must cooperate. Cross-tile state, coupled stages
and irregular reuse can make a short expression complex. Splitting that work
into several mcTriton launches still implements a complex operator.

Use mcTriton for a proof of concept, or for a simple operator when MCTlass
does not fit. For example, an independent local transformation can stay
simple even with several arithmetic steps. Explain the choice briefly. If a
complex implementation lacks an SDK capability, name it and the condition
for resuming. Keep prototype results separate from production candidates.

**Forbidden candidate routes:** TileLang-MACA / TileOPs-Metax, hand-written
CUDA-C++ kernels, CuTe-DSL, `torch.compile`, other vendors' kernel frameworks.
This is a deliberate scope cut for this phase, not a judgement that those tools
cannot work.

Existing CUDA-compatible `.cu` files in mcoplib are legitimate **baseline
source** and production integration targets. They are not a third candidate
route.

---

## 4. Baseline comes from the deployed call chain

Trace the real call path in the *installed* packages before choosing a baseline:

```text
model code -> sglang layer -> registered custom op -> actual kernel library
```

Record every hop. Then pick one of two baseline kinds and say which you used:

- **Source baseline** — the deployed implementation's source is available and
  version-identifiable. Copy the minimal closure needed to execute it into
  `baseline/`, preserving dtype, layout, call semantics and build options.
- **Binary/API baseline** — the deployed path is a prebuilt library or an ATen
  op with no checkable source. Call that exact deployed API through a task-local
  adapter. Record package, version, symbol, and loaded `.so` path.

A source baseline is preferred when it is genuinely available. Do **not** claim
a source baseline when you are actually calling a prebuilt binary.

Both sides must match on outer ABI, current stream, input state, preprocessing
and output-allocation policy. If the real interface can only return a freshly
allocated output, use allocation-return on **both** sides and report the
operator call cost separately.

Reproduce the call boundary as well as the math. Check how the deployed
wrapper splits a request under its workspace budget, selects a specialization,
and aligns outputs. Include required setup (packing, sorting, scatter) in the
same wall window as execution. Keep copies needed only for comparison outside.
If two implementations return different representations, measure the work
needed to deliver the same downstream contract before claiming a replacement.

Never resolve "latest upstream main" for a MetaX task. The deployed MetaX fork
is the reference, and its version string is the provenance.

---

## 5. Build rules

`platforms/metax.py` merges the SDK environment. Use it rather than hand-rolling
`export PATH=...`.

- **mcTriton**: use the container's mcTriton wheel. Never substitute an upstream
  NVIDIA Triton wheel. Requires `MACA_PATH`, `LD_LIBRARY_PATH`, `MACA_CLANG_PATH`.
- **MCTlass Base**: compile with `mxcc`.
- **cu-bridge builds**: `cucc` lives at `$CUCC_PATH/bin/cucc` and is callable by
  absolute path even when it is not on `PATH`. `cmake_maca` may live under
  `$CUCC_PATH/tools`.
- **mcoplib rebuild** (only when actually needed): use a task-owned checkout and
  a task-owned Python environment. Check `BUILD_SGLANG_SUBMODULE`,
  `BUILD_VLLM_SUBMODULE`, `BUILD_DEFAULT_OP_SUBMODULE`, `BUILD_LMDEPLOY_SUBMODULE`,
  `GLOBAL_ENABLE_BUILD_CUTLASS_OP` before building. Do not blindly disable
  `BUILD_DEFAULT_OP_SUBMODULE` — other modules import it.

`USE_PRECOMPILED_KERNEL` is a **vLLM-MetaX** mechanism. It is not a SGLang
switch. Do not use it to reason about SGLang injection.

### 5.1 Prove the candidate actually ran

A compile switch that does not cover the edited source file leaves the old
`.so` loaded, and the run "passes" while measuring the baseline. Every POC
records: source commit, build command, build target, output path, **actual
loaded `.so` path**, package version, and source/binary hashes.

For MCTlass specifically, confirm all five:

1. which partial specialization was selected,
2. that compilation succeeded,
3. that a GPU kernel was actually launched,
4. that the output was written,
5. that the output matches an independent reference.

`can_implement()` and `Status::kSuccess` are **not** output checks. A template
can compile against an empty primary specialization and compute nothing.

Poison caller-owned output buffers before every correctness run. Do not use cosine
similarity alone as proof of effect — it is scale-invariant and can pass a
wrong kernel.

---

## 6. Device selection

`KDA_GPU_ID` is a **physical** id from `mx-smi -L`. Set it as
`CUDA_VISIBLE_DEVICES` (and `MACA_VISIBLE_DEVICES`); the runtime then renumbers
that card to logical `cuda:0`, and the runner uses `cuda:0`.

Record the physical id, PCI bus id and UUID from `mx-smi`. Do not record the
logical index as the device identity, and do not trust
`torch.cuda.get_device_properties().pciBusID` as physical truth — it can itself
be renumbered under a visibility filter.

Match the target in config.toml. Measurements on another chip can guide
experiments but cannot qualify the target. Keep their results separate.

Pick one idle card and record its GPU processes, utilization and memory baseline.
The benchmark checks before and after the run. Inspect the same card before
correctness or profiling. If a short-lived external job or CPU contention
distorts the samples, rerun that measurement.

---

## 7. Knowledge source

The launcher initializes the [MetaX-KernelWiki](https://github.com/Truth-Ke/MetaX-KernelWiki)
submodule in MetaX task worktrees. From the repository root, initialize it
manually with `git submodule update --init -- external/MetaX-KernelWiki`.
Set `KDA_METAX_WIKI_DIR` to use an existing checkout.

```bash
wiki="${KDA_METAX_WIKI_DIR:-$(git rev-parse --show-toplevel)/external/MetaX-KernelWiki}"
python3 "$wiki/scripts/query.py" --operator "$OP" --chip "$CHIP" --dtype "$DTYPE" --strict
```

Use the operator, chip and dtype under investigation. Exit 3 means this
query missed. Choose fresh terms from the dataflow. Look for the primitive,
the layout constraint or the observed bottleneck separately. Keep the
original contract when judging every result. Exit 2 indicates a query error.

For example, a strided input feeds a contraction followed by an output
transform. If the fused name misses, investigate two questions independently.

```bash
python3 "$wiki/scripts/query.py" "strided" --chip "$CHIP" --compact --limit 3
python3 "$wiki/scripts/query.py" "epilogue" --chip "$CHIP" --route mctlass --compact --limit 3
python3 "$wiki/scripts/get_page.py" api-mctlass-epilogue --summary
```

Can the kernel consume the original strides? Can its epilogue apply the
transform at the required precision? A page for each piece leaves the
combination unproven. Check the installed SDK and probe the composition
under §5. If the Wiki lacks both, use its `references/kernel-bases.md` and
the deployed source to find a related implementation. Record the Wiki
revision, useful pages and APIs. Reuse findings while their assumptions hold.

---

## 8. Measurement and evidence

When writing a task card, group acceptance results by conditions that matter
for that operator's execution path, correctness, or performance. Name the
groups by the conditions you measure.

For example, an RMSNorm task might group by row count and compare latency for
small and large row counts. An all-reduce task with a fixed rank count might
group by message size and report latency for small messages and bandwidth for
large messages.

Use `standalone_metax_benchmark_template.py` and the helpers in
`metax_bench_common/`. For allocation-return calls, supply None for both
output buffers, return the real outputs and test against an independent oracle.
Use a task comparator for legal masked infinities or unordered selections.
`torch.cuda.Event` works on MACA through the MetaX PyTorch port; both sides must
run on the same current stream, and MCTlass must be handed the framework's
current stream.

Report **two** latency families and never merge them:

| Metric | Meaning |
| --- | --- |
| Event latency | same-stream event window, normalized per call |
| Wall latency | same sampling window, includes Python dispatch, wrapper, launch and the end-of-window sync |

For the shared MetaX scorer, **wall latency judges standalone operator call cost**.
Event latency helps explain the kernel change. A Python-dispatch-heavy candidate can
lose on wall while winning on event — that is a real result, not a measurement
bug, and it must be reported as such.

Use one common inner-iteration count for both sides so the faster side still
has a long enough window. Alternate A/B order per trial. Keep raw per-row event
and wall samples.

For in-place operators, each timed call needs its own initial state, prepared
outside the timed region on both sides.

Record JIT compile time, autotune time and warmup separately from steady-state
latency. Formal benchmarks exclude JIT. If first-call latency matters to the
product, report cold-start cost separately.

If persistent autotune is enabled, record:

```bash
TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS=1
TRITON_AUTOTUNE_CONFIG_PATH=<task-local-path>
```

Keep autotune results task-local; never share them across candidates.

`config.toml`'s `[benchmark]` block (`warmup_runs`, `num_trials`,
`primary_metric`, ...) is **descriptive metadata, not a control surface**.
Nothing reads it at runtime: the authoritative policy is `bench/benchmark.py`'s
CLI defaults plus the gates in `bench/summarize_results.py`. If you change the
policy, change the code and then update `config.toml` to match; editing the
config alone changes nothing.

**Profiling tools actually present on the target container** (probed
2026-12-11, do not assume more):

| Tool | Present | Use |
| --- | --- | --- |
| `torch.profiler` (CUDA activity) | **yes** | per-kernel device time and call count — the primary attribution tool |
| `mcTracer` (`/opt/maca/bin/mcTracer`) | **yes** | host API + launch timeline (`-t api,stream`), Chrome-trace JSON |
| `mx-smi --show-clock/--show-power-mode/--show-dpm` | **yes** | clock, power, utilisation evidence |
| `mx-report` | **yes** | environment/diagnostics bundle |
| `mcProfiler`, `mcSanitizer`, `CycleTrace`, `cycle-trace-ng` | **NO — absent** | do not write instructions that depend on them |

### Choosing the next kernel experiment

Start from the measured baseline on the target. Rank shapes by calls × wall
time, then estimate what fraction of that time the change can remove. For a
speedup target S and baseline time B, the saving required is B × (1 − 1/S).
If eliminating the whole proposed cost would still miss the target, look for
another source of savings before expanding a parameter sweep.

Use [the design skill](../skills/metax-kernel-design/SKILL.md) to select a
discriminating experiment and [the benchmark guide](metax_bench_common/README.md)
to choose the acceptance objective before tuning.

Use `external/metax-profile-skill/` for attribution. A copy microbenchmark
does not establish a read-only or cache-resident ceiling. Verify instructions,
layout swizzles and wave assumptions for the installed target before using
them. In particular, the xcore1500 LDS_TRANS path is not established for
C500/C550 (MetaX-KernelWiki, api-mctlass-layout).

Record the observed route outside the timed loop. A fallback sample measures
the baseline. Estimate a different dispatch only where the proposed route
has an actual timing. Use a separate repeat for the chosen policy.

### Before formal measurements

Check oracle sensitivity, skipped writes, mutable state, ABI symmetry,
dispatch and timing on a representative case. Run scorer self-tests early.
For performance work, screen correct candidates before full repeats. If the
target is missed, locate the cost and test the most promising change while
meaningful savings remain. This applies after accuracy is established on
accuracy-first tasks that also request performance.

A measured NO-GO needs a correct comparison and evidence of the limiting
cost. Explain why the next plausible change would fall short. If a required
capability is missing, report BLOCKED with its resume condition. If the
budget ran out, report the best result and the next experiment.

---

## 9. Correctness: two error layers, frozen before tuning

Measure and report separately:

```text
E_baseline_oracle    = Error(Baseline, independent Oracle)
E_candidate_baseline = Error(Candidate, Baseline)
```

Establish the baseline's numerical envelope first. If the baseline itself
exceeds the task's numeric semantics, fix the baseline/oracle definition — do
not widen the candidate tolerance to compensate.

Freeze in this order, and do not revisit after seeing performance numbers:

```text
freeze workload -> baseline vs oracle -> baseline error envelope
  -> candidate drift threshold -> freeze correctness contract -> optimize
```

Correctness covers outputs, every mutated input, and the required alias, dtype
and stride. Add-RMSNorm must verify the updated residual as well as the
normalized output. GEMM must verify accumulation precision and epilogue
semantics.

---

## 10. Task-local isolation and promotion

Task-local benchmarking must not `import sglang`, monkey-patch the runtime,
install into the production environment, or touch a deployed process. Baseline
and candidate are called through matching local adapters.

Capturing call signatures from a live server is a **separate capture phase**,
done before the task-local loop. Record the image, model, TP, requests,
eager/graph mode and observed symbols. Under graph replay the Python callsite
does not re-execute, so capture in eager mode and then confirm the deployment
mode's routing separately.

Task-local promotion and production integration are recorded separately:

```yaml
promotion:
  standalone_status: passed
integration:
  status: not_started   # not_started / manual / passed / failed
  integration_commit: null
  serving_result: null
```

Production integration is a **separate Integration PR** in an isolated
checkout/container, never a hot injection into a running service. `LD_PRELOAD`
and runtime monkey-patching are not integration.

Record the optimization target and acceptance metric before tuning. The
original tasks used a 1.2× target. The shared scorer tests improvement and
the task's row floor. Report whether the actual task target was met separately.

- Use the [verdict guide](metax_bench_common/README.md#interpret-the-verdict)
  for `auto`, `traffic` and `groups`. With complete call counts, `auto`
  requires positive cumulative wall savings across production rows on each
  repeat. Use a task-specific scorer for composite latency or throughput.
- Each accelerated group must beat 1.0 and its matching A/A reference when
  supplied. Use `--parity` for deliberately retained baseline groups. Report
  mixed coverage as `standalone_status = "partial"` and name the accelerated
  groups. A fallback sample only measures the baseline.
- If an API or production call trace required by the task is missing, report
  BLOCKED and name the missing item. A measured performance NO-GO should
  identify the tested design, outcome and limiting cost; see §8 for required
  follow-up and honest blocker/budget reporting.
