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
| Candidate must be native CUDA; Triton/TileLang/DSL forbidden | Candidate must be **MCTlass/MCTlassEx or mcTriton**, routed by operator category (§3) |
| Resolve latest upstream `sgl-project/sglang` `main` | Baseline comes from the **deployed MetaX build** actually running on the target container (§4) |
| Inspect `nvidia-smi`, pick an idle B200/H200 | Inspect **`mx-smi`**, pick an idle C500 (§6) |
| Copy the generic LLM benchmark template | If the base ref ships them, start new tasks from `standalone_metax_benchmark_template.py` and `metax_bench_common/`. This worktree does not include those optional helpers; use `llm/docs/standalone_llm_benchmark.md` and keep the existing runner and fresh-state hooks for in-place tasks. |
| Read `external/KernelWiki`, `ncu-report-skill`, `warp-specialization-report-skill` | Read `external/MetaX-KernelWiki` (§7) and use `external/metax-profile-skill/` when the base ref provides it (§8). This worktree does not ship that optional skill; follow §8's measured-roofline recipe directly. NCU and warp-specialization timelines do not exist on MACA |
| `nvcc` / `-gencode arch=compute_XX` | **`mxcc`**, or `cucc`/`cmake_maca` when a cu-bridge build is required (§5) |
| NCU evidence required for a no-go | A named active bound from measurement (§8); profiling via `external/metax-profile-skill/` when available, otherwise the §8 recipe |

Everything else in the NVIDIA rules — no SGLang import/patch during benchmark,
one idle GPU, frozen workloads, symmetric timing, per-shape dispatch with
baseline fallback, no fabricated evidence — is unchanged.

---

## 2. Platform facts must be probed, never assumed

Do not hardcode an SDK version, a Triton version, or a library path from a wiki
snapshot or from this document. Record what the target container actually
reports:

```bash
# Only when the base ref ships platforms/metax.py; otherwise probe the same
# fields from the container (mx-smi, pip show, python -c) and record them.
python platforms/metax.py --json --device "$KDA_GPU_ID"
```

Record in `docs/baseline_source.md`: MACA SDK / KMD / BIOS, PyTorch, mcTriton,
SGLang build string, mcoplib version, the physical GPU id **and** its PCI bus id
and UUID, and the loaded `.so` path of every baseline you call.

A wiki page is a **lead**, not evidence. A header declaration does not prove the
binary instantiated that specialization. See §5.

---

## 3. Candidate routing is by operator category

Do not run a linear "try every framework" waterfall. Pick the route from the
operator's category, then stay on it.

| Operator category | Candidate route |
| --- | --- |
| Dense GEMM | MCTlassEx → MCTlass Base |
| Grouped GEMM | MCTlassEx → MCTlass Base |
| MoE GEMM | MCTlassEx → MCTlass Base |
| Norm / RMSNorm | mcTriton |
| RoPE / QK-Norm + RoPE | mcTriton |
| Elementwise fusion | mcTriton |
| Reduction | mcTriton |
| Layout / copy / concat | mcTriton |
| Anything else | **No candidate.** Keep the baseline and record why |

Within GEMM, check MCTlassEx **first**, but use it only on an exact match of
dtype, input/output layout, stride, alignment, scale layout, grouping, SDK
version, and confirmed binary instantiation. If Ex does not match, use MCTlass
Base where a real specialization exists.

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

Never resolve "latest upstream main" for a MetaX task. The deployed MetaX fork
is the reference, and its version string is the provenance.

---

## 5. Build rules

`platforms/metax.py` (when the base ref ships it) merges the SDK environment.
Use it rather than hand-rolling `export PATH=...`; this worktree does not
include `platforms/`, so export the container's documented SDK variables
directly.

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

Poison output buffers before every correctness run. Do not use cosine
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
python3 "$wiki/scripts/query.py" --operator rmsnorm --contract residual=false \
  --chip c500 --dtype bf16 --strict
python3 "$wiki/scripts/get_page.py" api-mctlass-example-dense-gemm --summary
```

`--strict` exits 3 when nothing matches, which is the signal to stop searching
that route rather than to widen the query until something appears.

Record the wiki commit, the pages consulted, and the APIs used. SDK-version
fallback results are leads for finding an implementation; compile and verify
against the target SDK before adopting.

Non-GEMM operators do not need a MCTlass API search. Do not perform one.

---

## 8. Measurement and evidence

When writing a task card, group acceptance results by conditions that matter
for that operator's execution path, correctness, or performance. Name the
groups by the conditions you measure.

For example, an RMSNorm task might group by row count and compare latency for
small and large row counts. An all-reduce task with a fixed rank count might
group by message size and report latency for small messages and bandwidth for
large messages.

Reuse `standalone_llm_benchmark_template.py` unchanged as the timing harness.
`torch.cuda.Event` works on MACA through the MetaX PyTorch port; both sides must
run on the same current stream, and MCTlass must be handed the framework's
current stream.

Report **two** latency families and never merge them:

| Metric | Meaning |
| --- | --- |
| Event latency | same-stream event window, normalized per call |
| Wall latency | same sampling window, includes Python dispatch, wrapper, launch and the end-of-window sync |

For these first tasks, **wall latency judges standalone operator call cost**;
event latency explains the kernel change. A Python-dispatch-heavy candidate can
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

A no-go records the baseline, candidate attempt, correctness, and measured
outcome. Label a proposed cause as a hypothesis until the relevant evidence is
available.

`config.toml`'s `[benchmark]` block (`warmup_runs`, `num_trials`,
`primary_metric`, ...) is **descriptive metadata, not a control surface**.
Nothing reads it at runtime: the authoritative policy is `bench/benchmark.py`'s
CLI defaults plus the gates in `bench/summarize_results.py`. If you change the
policy, change the code and then update `config.toml` to match; editing the
config alone changes nothing.

**Profiling tools actually present on the non-deployment C500 probe**
(`kezengxiang_sglang` @ `10.201.6.8`, probed 2026-12-10; MACA `3.10.1.11`,
mcoplib `0.4.13`). This is **not** the C550 deployment
(`10.140.158.130`, MACA `3.10.0.10.dsv41`, mcoplib `0.4.15`); **re-check the
tool list on the deployment before relying on it for C550 measurement**:

| Tool | Present | Use |
| --- | --- | --- |
| `torch.profiler` (CUDA activity) | **yes** | per-kernel device time and call count — the primary attribution tool |
| `mcTracer` (`/opt/maca/bin/mcTracer`) | **yes** | host API + launch timeline (`-t api,stream`), Chrome-trace JSON |
| `mx-smi --show-clock/--show-power-mode/--show-dpm` | **yes** | clock, power, utilisation evidence |
| `mx-report` | **yes** | environment/diagnostics bundle |
| `mcProfiler`, `mcSanitizer`, `CycleTrace`, `cycle-trace-ng` | **NO — absent** | do not write instructions that depend on them |

There are **no hardware counters** (occupancy, memory throughput, stall reasons)
and **no warp-specialisation `clock()` timeline**. Substitute a measured roofline
plus a named bound: on the C500 probe a 256 MiB copy measured 1300–1333 GB/s,
and a decode GEMM streaming weights reaches 1267–1586 GB/s, i.e. it is already
at the read-only ceiling, so no candidate can win there. These bounds are also
from the non-deployment C500 probe; re-measure them on the C550 before treating
them as deployment bounds.

Use `external/metax-profile-skill/` for the recipes and scripts when the base
ref provides it; otherwise follow the measured-roofline recipe above. Record
every unavailable metric as **"not measured"** rather than inventing one.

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

`1.2x` is the optimization target. Parity or regression is NO-GO. Missing
production call evidence, or no executable planned API route, is BLOCKED with
the missing item named.

A candidate that accelerates only part of the workload (for example, a GEMM
that keeps the deployed path for small M by design) reports **per regime**:
`standalone_status = "partial"`, with the accelerated regime named in the
decision ledger and its geomean quoted separately from the parity regime.
"Partial" is not a pass: it states exactly which part of the production traffic
the candidate is claimed for. The scorer records this with
`--parity <regime>`: a declared-parity regime is gated on "no row below the
task floor" instead of "beat A/A", and is reported under `declared_parity` —
never in the win column. A row below the floor still fails, so parity cannot
hide a regression.
