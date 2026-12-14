# MetaX dependency boundary

KDA-Pilot is a self-contained project. Nothing on the MetaX path reads code from
another checkout, and the only submodule it relies on is
**`external/MetaX-KernelWiki`**.

## Allowed

| Dependency | How it is used | Where |
| --- | --- | --- |
| `external/MetaX-KernelWiki` (git submodule, MIT) | Kernel facts: MCTlass/MCTlassEx specializations, mcTriton behaviour, verified examples | `KDA_METAX_WIKI_DIR`, defaulting to `<repo>/external/MetaX-KernelWiki` |
| PyTorch / mcTriton / mcoplib / flashinfer (installed wheels) | Runtime and the deployed baseline | called through task-local adapters, never imported from SGLang at benchmark time |
| Python standard library | everything else | — |

The submodule is pinned; `git submodule status` must show
`external/MetaX-KernelWiki` at the recorded commit. `KDA_METAX_WIKI_DIR` exists
only for a task that deliberately points at another checkout; it defaults to the
submodule so a plain `git clone --recursive` is enough.

## Not a dependency

- **`platforms/metax.py` is an optional base-ref helper**, a vendored,
  attributed port of `Truth-Ke/kda`'s MetaX backend, not a live dependency.
  See `platforms/NOTICE.md` **when the base ref ships `platforms/`**. This
  worktree/base ref does not include `platforms/`, so the file and NOTICE are
  optional artifacts here, not paths an agent can run. The same applies to
  `llm/docs/metax_bench_common/` and
  `standalone_metax_benchmark_template.py` (base-ref benchmark helpers) and
  `external/metax-profile-skill/` (optional profiling skill): use them only
  when the selected base ref provides them; otherwise follow the fallbacks in
  `llm/docs/metax_kernel_optimization_rules.md` §8 and
  `llm/docs/standalone_llm_benchmark.md`. When present, the vendored
  `platforms/metax.py` runs with only the standard library and does not import
  or call upstream.
- **SGLang** is the *measured subject*, not a dependency: the benchmark must not
  import it. `metax_gate.assert_no_banned_imports()` enforces that in every
  measurement worker.
- Outside notes used while writing these rules — `kda-pilot-detail.md`,
  `metax_agent4kernel_all-master/SKILL_INDEX.md`, a local `metax_sglang`
  checkout, `/mnt2/.../kerenl` — are **background reading and recorded
  observations**. No rule here is normative *because* they say so; each rule is
  restated in `llm/docs/metax_kernel_optimization_rules.md` so the repo stands
  on its own.

## NVIDIA submodules

`external/KernelWiki`, `external/ncu-report-skill` and
`external/warp-specialization-report-skill` are optional NVIDIA references.
NVIDIA launchers initialize these paths only when the selected base ref
registers them as submodules. The MetaX launcher initializes
`external/MetaX-KernelWiki` for MetaX tasks.

## Verify

```bash
git submodule status
# Optional base-ref paths: grep only those that exist in this checkout.
for d in platforms llm/scripts llm/docs/metax_bench_common; do
  if [ -d "$d" ]; then
    grep -rn "/home/tk\|/mnt2\|EAT/third_party" --include=*.py --include=*.sh "$d"
  else
    echo "skip (absent optional base-ref path): $d"
  fi
done
```

The grep must return no path leaks. Paths that are absent from this checkout are
reported as skipped, not treated as errors. Model paths such as `/mnt2/models/...`
may appear in a **usage example** or a recorded capture note, never in executable
logic.
