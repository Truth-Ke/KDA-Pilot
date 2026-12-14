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

- **`platforms/metax.py` is a vendored, attributed port** of `Truth-Ke/kda`'s
  MetaX backend, not a live dependency. See `platforms/NOTICE.md`. The file runs
  with only the standard library and does not import or call upstream.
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
grep -rn "/home/tk\|/mnt2\|EAT/third_party" --include=*.py --include=*.sh platforms llm/scripts llm/docs/metax_bench_common
```

The grep must return nothing. Model paths such as `/mnt2/models/...` may appear
in a **usage example** or a recorded capture note, never in executable logic.
