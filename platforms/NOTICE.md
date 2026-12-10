# Third-party notices for `platforms/`

## `platforms/metax.py`

Derived from the MetaX platform backend in **Truth-Ke/kda**
(<https://github.com/Truth-Ke/kda>), file `platforms/metax.py`, which is itself a
fork of **NVlabs/kda**.

Upstream license (repo `LICENSE`, lines 1–2):

```
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
This code is dual-licensed with documentation/skills/assets under the CC-BY-4.0
AND source code under Apache-2.0 license terms.
```

Source code — including `platforms/metax.py` — is **Apache-2.0**. The full
Apache-2.0 text is in `platforms/LICENSE-Apache-2.0.txt`.

Per Apache-2.0 §4(b), the modified file carries a prominent notice stating that
it was changed. The header of `platforms/metax.py` records the origin and lists
the changes. In summary, this port:

- **Keeps** environment preparation, path merging, tool-version probing,
  `mx-smi -L` device parsing, chip aliasing and visibility-based device
  selection.
- **Drops** the upstream XCORE clock sampler, mcTracer / mcProfiler /
  mcSanitizer discovery and profiling, snapshot types, and all RSI coupling.
- **Adds** `MACA_CLANG_PATH`, `CUCC_CMAKE_ENTRY`, `ucx`/`mxdriver` library paths,
  interpreter-bin `PATH` repair, optional (non-fatal) `cucc` discovery,
  `cmake_maca`/`ninja` discovery, and `mx_smi_summary()` for benchmark
  provenance.
- **Changes** `_prepend_unique` so an already-present path entry is *promoted*
  to its requested position instead of keeping its original position.

Upstream prose documentation (`platforms/docs/metax-platform.md`) is
**CC-BY-4.0**, not Apache-2.0. No prose was copied verbatim into this directory.

## MetaX-KernelWiki

KDA-Pilot does **not** vendor or submodule MetaX-KernelWiki. Tasks reference a
local checkout through `KDA_METAX_WIKI_DIR`, or the upstream repository
<https://github.com/Truth-Ke/MetaX-KernelWiki> (MIT). If a task copies wiki
scripts or content into its own directory, that task must carry the wiki's MIT
copyright notice, its `NOTICE` file (which lists the upstream kernel repositories
it quotes), and the vendored PyYAML license under `scripts/_vendor/LICENSE`.