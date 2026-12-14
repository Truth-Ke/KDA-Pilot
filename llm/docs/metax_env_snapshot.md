# MetaX C500 Environment Snapshot — container `kezengxiang_sglang` @ 10.201.6.8

Captured: **2026-12-10**, probes run 11:28:15–11:33 UTC (container local clock
19:28:15–19:33, UTC+8). Every value below comes from a read-only probe executed
during that window; nothing is carried over from a wiki page or an earlier
snapshot.

Required by `llm/docs/metax_kernel_optimization_rules.md` section 2 (record the
platform actually probed). Original rationale ("环境快照先行"): GPU inventory,
container stack, and a per-file sha256 comparison between the local recovery
checkout and the container's ACTIVE checkout before any measurement) and L2732
(env snapshot must be redone on a new host/container).

Probe discipline used: read-only only (`mx-smi`, version queries, file listings,
hashes, `/proc/<pid>/environ`). **No GPU workload was run, no visibility variable
was pointed at a busy card, and no process was signalled.** GPU#2 is occupied by
another running server and was left untouched.

Access helpers (local machine):

```bash
/tmp/kda-metax/scripts/rsh.sh '<shell cmd>'   # docker exec kezengxiang_sglang on 10.201.6.8
/tmp/kda-metax/scripts/rpush.sh <local> <remote-abs>
/tmp/kda-metax/scripts/rpull.sh <remote-abs> <local>
/tmp/kda-metax/scripts/rhost.sh '<host cmd>'
```

Every in-container probe below was run with `export PATH=/opt/conda/bin:$PATH`
and `/opt/conda/bin/python` (see trap T1).

---

## 1. Host / container identity

| Item | Probed value |
| --- | --- |
| Host | `10.201.6.8` (ssh via `ssh.exe -F C:\Users\kezengxiang\.ssh\config`); host `hostname` reports `localhost` |
| Container | `kezengxiang_sglang` — **Up 30 hours** at probe time |
| Image | `cr.metax-tech.com/public-ai-release/maca/sglang:0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu24.04-amd64` |
| Container OS | Ubuntu 24.04.1 LTS (`VERSION_ID="24.04"`) |
| Container `hostname` | `localhost` |
| Co-tenant container | `kezengxiang_sglang_0.5.14`, image `...sglang:0.5.14-maca.ai3.8.2.122-torch2.10-py312-ubuntu22.04-amd64`, **Up 4 weeks** — a different stack on the same host; do not touch, do not assume its versions |
| SDK install | `/opt/maca` → `/opt/maca-3.10.1` (symlink, dated Nov 17 19:45) |

The image tag (`0.5.19-maca.ai3.10.1.13`) matches the installed SGLang build
string (§5) — the container is running its shipped stack, not a source overlay.

---

## 2. GPU inventory and occupancy

`mx-smi -L` reports **8 × MXC500** (backend normalizes the chip to `C500`),
all `Available`. Occupancy from `mx-smi` at container local 19:28:43:

| GPU# | Model | PCI bus id | UUID | Util | Memory MiB | Temp / Perf / Power | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | MXC500 | `0000:08:00.0` | `GPU-f0e27b94-4b2e-7e7e-90b6-151cc582f2f2` | 0% | 864 / 65536 | 33C / P0 / 57W | idle |
| 1 | MXC500 | `0000:09:00.0` | `GPU-9b13893a-3fb2-9c9f-35ed-131ef9c64419` | 0% | 864 / 65536 | 34C / P0 / 55W | idle |
| **2** | MXC500 | `0000:0e:00.0` | `GPU-b83fd396-e736-61bd-08f9-ad8a516a6bef` | 0% | **53345 / 65536** | 34C / **P9** / 70W | **BUSY** |
| 3 | MXC500 | `0000:11:00.0` | `GPU-9d44201c-bb58-27b5-8fec-60c4552811b7` | 0% | 864 / 65536 | 32C / P0 / 57W | idle |
| 4 | MXC500 | `0000:32:00.0` | `GPU-8bcb839d-6098-69f7-8545-dd8fa06833e1` | 0% | 864 / 65536 | 32C / P0 / 58W | idle |
| 5 | MXC500 | `0000:38:00.0` | `GPU-70ba8e4c-4a89-6389-109e-62b40e13fd13` | 0% | 864 / 65536 | 33C / P0 / 55W | idle |
| 6 | MXC500 | `0000:3b:00.0` | `GPU-e10795df-ae93-e389-eb71-d7d9026d7d13` | 0% | 864 / 65536 | 33C / P0 / 57W | idle |
| 7 | MXC500 | `0000:3c:00.0` | `GPU-ac5d20bd-6443-f1fe-94cf-60ef8c9d5b72` | 0% | 864 / 65536 | 33C / P0 / 57W | idle |

All cards: 65536 MiB total, 350W cap, Persistence-M `Off`, sGPU-M `Disabled`.
**Driver baseline memory is 864 MiB** — an idle card sits at 864/65536, so
"memory at baseline" means 864 MiB, not 0.

GPU#2 process table (the only compute process on the box):

```text
|  GPU   PID     Process Name        GPU Memory Usage(MiB) |
|  2     33248   sglang::schedul     52480                 |
```

That is a live Qwen3-8B capture server, **not** this task's workload:

- PID 33102: `/opt/conda/bin/python -m sglang.launch_server --model-path /mnt2/models/Qwen3-8B --served-model-name qwen3-8b-metax --tp 1 --disable-cuda-graph --host 127.0.0.1 --port 31877 --mem-fraction-static 0.75 --max-running-requests 32 --log-level info`
- children: PID 33248 `sglang::scheduler`, PID 33449 `sglang::detokenizer`
- launched by `/tmp/kda-metax/capture/launch_server.sh`; started 18:38:45 local
- launcher env: `CUDA_VISIBLE_DEVICES=2`, `MACA_VISIBLE_DEVICES=2`,
  `PYTHONPATH=/tmp/kda-metax/capture:`, `PATH=/opt/conda/bin:...`
- scheduler child env retains `MACA_VISIBLE_DEVICES=2` (no `CUDA_VISIBLE_DEVICES`,
  no `PYTHONPATH` in `/proc/33248/environ`)
- `server.log`: attention backend `flashinfer`, cuda graph disabled (eager),
  `Version info:Mcoplib_Version = '0.4.13'`

**GPU#2 must not be selected for any measurement.** Idle candidates at snapshot
time: 0, 1, 3, 4, 5, 6, 7. Idleness must be re-checked immediately before AND
after every run (rules §6); a 0% util reading alone is not proof of idleness —
GPU#2 read 0% util while holding 52480 MiB.

---

## 3. SDK / driver / firmware versions

| Component | Version | Source |
| --- | --- | --- |
| MACA SDK | `3.10.1.11` | `/opt/maca/Version.txt` → `Version:3.10.1.11`; `mx-smi --show-version` → `MACA : 3.10.1.11` |
| KMD | `2.15.9` | `mx-smi --show-version`, `mx-smi` header |
| BIOS | `1.25.1.0` | `mx-smi --show-version` |
| mx-smi | `3.100.0` | `mx-smi -L` banner `mx-smi  version: 3.100.0`; `mx-smi --version` via `probe()` → `3.100.0` |
| SMP0 / SMP1 | `1.25.1.0` | per-GPU `--show-version` |
| CCX0 / CCX1 / CCX2 | `1.25.0.0` | per-GPU `--show-version` |
| VR0 / VR1 | `0.13.0.5` | per-GPU `--show-version` |
| MCU | `1.2.6.0` | per-GPU `--show-version` |

Firmware values are identical on all 8 GPUs. `Attached GPUs : 8`.

---

## 4. Python software stack (exactly as reported)

`/opt/conda/bin/python -V` → **Python 3.12.11**.
Versions from `importlib.metadata.version(...)`, cross-checked against module
`__version__` where noted:

| Package | Reported version |
| --- | --- |
| torch | `2.10.0+metax3.10.1.3` (`torch.__version__` identical; `torch.version.cuda` → `11.6`) |
| triton | dist `3.6.0+metax3.10.1.3torch2.10`; `triton.__version__` → `3.6.0` |
| sglang | `0.5.19+512ddff883.maca3.10.1.13` (`sglang.__version__` identical) |
| mcoplib | `0.4.13+g7419a0a.maca3.9.0.31.torch2.10` (server.log prints `Mcoplib_Version = '0.4.13'`) |
| flashinfer | `0.2.6+metax3.10.1.3torch2.10` (dist name is `flashinfer`; `flashinfer-python` → `PackageNotFoundError`) |
| numpy | `1.26.4` |
| sglang_kernel | dist-info dir `sglang_kernel-0.4.6.post1+maca3.10.1.13.torch2.10.0.dist-info` |
| sglang_router | dist-info dir `sglang_router-0.3.2.dist-info` |

**Build-tag spread is real and must be recorded, not normalized away:** the
torch / triton / flashinfer wheels are tagged `metax3.10.1.3`, sglang and
sglang_kernel are tagged `maca3.10.1.13`, mcoplib is tagged `maca3.9.0.31`, while
the installed SDK/KMD is `3.10.1.11`. Four different MACA build tags coexist in
one working stack. Any "SDK version" recorded for a baseline must say which
component it refers to.

Install locations (all non-editable, real files under site-packages):

```text
/opt/conda/lib/python3.12/site-packages/sglang        (sglang-0.5.19+512ddff883.maca3.10.1.13.dist-info)
/opt/conda/lib/python3.12/site-packages/mcoplib       (mcoplib-0.4.13+g7419a0a.maca3.9.0.31.torch2.10.dist-info)
/opt/conda/lib/python3.12/site-packages/flashinfer    (flashinfer-0.2.6+metax3.10.1.3torch2.10.dist-info)
/opt/conda/lib/python3.12/site-packages/triton        (triton-3.6.0+metax3.10.1.3torch2.10.dist-info)
```

`import sglang` resolves to
`/opt/conda/lib/python3.12/site-packages/sglang/__init__.py`.

---

## 5. Toolchain paths, versions, PATH visibility

"container PATH" = the ambient shell PATH (§6). "conda PATH" = the same with
`/opt/conda/bin` prepended.

| Tool | Absolute path | On container PATH? | On conda PATH? | Version (raw output) |
| --- | --- | --- | --- | --- |
| `mxcc` | `/opt/maca/mxgpu_llvm/bin/mxcc` | **yes** | yes | `mxcc version 1.0.0 (a4e493749b)`, Target `x86_64-unknown-linux-gnu`, InstalledDir `/opt/maca-3.10.1/mxgpu_llvm/bin` |
| `cucc` | `/opt/maca/tools/cu-bridge/bin/cucc` | **no** | **no** | bash wrapper (37479 bytes); `--version` forwards to mxcc → same `1.0.0 (a4e493749b)` banner |
| `cmake_maca` | `/opt/maca/tools/cu-bridge/tools/cmake_maca` | **no** | **no** | 897-byte bash wrapper; `--version` → `cmake: command not found`, **exit 0** (see T2) |
| `ninja` | `/opt/conda/bin/ninja` | **no** | **yes** | `1.11.1.git.kitware.jobserver-1` |
| `cmake` | **absent** | no | no | not found in `/opt/maca/` (maxdepth 5, files and symlinks), `/opt/conda/bin`, `/usr/bin`, `/usr/local/bin` |
| `mx-smi` | `/opt/mxdriver/bin/mx-smi` | yes | yes | `3.100.0` |

`cucc` and `cmake_maca` are callable **by absolute path** even though neither is
on PATH (rules §5). `/opt/maca/tools/cu-bridge/tools/` also contains
`cmake_assist`, `cmake_mock`, `make_maca`, `ninja_maca`, `multi_target.sh`,
`pre_make`, `pre_makefile`, `mock`, `fy_utils.py`, `link.json`,
`sniff_fy_tool.sh` — `ninja_maca` is a wrapper, not the `ninja` binary.

`cmake_maca` query-mode body (lines 20–24), which explains the exit-0 failure:

```bash
if $is_query_mode; then
    cmake $*
    exit 0
fi
```

Non-query mode sources `multi_target.sh`, runs `check_target_set`, then
`CUCC_CMAKE_ENTRY=${CUCC_CMAKE_ENTRY:-0}`; `"2"` selects `cmake_mock`, otherwise
`cmake_assist`. Both branches ultimately need a real `cmake`, which is absent.

---

## 6. MACA environment variables (ambient container shell)

```text
MACA_PATH=/opt/maca
CUCC_PATH=/opt/maca/tools/cu-bridge
CUDA_PATH=/opt/maca/tools/cu-bridge
MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
LD_LIBRARY_PATH=/opt/maca/mxshmem/lib:/opt/maca/mxshmem/lib:/opt/maca/mxshmem/lib:/opt/maca/mxshmem/lib:/opt/maca/lib:/opt/maca/mxshmem/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:
PATH=/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
```

- `CUDA_PATH` is the **cu-bridge compatibility directory, not an NVIDIA CUDA
  Toolkit**. `torch.version.cuda` reporting `11.6` is a compatibility string, not
  evidence of a CUDA toolkit install.
- `CUCC_CMAKE_ENTRY` is **unset** ambient; `prepare_env()` defaults it to `"2"`
  (the `cmake_mock` branch).
- `PYTHONPATH` is **unset** ambient.
- `/opt/maca/mxshmem/lib` appears **5 times** in `LD_LIBRARY_PATH`, and the value
  ends with a trailing `:` (empty entry) — login-shell accumulation.
  `_prepend_unique` promotes/dedupes entries it is asked to prepend, but it
  preserves every original entry, so pre-existing duplicates survive unless they
  are in the prepend list.
- **`/opt/conda/bin` is NOT on the container PATH** (trap T1).

---

## 7. MCTlass / MCTlassEx presence

Headers (present):

```text
/opt/maca/include/mctlass/mctlass.h
/opt/maca/include/mctlass/mctlass_ex.h
/opt/maca/include/mctlass/frontend_op/mctlass_contiguous_grouped_gemm.h
/opt/maca/include/mctlass/frontend_op/mctlass_gemm_activation.h
/opt/maca/include/mctlass/frontend_op/mctlass_gemm_scale.h
/opt/maca/include/mctlass/frontend_op/mctlass_moe_gemm.h
/opt/maca/include/mctlass/frontend_op/mctlass_splitk_parallel_gemm.h
/opt/maca/include/mctlassEx/mctlassEx.h
```

Libraries / fatbins (present, `/opt/maca/lib/`):

```text
libmctlassEx.so            358625080 bytes   Nov  6 12:43
mctlassEx_xcore1000.mcfb      339980 bytes   Nov  6 16:12
mctlassEx_xcore1500.mcfb      229388 bytes   Nov  6 16:12
mctlassEx_xcore1600.mcfb     1351692 bytes   Nov  6 16:12
```

**No MCTlass Base shared library exists**: `/opt/maca/lib/libmctlass.so` is
absent, and the only `mctlass`-matching entries in `/opt/maca/lib` are the four
`mctlassEx` files above; `/opt/maca/static-lib/` holds no mctlass archive. Base
is therefore header/template-only and must be compiled with `mxcc` — a
`can_implement()`/link check against a Base `.so` is not available (rules §5.1).

Other relevant include dirs present under `/opt/maca/include/`: `mcblas`,
`mcdnn`, `mcdnnLt`, `mcflashinfer`, `mctensor`, `mctx`, `mxshmem`, `cub`, `cute`,
`thrust`, `flash_attn`.

---

## 8. flashinfer norm is AOT prebuilt, not JIT

```text
/opt/conda/lib/python3.12/site-packages/flashinfer/data/aot/norm/norm.so
  size    10359016 bytes
  dated   Nov 17 19:48
  sha256  5b59e5aff217449ce2cf970f5c7ecc23d7fad60ed4c74a41057650ef5f2cc24a
```

Verified code path, not assumption:

- `flashinfer/norm.py`: `get_norm_module()` → `gen_norm_module().build_and_load()`
  (the module does define a `gen_jit_spec("norm", [...norm.cu, flashinfer_norm_ops.cu])`).
- `flashinfer/jit/core.py`: `aot_path` = `FLASHINFER_AOT_DIR / <name> / <name>.so`, and

  ```python
  def build_and_load(self):
      if self.aot_path.exists():
          so_path = self.aot_path
      else:
          so_path = self.library_path
          verbose = os.environ.get("FLASHINFER_JIT_VERBOSE", "0") == "1"
          self.build(verbose)
      return tvm_ffi.load_module(str(so_path))
  ```

Because `data/aot/norm/norm.so` exists, the **AOT binary is loaded and no ninja
JIT build happens for norm**. Editing `norm.cu` alone would not change the loaded
kernel. `data/aot/` also holds prebuilt `batch_decode_with_kv_cache_*` and
`batch_mla_attention_*` `.so` variants.

The installed `sglang/srt/layers/layernorm.py` imports `from flashinfer.norm import
layernorm` (and `fused_add_rmsnorm_quant`) behind availability flags, alongside
`mcoplib.custom_ops` and `sgl_kernel` — so the norm call chain reaches this AOT
binary.

---

## 9. Known environment traps (all verified on this container)

**T1 — `/opt/conda/bin` is not on PATH; absolute-path python hides `ninja`.**
Probed: container PATH (§6) contains no `/opt/conda/bin`; with that PATH,
`command -v ninja` → not found, while `ninja` exists at `/opt/conda/bin/ninja`
(`1.11.1.git.kitware.jobserver-1`). Invoking `/opt/conda/bin/python` by absolute
path therefore leaves every SGLang JIT kernel path that shells out to `ninja`
broken. Fix: `export PATH=/opt/conda/bin:$PATH`, or use
`platforms.metax.prepare_env()`, which prepends the running interpreter's bin
dir. The live server works precisely because `launch_server.sh` prepends
`/opt/conda/bin` (verified in `/proc/33102/environ`).

**T2 — `cmake` is absent, so a CMake-driven mcoplib rebuild is unavailable.**
Probed: no `cmake` binary under `/opt/maca/` (maxdepth 5, files and symlinks),
`/opt/conda/bin`, `/usr/bin`, `/usr/local/bin`; `command -v cmake` fails on both
PATH variants. `cmake_maca --version` prints
`/opt/maca/tools/cu-bridge/tools/cmake_maca: line 22: cmake: command not found`
and **exits 0**. Consequence: the `cmake_mock` / `cmake_assist` routes cannot
run; an mcoplib rebuild must not be planned through CMake on this container.

**T3 — `cucc` and `cmake_maca` exist but are not on PATH.**
Absolute paths: `/opt/maca/tools/cu-bridge/bin/cucc`,
`/opt/maca/tools/cu-bridge/tools/cmake_maca`. Neither is found by `command -v`
on the container PATH **or** on the conda-augmented PATH; `prepare_env()` adds
`$CUCC_PATH/bin` and `$CUCC_PATH/tools` to PATH, and `_discover()` also finds
them by absolute candidate path. Call them by absolute path or through the
merged env.

**T4 — the flashinfer norm kernel is an AOT prebuilt `.so`, not JIT.**
Path and sha256 in §8. Source edits to `norm.cu` do not reach the loaded kernel
unless the AOT file is removed/rebuilt.

**T5 — mixed MACA build tags across the stack** (§4): `metax3.10.1.3`
(torch/triton/flashinfer) vs `maca3.10.1.13` (sglang/sglang_kernel) vs
`maca3.9.0.31` (mcoplib) vs SDK/KMD `3.10.1.11`. Version-gated kernel selection
must key on the component that owns the gate, not on "the MACA version".

**T6 — a busy card can read 0% utilization.** GPU#2 showed 0% util with
53345/65536 MiB resident and a live `sglang::scheduler`. Select on process table
+ memory at the 864 MiB driver baseline, not on util alone.

**T7 — `LD_LIBRARY_PATH` carries 5 duplicate `mxshmem/lib` entries and a trailing
empty entry** (§6). Do not treat the ambient value as canonical; record the
merged value from `prepare_env()` when provenance matters.

---

## 10. SGLang checkout drift — local recovery vs container ACTIVE

**These are two different checkouts. The baseline is bound to the CONTAINER's
installed package, not to the local tree.**

| | Local recovery checkout | Container ACTIVE checkout |
| --- | --- | --- |
| Path (OBSERVATION ONLY — neither is a project dependency) | `/home/tk/work_new/metax_sglang` | `/opt/conda/lib/python3.12/site-packages/sglang` |
| Version | `BASE_VERSION = "0.5.22"` (`python/sglang/_build_version.py`) | `0.5.19+512ddff883.maca3.10.1.13` |
| Git | branch `release/v0.5.22`, HEAD `a5817cbea75f11e59446c912f2d70145ad81a9af` — "Merge release/v0.5.22-cr1-v1 into release/v0.5.22", 2026-12-10 17:25:32 +0800, **13 dirty files** | installed wheel/dist-info, no git checkout |
| Active at runtime? | **no** | **yes** |

sha256 of the two task-relevant files — **BOTH DIFFER**:

```text
sglang/srt/layers/layernorm.py
  container  7c6070c3f112a6b238c7b50df1b920f87e0f5f1d4f9de70f9520e55e6583b536   (1826 lines, 71918 bytes)
  local      a30a5b051c9ee62682cc40f3c8e6c5d77864b1dc4df9335211a5a93ccfbd2c92   (1582 lines)
  diff       400 changed lines (count of diff '<' plus '>' lines, both sides)

sglang/srt/layers/quantization/unquant.py
  container  6db175b8af96508370a0c1e483f88e46656523359b5706504e16a1a8f4171308   (1105 lines, 42358 bytes)
  local      4f1d09097eb17520cb3be6756cb452c1047914c092dbd269bc668dcd6d0f5fe4   (1312 lines)
  diff       345 changed lines (count of diff '<' plus '>' lines, both sides)
```

Container hashes were taken in place with `sha256sum`; the files were also
pulled to `/tmp/kda-metax/snapshot-probe/` and re-hashed locally (identical), so
the comparison is byte-exact, not a transfer artifact.

**Which checkout the baseline binds to — evidence:**

1. The running server is `/opt/conda/bin/python -m sglang.launch_server` (PID 33102).
2. Its `PYTHONPATH=/tmp/kda-metax/capture:` — that directory contains
   `launch_server.sh`, `drive*.py`, `accuracy.py`, `server.log`, capture jsonl
   and `__pycache__`, and **no `sglang` package** (`ls -d /tmp/kda-metax/capture/sglang`
   → No such file or directory), so it cannot shadow the installed package.
3. Ambient `PYTHONPATH` is unset; `import sglang` resolves to
   `/opt/conda/lib/python3.12/site-packages/sglang/__init__.py` and reports
   `0.5.19+512ddff883.maca3.10.1.13`.
4. No 0.5.21 / 0.5.22 source overlay is in effect for this server.

Therefore **all baseline behavior, tolerances and call signatures must be
resolved against `0.5.19+512ddff883.maca3.10.1.13` in the container's
site-packages**. The local `release/v0.5.22` tree is a newer, different, partly
dirty checkout: copying baseline source from it would silently change the
baseline. Per rules §4, never resolve "latest upstream main" for a MetaX task —
the deployed MetaX fork is the reference.

Drift re-check recipe (run before any measurement on a later date):

```bash
/tmp/kda-metax/scripts/rsh.sh 'sha256sum \
  /opt/conda/lib/python3.12/site-packages/sglang/srt/layers/layernorm.py \
  /opt/conda/lib/python3.12/site-packages/sglang/srt/layers/quantization/unquant.py'
sha256sum /home/tk/work_new/metax_sglang/python/sglang/srt/layers/layernorm.py \
          /home/tk/work_new/metax_sglang/python/sglang/srt/layers/quantization/unquant.py
```

Any change to the container hashes invalidates a previously resolved baseline.

---

## 11. Backend probe output (`platforms/metax.py --json`)

Recorded against a base ref that shipped `platforms/`. This worktree/base ref
does not include `platforms/`, so the command label is a historical observation,
not a runnable path here; use the fallback probe in
`llm/docs/metax_kernel_optimization_rules.md` §2 when it is absent.

Pushed read-only to `/tmp/kda-metax/probe/metax.py` (19486 bytes) and run with
`/opt/conda/bin/python` and `/opt/conda/bin` prepended to PATH. Result:

```json
{
  "chip": "C500",
  "devices": [ "8 entries, GPU#0..GPU#7, model MXC500, PCI + UUID as in §2" ],
  "selected": { "index": "0", "pci_bus_id": "0000:08:00.0",
                "uuid": "GPU-f0e27b94-4b2e-7e7e-90b6-151cc582f2f2",
                "visibility": "unset", "visibility_vars": {} },
  "versions": { "maca": "3.10.1.11", "kmd": "2.15.9",
                "bios": "1.25.1.0", "mx-smi": "3.100.0" },
  "tools": {
    "mx-smi": "/opt/mxdriver/bin/mx-smi",
    "mxcc": "/opt/maca/mxgpu_llvm/bin/mxcc",
    "cucc": "/opt/maca/tools/cu-bridge/bin/cucc",
    "cmake_maca": "/opt/maca/tools/cu-bridge/tools/cmake_maca",
    "ninja": "/opt/conda/bin/ninja",
    "mx-smi_version": "3.100.0",
    "mxcc_version": "1.0.0",
    "cucc_version": "1.0.0",
    "cmake_maca_version": null,
    "ninja_version": "1.11.1"
  },
  "problems": []
}
```

`selected.visibility = "unset"` because no visibility variable was set for the
probe — **GPU#0 was NOT pinned or used**; this was a read-only identification
pass. A measurement run must set `KDA_GPU_ID` to a re-verified idle card.

Two reporting artifacts to be aware of when reading this JSON (backend behavior,
not container facts):

- `cmake_maca_version` is **null**, not a version: the wrapper exits 0 while
  printing `cmake: command not found` on its first line. `_tool_version()` now
  recognises that banner and reports null, so a reader cannot mistake an error
  message for a version number. The CMake route is genuinely unusable in this
  container (`cmake` is not installed); kernels here build through mcTriton JIT
  or direct `mxcc`, so this is recorded, not fatal.
- `ninja_version` is truncated to `1.11.1` by the version regex; the raw binary
  reports `1.11.1.git.kitware.jobserver-1`.

---

## 12. Offline backend tests

`platforms/tests/test_metax_backend.py` (plain `unittest`, no torch, no GPU, no
SDK) pins the environment-preparation and device-parsing contract using tmpdir
fixture trees and the real `mx-smi` text captured above. This worktree/base ref
does not include `platforms/tests/`, so the command below is a recorded
historical check, not runnable here. Run from the repo root when the base ref
ships it:

```bash
python -m unittest discover -s platforms/tests -t . -v
```

**69 tests, all passing** on Python 3.12.3 with no `/opt/maca` and no
`/opt/mxdriver` present. Coverage includes the deliberate `_prepend_unique`
promotion semantics (an already-present entry is moved to its requested
position, unlike upstream), `prepare_env` error/copy/PATH-repair behavior,
`_parse_devices` on the real 2-GPU and 8-GPU listings, `_select_device`
ambiguity rules, `apply_device`/`device_env` restore semantics, and
`_parse_versions` on the real `--show-version` text.
