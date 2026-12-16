# Common issues on this container

Every entry cost real time in this repo. Listed in the order they bite.

## 1. `ninja` not found

`/opt/conda/bin` is **not** on the container PATH. Invoking `/opt/conda/bin/python`
by absolute path (needed for non-login shells) leaves `ninja` unreachable, and
every SGLang JIT kernel path fails with `FileNotFoundError: 'ninja'`.

```bash
export PATH=/opt/conda/bin:$PATH     # required in every remote command
```

`platforms/metax.py` prepends the interpreter's own bin directory for exactly
this reason.

## 2. `curl` is not installed

Health-check loops using `curl` spin forever. Use Python:

```bash
/opt/conda/bin/python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:<port>/health',timeout=5)"
```

## 3. `cmake` is not installed

A CMake-driven mcoplib rebuild is impossible here. Build MCTlass with `mxcc` or
through `torch.utils.cpp_extension`; `CUDA_HOME` already resolves to
`/opt/maca/tools/cu-bridge`. `cmake_maca` exists at
`/opt/maca/tools/cu-bridge/tools/cmake_maca` but is not on PATH, and it **exits 0
while printing `cmake: command not found`** — never treat its exit code as proof.

## 4. Profiling before the clock ramps

XCORE goes 428 → 1125 MHz with a visible delay. A short benchmark measures the
idle clock. Warm up, then verify with `scripts/clock_watch.py`.

## 5. CPU contention inflates the dispatch-bound side

Concurrent benchmarks on **other** GPUs are invisible to a GPU-idle gate but
inflate a Python-dispatch candidate while barely touching a C++ baseline. Record
`host_load`; re-measure quiet or mark the row UNVERIFIED.

## 6. The `cd` resets between commands

Shell state does not persist between tool invocations. Put `cd` inside the same
command, or inside the script you launch. A missing `cd` looks like broken code.

## 7. `cd X && cmd &` backgrounds the whole chain

The `&` binds to the entire `&&` list, so the `cd` happens in a subshell and the
redirect lands in the wrong directory. Put the `cd` in a script file:

```bash
setsid nohup /tmp/run.sh > /tmp/run.log 2>&1 < /dev/null &
```

## 8. Nested quoting across ssh / docker / tmux

Variables expand in the wrong shell, base64 hits `ARG_MAX`, tmux commands die
instantly. Pass a **script file** or an encoded stream — never an inline command
string across a shell boundary.

## 9. Same remote directory from two executors

Two sessions syncing to `/tmp/.../tasks/<task>` overwrite each other's results.
Give every executor `/tmp/.../tasks/<tag>/<task>`.

## 10. `pkill` on a shared machine

The container runs other people's servers. Identify your own PID via
`/proc/<pid>/cwd` and signal only that; a name-pattern kill is refused by the
permission layer for good reason.

## 11. Model weights: directory presence is not usability

A 235B FP8 checkpoint had **3 corrupt shards**; the failure appeared only at load
time. Validate every shard before starting a server:

```python
from safetensors import safe_open
with safe_open(path, framework="pt", device="cpu") as f: len(f.keys())
```

## 12. Loading a big model while a benchmark is running

Starting a TP service on a card that is mid-measurement voids the run. Check
occupancy first, or pick another card.
