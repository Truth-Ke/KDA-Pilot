# C6 — new collective kernel (escalation from C3), proposal

**Measured 2026-12-10: barrier-aware prototype delivered; target not met.**
The workspace port was built (MACA cu-bridge toolchain, `BUILD_OK`,
`meta_size` 3712 B with the leader-block state) and run at 153,600 B with 8
ranks. The **leader-block barrier** (only block 0's 8 threads do the cross-rank
exchange; other blocks wait on a device-local sense flag) passes the exact-sum
check and runs **23.5–23.8 µs per call in a 10-collectives-per-graph capture
(37.9% util, 0.646x)**; eager is 26.2–32.6 µs. The earlier 52–75 µs graph
numbers used one collective per graph and are inflated by MACA graph-launch
overhead; they are superseded.

Cost decomposition: a barrier-only 128 B payload costs **21.1–21.2 µs** for the
start+mid barriers at 1 and 4 CTAs (~10.5 µs per barrier), while the 153,600 B
data phase is only **~2.5 µs** (~107 GB/s on the GPU-GPU fabric). Fence-count
variants (A `__stwt/__ldcv` wrong; B system atomics deadlock; A3 wrong; A5
correct at 24.5 µs) and CTA counts (1/4/8) do not move the barrier floor. A
one-shot allgather+reduce removes one barrier but moves 4× the data (~10 µs)
and still needs a readiness wait, so its floor is also ≳20 µs.

**Precise blocker:** the two-barrier IPC round trip costs ~21 µs, above the
12.71 µs target by itself. MCCL's 15.17 µs FC kernel uses hardware queue
blocks (`mxkwCreateQueueBlock`, ioctl type 21) that a user kernel cannot
program; closing the gap needs a hardware-queue integration inside MCCL
(vendor side) or a coordinator decision on the roofline floor. Evidence:
`runs/run_dev_mccl/c6_probe/prototype_*.out`, `docs/results.md` §3d-2.

**Original status: proposal.** Escalation triggered
by the 15:00–15:45 GPU rounds: the deployed MCCL kernel at the bs=15 serving
payload (153,600 B) is already 15.18 µs standalone graph replay (58.6% of the
8.9 µs launch-floor roof), and every runtime knob either ties (`LL128` 15.21 µs,
0.998x), loses (`FC=0` 57.94 µs, 0.262x), or is unusable (`LL` queue-block
ioctl timeouts; `ALL_REDUCE_EXTEND` and `ALL_REDUCE_SEND_RECV` segfault in
graph mode). The 70% floor requires ≤12.71 µs, the 85% target ≤10.47 µs.

**Mechanism.** A one-shot push/pull all-reduce over PCIe IPC (the class of
kernel described in SGLang's `pcie_ipc_ar.py` docstring: staged peer pushes,
one outbound/inbound stream per rank, 4+4 island decomposition for cross-socket
links), replacing the MCCL kernel only for decode-sized messages; prefill stays
on MCCL. A fused epilogue (all-reduce + mHC post + norm) is a secondary option
only if the residual is post-collective overhead, because it does not reduce
the collective's intrinsic 15.2 µs.

**Language.** mcTlass/C++ (MACA `cucc`/mcTlass/mctlassEx) or a CUDA-compatible
JIT kernel. Per the task rules, write the kernel under the task workspace; if
it must ship inside `sgl_kernel`/`mcoplib`, record an integration proposal with
build steps instead of editing the installed wheel. Wiki references:
`api-mctlass-epilogue`, `api-mctlass-authoring-guide`,
`kernel-mctlass-integration`, `api-mctlass-ex-fused-moe` (MetaX-KernelWiki,
C500/C550).

**Targets / acceptance.** Standalone graph replay at 153,600 B:
- floor: **≤12.71 µs** (≥70% of the 8.9 µs launch floor) and operator speedup
  **≥1.05x** vs the deployed 15.18 µs kernel (automatic if ≤14.46 µs);
- goal: **≤10.47 µs** (≥85%).
- Full shape sweep: decode bs 1..15, verify/draft M ≈4–75, prefill chunks
  (prefill stays MCCL unless the kernel wins there too); dispatch guard for the
  supported size region.
- Precision: all-reduce sum order may change; model QA byte-identical or a
  documented tie-only difference is required (Gate 2/3).
- E2E: Gate 3 same-script ≥3 rounds; note the production call is 23.3 µs vs
  15.18 µs standalone, so ~8 µs is model-graph/arrival skew that the kernel
  cannot remove; e2e value must be measured, not assumed.

**Feasibility recon (2026-12-10, CPU-only).** The MACA SDK ships a ported
vLLM custom allreduce at
`/opt/maca-3.10.0/include/mcflashinfer/comm/vllm_custom_all_reduce.cuh`
(520 lines; `cudaIpc*` handles, peer access, world sizes 2/4/6/8, CUDA-graph
buffer registration, 1-stage all-gather and 2-stage reduce-scatter +
all-gather kernels), compiled by FlashInfer's `vllm_comm` JIT
(`flashinfer/data/csrc/vllm_custom_all_reduce.cu`). It is not usable as-is on
this host: the dispatch macro
(`REDUCE_CASE`, header lines 479-491) launches a kernel only when
`world_size_ == 2` or `full_nvlink_` is true; the non-NVLink branch is empty.
SGLang's v1 gate (`can_use_custom_all_reduce_with_nvlink`) also returns
`None` for any PCIe-only group with world >2, and its CustomAllReduceV2 is
NVLink/SM100-only. The concrete C6 route is therefore a workspace-local copy
of the header with the dispatch patched to route `full_nvlink_ == false` to
`cross_device_reduce_2stage` (at 8 ranks and 153,600 B it reads 268.8 KB of
peer data per rank — ring-equivalent traffic, unlike the 1-stage all-gather's
1.075 MB), plus a standalone 8-rank IPC harness for correctness and CUDA-graph
timing. This is a real port, not a build-flag change; it remains the fallback
if the C3b LL-buffer revival fails.

**Why this is the only remaining path.** The 80 VERIFY attention/MoE
all-reduces cannot be merged (every one is dependency-separated), the engram
collectives are <0.2%, the multi-stream switch hides 0.000 ms of collective
time, and TBO is rejected for V4.1 / SBO's overlap backend is absent. The
remaining gap is the collective kernel's intrinsic latency.

**Workspace-local port plan (fallback, if the C3b LL-buffer revival fails).**

1. Copy the vendor header to `src/c6/vllm_custom_all_reduce_c550.cuh`, keeping
   the Apache-2.0/vLLM attribution, and patch `REDUCE_CASE` (vendor lines
   479–491). The original launches a kernel only for `world_size_ == 2` or
   `full_nvlink_ == true`; add the missing PCIe branch:

   ```cpp
   if (world_size_ == 2) {
     KL(ngpus, cross_device_reduce_1stage);
   } else if (full_nvlink_) {
     // 1stage while bytes < 256 KiB at 8 ranks, else 2stage
   } else {
     KL(ngpus, cross_device_reduce_2stage);  // PCIe: pull-based RS + AG
   }
   ```

   `cross_device_reduce_2stage` is the right PCIe tactic: at 8 ranks and
   153,600 B it reads 268,800 B of peer data per rank (ring-equivalent),
   whereas `cross_device_reduce_1stage` reads the full 1,075,200 B per rank.

2. Build it as a small torch extension under the task workspace (pybind),
   exporting `ipc_get_handle(tensor)`, `ipc_open(handle)`,
   `init(rank, world_size, signal_ptrs, rank_data)`,
   `register(handle, buffer_ptrs)` and `all_reduce(handle, inp, out,
   num_ctas)` on the current torch stream. Do not modify
   `/opt/maca-3.10.0/include/mcflashinfer/...`, `sgl_kernel` or any installed
   wheel.

3. Standalone 8-rank harness `scripts/c6_pcie_ar_probe.py`: `mpirun -np 8`
   (one GPU per rank, taskset 176-191), gloo CPU group for IPC-handle
   exchange/barriers, a per-rank Signal-sized shared buffer
   (`meta_size()` + max payload) opened with `cudaIpcOpenMemHandle`,
   `rank_data` on the device, and CUDA-graph capture of `all_reduce` for
   timing. Baseline arm = deployed MCCL at the same sizes, same harness.

4. Acceptance: standalone graph replay ≤12.71 µs at 153,600 B (70%) /
   ≤10.47 µs (85%); numeric check against a torch reference for every size;
   full shape sweep; QA equivalence gate for any model integration. If the
   port cannot be built or does not beat 12.71 µs, this stays a proposal and
   the C3b runtime result is the task outcome.

Prepared artifacts (all **unbuilt / unvalidated**, workspace only, no vendor
path touched): `src/c6/vllm_custom_all_reduce_c550.cuh` (patched header),
`src/c6/c550_custom_ar.cu` (pybind extension over raw pointers) and
`scripts/c6_pcie_ar_probe.py` (8-rank IPC + CUDA-graph probe). They exist so
the fallback can execute immediately if the C3b revival fails; they are not
evidence and no number is claimed from them.

**Failing-shape plan (user guidance).** Per-shape evidence is in
`docs/dispatch_table.md`: 9 of 12 decode buckets (bs ≤10, payload ≤102,400 B)
already clear the 70% floor on the deployed MCCL; the failing shapes are
bs 12/14/15 (122,880–153,600 B) and the bs=15 DRAFT/engram calls. Option (b)
(this kernel) is preferred because it can lift all 12 buckets; a guard alone
leaves the three large buckets on MCCL below the floor. The guard safety net is
`src/comm_dispatch.py` (default off, exact-payload allowlist, no range
fallback, allowlist empty until C6 per-shape evidence; tests in
`eval/test_comm_dispatch.py`); every guarded shape needs both arms measured
and the model QA equivalence gate, and no unguarded shape may regress.
