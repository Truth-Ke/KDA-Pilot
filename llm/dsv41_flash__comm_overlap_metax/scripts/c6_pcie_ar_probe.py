#!/usr/bin/env python3
"""Standalone 8-rank probe for the patched C6 PCIe custom allreduce.

STATUS: unbuilt / unvalidated. Run ONLY in a coordinator-announced dedicated
TP8 slot, after the C3b LL-buffer experiment, under the same safety contract:
never start/stop/signal the 0.5.22 service; all 8 GPUs must be parked for this
task; taskset 176-191.

The probe builds src/c6/c550_custom_ar.cpp with torch.utils.cpp_extension,
allocates one IPC-shared Signal buffer and one IPC-shared input buffer per
rank (cudaMalloc, not the caching allocator), exchanges handles over a gloo
CPU group, then measures the patched kernel in eager and CUDA-graph modes at
the requested byte sizes. It is out-of-place; each rank fills its input with
rank+1 and checks the sum (8*9/2 = 36) after the call.

Two kernel modes: --mode 2stage (leader-block barrier, one input buffer) and
--mode oneshot (one-sided readiness; the probe allocates two alternating input
buffers, which the kernel requires in place of an end barrier).

Usage (launched by mpirun):
  mpirun -np 8 --allow-run-as-root \
    python3 scripts/c6_pcie_ar_probe.py --sizes 153600 --iters 50 --warmup 10

On MACA, launch with the service's environment (MACA_PATH, LD_LIBRARY_PATH
including $MACA_PATH/ompi/lib, $MACA_PATH/lib, $MACA_PATH/tools/cu-bridge/lib,
$MACA_PATH/mxgpu_llvm/lib) so torch and gloo import.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="153600",
                    help="comma-separated payload byte sizes")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024,
                    help="max payload the Signal tmp buffer and rank_data hold")
    ap.add_argument("--num-ctas", type=int, default=36)
    ap.add_argument("--master-port", type=int, default=29517)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--graph-iters", type=int, default=1,
                    help="collectives captured per CUDA graph; use 10 to match "
                         "all_reduce_perf -G 10")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--mode", choices=["2stage", "oneshot"], default="2stage",
                    help="2stage = reduce-scatter + all-gather with the leader-block "
                         "barrier; oneshot = one-sided readiness + direct allgather "
                         "reduce (requires alternating input buffers)")
    ap.add_argument("--profile-dir", default=None,
                    help="rank 0 exports a torch profiler chrome trace here")
    return ap.parse_args(argv)


def world_rank():
    if "OMPI_COMM_WORLD_RANK" in os.environ:
        return int(os.environ["OMPI_COMM_WORLD_RANK"]), int(
            os.environ["OMPI_COMM_WORLD_SIZE"])
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    raise RuntimeError("launch under mpirun (OMPI_COMM_WORLD_*) or torchrun")


def build_extension(root):
    maca = os.environ.get("MACA_PATH", "/opt/maca-3.10.0")
    # torch_maca's cpp_extension resolves its toolchain from CUDA_HOME; set it
    # to the MACA root when the service environment does not.
    os.environ.setdefault("CUDA_HOME", maca)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR",
                          os.path.join(root, ".torch_extensions"))
    return load(
        name="c550_custom_ar",
        sources=[os.path.join(root, "src", "c6", "c550_custom_ar.cu")],
        extra_include_paths=[os.path.join(root, "src", "c6"),
                             os.path.join(maca, "include")],
        verbose=True,
    )


def main(argv=None):
    args = parse_args(argv)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rank, world = world_rank()
    if world not in (2, 4, 6, 8):
        raise SystemExit(f"this probe expects 2/4/6/8 ranks, got {world}")

    def log(msg):
        print(f"[r{rank}] {msg}", flush=True)

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{args.master_port}",
        rank=rank,
        world_size=world,
    )
    log("pg_ready")
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    stream = torch.cuda.current_stream(dev).cuda_stream
    log("device_ready")

    ext = build_extension(root) if not args.skip_build else __import__(
        "c550_custom_ar")
    log("ext_ready")

    meta = ext.meta_size()
    signal = ext.alloc_bytes(meta + args.max_bytes)
    ext.zero_bytes(signal, meta + args.max_bytes)
    handle = ext.ipc_get_handle(signal)
    handles = [None] * world
    dist.all_gather_object(handles, handle)
    sig_ptrs = [signal if i == rank else ext.ipc_open(handles[i])
                for i in range(world)]

    log("ipc_signal_ready")
    rank_data = torch.empty(args.max_bytes, dtype=torch.uint8, device=dev)
    fa = ext.init_ar(rank, sig_ptrs, rank_data.data_ptr(), rank_data.numel())
    log("init_ar_ready")

    inp = ext.alloc_bytes(args.max_bytes)
    out = ext.alloc_bytes(args.max_bytes)
    ext.zero_bytes(inp, args.max_bytes)
    ext.zero_bytes(out, args.max_bytes)

    def register(buf):
        h = ext.ipc_get_handle(buf)
        hs = [None] * world
        dist.all_gather_object(hs, h)
        ptrs = [buf if i == rank else ext.ipc_open(hs[i]) for i in range(world)]
        ext.register_buffer(fa, ptrs)

    register(inp)
    inps = [inp]
    if args.mode == "oneshot":
        # One-sided readiness has no end barrier: buffer reuse is fenced by the
        # next call's epoch exchange, which requires >= 2 alternating buffers.
        inp_b = ext.alloc_bytes(args.max_bytes)
        ext.zero_bytes(inp_b, args.max_bytes)
        register(inp_b)
        inps.append(inp_b)
    mode_int = 1 if args.mode == "oneshot" else 0
    log(f"register_buffer_ready mode={args.mode} buffers={len(inps)}")

    src = torch.full((args.max_bytes // 2,), float(rank + 1),
                     dtype=torch.bfloat16, device=dev)

    def fill_input(nbytes):
        for buf in inps:
            ext.copy_bytes(buf, src.data_ptr(), nbytes, stream)

    def ar(buf, nbytes, s=None):
        ext.all_reduce_bf16(fa, buf, out, nbytes // 2, args.num_ctas,
                            stream if s is None else s, mode_int)

    def check(nbytes):
        got = out_tensor(nbytes)
        want = float(world * (world + 1) // 2)
        bad = (got - want).abs().max().item()
        if bad != 0.0:
            raise SystemExit(f"rank {rank}: correctness FAIL at {nbytes} B "
                             f"(max |x-{want}| = {bad})")

    def out_tensor(nbytes):
        t = torch.empty(nbytes // 2, dtype=torch.bfloat16, device=dev)
        ext.copy_bytes(t.data_ptr(), out, nbytes, stream)
        torch.cuda.synchronize()
        return t.float()

    prof = None
    if args.profile_dir and rank == 0:
        try:
            from torch.profiler import profile, ProfilerActivity
            os.makedirs(args.profile_dir, exist_ok=True)
            prof = profile(activities=[ProfilerActivity.CPU,
                                       ProfilerActivity.CUDA])
            prof.start()
            log("profiler_started")
        except Exception as e:  # profiling must never break the measurement
            log(f"profiler_unavailable: {e!r}")
            prof = None

    results = []
    for nbytes in [int(s) for s in args.sizes.split(",") if s]:
        if nbytes > args.max_bytes or nbytes % 2 != 0:
            raise SystemExit(f"bad size {nbytes}")
        fill_input(nbytes)
        log(f"call_start size={nbytes} mode={args.mode}")
        ar(inps[0], nbytes)
        log("call_launched")
        torch.cuda.synchronize()
        log("call_synced")
        check(nbytes)

        for i in range(args.warmup):
            ar(inps[i % len(inps)], nbytes)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for i in range(args.iters):
            ar(inps[i % len(inps)], nbytes)
        end.record()
        end.synchronize()
        eager_us = start.elapsed_time(end) * 1000.0 / args.iters

        graph_us = None
        if not args.no_graph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for i in range(args.graph_iters):
                    ar(inps[i % len(inps)], nbytes,
                       torch.cuda.current_stream(dev).cuda_stream)
            gh, goff = ext.get_graph_meta(fa)
            gathered = [None] * world
            dist.all_gather_object(gathered, (gh, goff))
            ext.register_graph_buffers(fa, [m[0] for m in gathered],
                                       [m[1] for m in gathered])
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
            check(nbytes)
            for _ in range(args.warmup):
                g.replay()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            for _ in range(args.iters):
                g.replay()
            end.record()
            end.synchronize()
            graph_us = (start.elapsed_time(end) * 1000.0
                        / (args.iters * args.graph_iters))

        results.append((nbytes, eager_us, graph_us))
        print(f"rank {rank} mode {args.mode} size {nbytes} eager_us {eager_us:.3f} "
              f"graph_us {graph_us if graph_us is None else round(graph_us, 3)} "
              f"ctas {args.num_ctas}", flush=True)

    if prof is not None:
        try:
            prof.stop()
            trace_path = os.path.join(args.profile_dir, "rank0_c6_trace.json")
            prof.export_chrome_trace(trace_path)
            log(f"profile_exported {trace_path}")
        except Exception as e:
            log(f"profile_export_failed: {e!r}")

    dist.barrier()
    ext.dispose(fa)
    for buf in inps:
        ext.free_bytes(buf)
    ext.free_bytes(out)
    ext.free_bytes(signal)
    dist.destroy_process_group()
    if rank == 0:
        print("C6 probe done (results per rank above)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
