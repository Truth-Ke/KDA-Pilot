#!/usr/bin/env python3
"""8-rank probe for the INSTALLED mcoplib official allreduce (kda-comm line).

Drives `sgl_kernel.allreduce` in the deployed package (mcoplib
0.4.15+g28d5782), using the same buffer/registration recipe as
sglang.srt.distributed.device_communicators.custom_all_reduce: per-rank
`meta_size()+max_bytes` and `max_bytes` IPC buffers, rank_data, then
init_custom_ar / register_buffer / all_reduce. No workspace extension and no
build step is involved.

Why this probe exists: the stock dispatch only launches a kernel when
world_size == 2 or full_nvlink_ == true; on this PCIe TP8 host SGLang never
selects it (can_use_custom_all_reduce_with_nvlink returns None for ws>2
without NVLink). Forcing --full-nvlink 1 therefore measures the stock
cross_device_reduce_1stage kernel (one-shot: two barriers + direct reduce over
all peer input buffers) at the serving payload, which is the only way to get a
number from this code path on this host. --full-nvlink 0 measures the
as-deployed selection: init succeeds, the op is called, and no kernel is
launched (output unchanged).

SAFETY: requires --i-have-slot and a coordinator-announced dedicated TP8 slot.
The vendor barrier uses volatile flags without system-scope fences; on this
host the same barrier in the SDK header deadlocked, so the runner must wrap
this probe in a process-group timeout. Never start/stop/signal the 0.5.22
service.

Usage (under mpirun, all 8 GPUs parked for this task):
  mpirun -np 8 --allow-run-as-root python3 scripts/mcoplib_ar_probe.py \
      --i-have-slot --full-nvlink 1 --sizes 128,153600 --iters 20 --warmup 5 \
      --graph-iters 10
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-have-slot", action="store_true",
                    help="required: a coordinator-announced dedicated TP8 slot")
    ap.add_argument("--full-nvlink", type=int, choices=[0, 1], default=None,
                    help="0 = as-deployed PCIe selection (expect no kernel); "
                         "1 = force the stock 1stage kernel (required)")
    ap.add_argument("--sizes", default="153600")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--graph-iters", type=int, default=10)
    ap.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024)
    ap.add_argument("--master-port", type=int, default=29531)
    ap.add_argument("--no-graph", action="store_true")
    return ap.parse_args(argv)


def world_rank():
    if "OMPI_COMM_WORLD_RANK" in os.environ:
        return int(os.environ["OMPI_COMM_WORLD_RANK"]), int(
            os.environ["OMPI_COMM_WORLD_SIZE"])
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    raise RuntimeError("launch under mpirun (OMPI_COMM_WORLD_*) or torchrun")


def main(argv=None):
    args = parse_args(argv)
    if not args.i_have_slot:
        print("refusing to run without --i-have-slot (dedicated TP8 slot "
              "required)", file=sys.stderr)
        return 64
    if args.full_nvlink is None:
        print("--full-nvlink {0,1} is required", file=sys.stderr)
        return 2
    rank, world = world_rank()
    if world not in (2, 4, 6, 8):
        raise SystemExit(f"this probe expects 2/4/6/8 ranks, got {world}")
    full_nvlink = bool(args.full_nvlink)

    def log(msg):
        print(f"[r{rank}] {msg}", flush=True)

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{args.master_port}",
        rank=rank, world_size=world)
    log("pg_ready")

    import sgl_kernel.allreduce as ops
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
    )

    log(f"ops_ready meta_size={ops.meta_size()}")
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    stream = torch.cuda.current_stream(dev).cuda_stream
    log("device_ready")

    lib = CudaRTLibrary()

    def create_shared_buffer(nbytes):
        pointer = lib.cudaMalloc(nbytes)
        handle = lib.cudaIpcGetMemHandle(pointer)
        handles = [None] * world
        dist.all_gather_object(handles, handle)
        ptrs = []
        for i, h in enumerate(handles):
            if i == rank:
                ptrs.append(pointer.value)
            else:
                ptrs.append(lib.cudaIpcOpenMemHandle(h).value)
        return ptrs

    meta_ptrs = create_shared_buffer(ops.meta_size() + args.max_bytes)
    buffer_ptrs = create_shared_buffer(args.max_bytes)
    rank_data = torch.empty(args.max_bytes, dtype=torch.uint8, device=dev)
    log("ipc_ready")
    fa = ops.init_custom_ar(meta_ptrs, rank_data, rank, full_nvlink)
    ops.register_buffer(fa, buffer_ptrs)
    log(f"init_custom_ar_ready full_nvlink={int(full_nvlink)}")

    inp = torch.full((args.max_bytes // 2,), float(rank + 1),
                     dtype=torch.bfloat16, device=dev)
    out = torch.zeros_like(inp)

    def call(nbytes):
        # unregistered-eager path: copy into the registered buffer, then reduce
        inp_view = inp[: nbytes // 2]
        out_view = out[: nbytes // 2]
        ops.all_reduce(fa, inp_view, out_view, buffer_ptrs[rank], args.max_bytes)

    def expected(nbytes):
        return float(world * (world + 1) // 2)

    def check(nbytes, tag):
        got = out[: nbytes // 2].float()
        want = expected(nbytes)
        mx = got.abs().max().item()
        if mx == 0.0:
            log(f"check[{tag}] NO_KERNEL output stays zero (as-deployed "
                f"selection launches nothing for ws>2 without NVLink)")
            return False
        bad = (got - want).abs().max().item()
        if bad != 0.0:
            raise SystemExit(f"rank {rank}: correctness FAIL at {nbytes} B "
                             f"[{tag}] (max |x-{want}| = {bad})")
        log(f"check[{tag}] PASS sum={want}")
        return True

    for nbytes in [int(s) for s in args.sizes.split(",") if s]:
        if nbytes > args.max_bytes or nbytes % 16 != 0:
            raise SystemExit(f"bad size {nbytes}")
        out.zero_()
        log(f"call_start size={nbytes}")
        call(nbytes)
        torch.cuda.synchronize()
        launched = check(nbytes, "single")

        for _ in range(args.warmup):
            call(nbytes)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(args.iters):
            call(nbytes)
        end.record()
        end.synchronize()
        eager_us = start.elapsed_time(end) * 1000.0 / args.iters

        graph_us = None
        if not args.no_graph and launched:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(args.graph_iters):
                    call(nbytes)
            handles, offsets = ops.get_graph_buffer_ipc_meta(fa)
            gathered = [None] * world
            dist.all_gather_object(gathered, (handles, offsets))
            ops.register_graph_buffers(fa, [m[0] for m in gathered],
                                       [m[1] for m in gathered])
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
            check(nbytes, "graph")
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

        print(f"rank {rank} mode stock full_nvlink={int(full_nvlink)} "
              f"size {nbytes} launched {int(launched)} eager_us {eager_us:.3f} "
              f"graph_us {graph_us if graph_us is None else round(graph_us, 3)}",
              flush=True)

    dist.barrier()
    ops.dispose(fa)
    dist.destroy_process_group()
    if rank == 0:
        print("mcoplib allreduce probe done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
