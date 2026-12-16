# Analysis dimensions: what exists here, and what does not

`ncu-report-skill` works six dimensions (occupancy, balance, stalls, tensor
core, timeline, memory). On MACA only some are measurable. **The unavailable
ones are listed explicitly so nobody quietly assumes them.**

| Dimension | Available? | How to measure | Substitute when unavailable |
| --- | --- | --- | --- |
| Kernel time attribution | **yes** | `torch.profiler` `self_device_time_total` | — |
| Call count / dispatch path | **yes** | same, plus `mcTracer` `Launch` events | — |
| Dispatch vs kernel split | **yes** | wall time − per-kernel device time | — |
| Memory roofline headroom | **yes** | time a device-to-device copy, compare GB/s | — |
| Clock / power state | **yes** | `mx-smi --show-clock`, `--show-power-mode` | — |
| Tile / grid granularity | **yes** | headers + grid arithmetic (see playbook) | — |
| Occupancy | **no** | — | reason from tile shape and grid size |
| Memory throughput counters | **no** | — | measured roofline, as above |
| Stall reasons / per-line attribution | **no** | — | compare against known-bound implementations |
| Tensor-core utilisation | **no** | — | achieved TFLOP/s vs peak, if peak is documented |

## Dimension 1 — attribution

Which kernel actually ran, how many times, and how much device time it took.
This is the single most useful measurement and it is cheap. If you only do one
thing, do this.

## Dimension 2 — dispatch vs kernel

$T_{wall} - T_{kernel}$ is what the host-side path costs. On this chip that gap
is large: at decode shapes the deployed RMSNorm takes ~9.4 µs wall but ~2 µs of
kernel time, and `torch.cuda.current_stream()` alone costs ~4.2 µs. A candidate
that improves the kernel can still lose on wall time, and that is a real result.

## Dimension 3 — roofline headroom

Time a copy of a known size on an otherwise idle card:

```python
a = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
b = torch.empty_like(a)
# event-time N copies, report bytes / seconds
```

Compute read and write traffic separately. Compare with a matched access pattern and vary the working set to distinguish cache reuse from streaming.

## Dimension 4 — tile and grid granularity

From the instantiated type (not from a header declaration): threadblock tile,
grid shape, and how much of the tile a real M utilises. A 128-row tile at M=1
spends 99.22 % of its row capacity on rows that do not exist, and a kernel whose
cost is flat in M below the tile height proves it by measurement.
