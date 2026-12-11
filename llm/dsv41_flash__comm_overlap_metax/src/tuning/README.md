# MCCL file-tuning experiment files (C550 TP8)

These `.cfg` files are **configuration only** — no vendor binary (MCCL or
mcoplib) is patched. They have no effect unless `MCCL_USE_FILE_TUNING=1` is
exported; the candidate is default-off.

## Why

Measured on the 15:00–16:08 GPU rounds (`docs/results.md` §3b): the deployed
MCCL AllReduce at the bs=15 decode payload (153,600 B) takes **15.18 µs**
standalone graph replay (58.6% of the 8.9 µs launch floor), while the fast LL
path at 112 KiB takes **10.33 µs** and its marginal bandwidth is ~50 GB/s
(PCIe Gen5 roof). Extrapolating that slope to 153,600 B gives **~11.8 µs**
(prediction, not a measurement), which would be **~75%** utilization and a
**1.29x** operator speedup — above the 70% floor.

The cliff between 112 and 144 KiB coincides with the default LL buffer size
(128 KiB). Two mechanisms may hold the LL path at large sizes:

1. `MCCL_PROTO=LL` + `MCCL_LL_BUFFSIZE>=262144` — force LL and make the buffer
   large enough to hold the message. Earlier rounds tested each alone (LL with
   the default 128 KiB buffer: 18.90 µs eager; `LL_BUFFSIZE=256K` with the
   default protocol: 15.22 µs), never the combination.
2. `MCCL_USE_FILE_TUNING=1 MCCL_TUNING_FILE=<file>` — MCCL's own size→algo/proto
   table. Each row is `nodeType,nNodes,nRanks,Op,start-Algo:Proto-...`; these
   files ask for `Ring:LL` up to the file's ceiling and `Ring:Simple` above,
   which is an in-MCCL per-size guard (prefill stays Simple for the 256 KiB /
   640 KiB files).

Rows cover every nodeType (0–6) and both 8 and 16 ranks so the file matches
whichever topology model MCCL detects; all rows carry the same policy, so a
row mismatch cannot silently change it.

## Files

| file | LL ceiling | covers |
|---|---:|---|
| `tuning_c550_tp8_ll256k.cfg` | 256 KiB | decode VERIFY payloads ≤153,600 B |
| `tuning_c550_tp8_ll640k.cfg` | 640 KiB | + bs=15 DRAFT (614,400 B) |
| `tuning_c550_tp8_ll2m.cfg` | 2 MiB | + 176-token prefill (901,120 B) |

## Measured outcome (2026-12-10 open window): NEGATIVE

The revival was tested and failed. `MCCL_USE_FILE_TUNING=1` is parsed and the
prepared rows match the detected nodeType 0 / 1 node / 8 ranks, but MCCL's
debug selector still prints `153600 FC Simple 8`; timings tie at
15.14–15.19 µs (control 15.17 µs). `MCCL_PROTO=LL` with
`MCCL_LL_BUFFSIZE=262144` is 15.17 µs; 524288 still selects FC Simple; 1 MiB
hangs in `mxkwCreateQueueBlock` retries. These files are kept as measured
negative evidence; do not enable them.

## Slot plan

Run only in a coordinator-announced dedicated TP8 slot:

```bash
# timing matrix (refuses without --i-have-slot)
bash scripts/mccl_knob_matrix.sh --i-have-slot

# full decode sweep with the winning env (example)
bash scripts/mccl_microbench.sh runs/run_dev_mccl/slot/sweep_ll256k \
    --tag sweep_ll256k --taskset 176-191 --graph 10 \
    --min-bytes 10240 --max-bytes 153600 --step-bytes 10240 \
    --env MCCL_PROTO=LL --env MCCL_LL_BUFFSIZE=262144
```

Precision: the LL path changes the reduction order, so the collective must
pass `all_reduce_perf -c 1` and the model-level QA equivalence gate before any
shipping claim; Gate 3 (same-script e2e) remains a service-run item.
