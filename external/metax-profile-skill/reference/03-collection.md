# Collection recipes

## 1. Per-kernel attribution

This example runs from a task directory in a full checkout. It assumes
the two local modules expose the illustrated normalization ABI. For other
interfaces, profile the matching task callables directly.

```bash
export PATH=/opt/conda/bin:$PATH
repo=$(git rev-parse --show-toplevel)
CUDA_VISIBLE_DEVICES="$KDA_GPU_ID" MACA_VISIBLE_DEVICES="$KDA_GPU_ID" \
  /opt/conda/bin/python "$repo/external/metax-profile-skill/scripts/profile_kernel.py" \
    --baseline baseline/deployed_rmsnorm.py:rmsnorm_baseline \
    --candidate solution/rmsnorm_mctriton.py:rmsnorm_candidate \
    --shape 1024,4096 --iters 50
```

The helper profiles the baseline and candidate separately, so a kernel name
shared by both sides appears in two tables. The ratio uses summed device time
per operator call.

An earlier C500 capture for this workload printed the following kernel rows:

```text
kernel                                                    calls  self_dev_us   avg_us
void flashinfer::norm::RMSNormKernelOptimizedDynamic<fal     50       1178.1    23.56
_rmsnorm_kernel                                              50        917.0    18.34

```

The kernel names identify the deployed FlashInfer baseline and the mcTriton
candidate in this capture. Their device-time ratio was about 1.285x. A separate
wall-clock measurement gave about 1.16x for the same shape.

## 2. Host API and launch timeline

```bash
mkdir -p profile/<run>/reports && cd profile/<run>/reports
CUDA_VISIBLE_DEVICES=<id> MACA_VISIBLE_DEVICES=<id> \
  mcTracer --name main -t api,stream /opt/conda/bin/python ../harness.py
```

Produces `tracer_out_<timestamp>/main-<pid>.json`, Chrome-trace format.
Measured size for a 20-iteration 512x512 bf16 matmul: **339 events, 88 KB**,
categories `Launch` (44) plus runtime API calls (`mcGetDeviceCount`,
`mcGetDeviceProperties`, ...). It records **what was launched**, not how well it
ran. Do not derive occupancy from it.

## 3. Clock, power and device state

```bash
mx-smi --show-clock -i <id>
mx-smi --show-power-mode -i <id>
mx-smi --show-dpm -i <id>
mx-smi -L                      # physical id, PCI bus, UUID
```

Measured on this container: idle XCORE **428 MHz**, sustained load **1125 MHz**
(2.63x), power mode **Normal**. Record these in `env.md` for every run.

## 4. Environment and diagnostics

```bash
mx-report --get-envinfo
```

Feeds `env.md`. Useful when a result is surprising and you need to prove the
stack has not changed.

## 5. What to record alongside every artifact

Physical GPU id, PCI bus, UUID; XCORE before and after; power mode;
`host_load`; warmup and iteration counts; the exact command line.
Without these a profile cannot be compared with any other profile.
