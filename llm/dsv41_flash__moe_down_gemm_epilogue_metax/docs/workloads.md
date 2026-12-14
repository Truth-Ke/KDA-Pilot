# Frozen workload manifest — GAP-MOE-01 Gate 1A

Date: 2026-12-14. Source of truth: `bench/workloads.json`. Validator:
`tools/validate_workloads.py`; generator: `tools/generate_workloads.py`.
**These are frozen shape/traffic specifications, not measurements.** No
benchmark or GPU command was run in Gate 1A.

## 1. Fixed contract

| item | value |
|---|---|
| down GEMM `N` | 5,120 |
| down GEMM `K` | 288 (2,304 / TP8) |
| top-k | 6 |
| local experts | 384 (EP1) |
| TP / EP | 8 / 1 |
| output | bf16 `(M, 5120)` |
| A | int8 per-token |
| B | int4 per-channel (`group_size=null`) |
| routed scaling factor | 1.5 |
| weight application | inside `C` (`mul_routed_weight=True`) |
| reducer calls per step | 38 |
| reduce traffic formula | `M*(topk+1)*N*2` bytes |

The production provenance numbers (432.1 ms step, 5,042.9 us reduce, 1.17 %)
are recorded under `fixed.measured_*` with their kda-router2 source. They are
**reported external context, unverified in Gate 1A**: no raw trace, NCU
result, or hashed artifact for them is packaged here, so they are not a Gate
1A measurement or a re-validated number.

## 2. Row arithmetic

The manifest declares **39 rows** with **36 unique M values**:

- the 35-row mHC/MoE regression grid, read from the vendored excerpt
  `bench/provenance/official_api_compare_shapes.txt` (SHA-256
  `dc4a3e450e17282cbaef56896924b73499ccb49b048eb60aa133d51fdc36400c`;
  upstream lines 72-75 of `dsv41_flash__mhc_pre_metax`
  `scripts/official_api_compare.py`, upstream SHA-256
  `0f97225b847ea00cbecd83eb748e1523cf9942d50ee9b64378c5c2f59bd76ac8`). The
  vendored `bench/provenance/validate_full.json` (SHA-256
  `df9b40bb8f4fd956ecccb3e1a97e667bfc07475e7ba6d1a79a437f7d8f7903e4`)
  records the corresponding validation evidence. The upstream checkout is
  lineage only and is not read at runtime;
- the four Gate 0 production rows M = 176 / 2,539 / 8,368 / 16,384.

The overlaps are intentional and declared: 176, 2,539, and 16,384 appear once
in the grid and once as production rows. M = 8,368 is absent from the 35-row
grid because the deployed GSP request of 8,192 tokens measures 8,368 new
tokens; 8,192 remains a separate regression row. The manifest records
`overlaps` and `missing_from_grid` explicitly rather than silently
deduplicating.

The 35 grid values are:

```text
1,2,3,4,5,6,7,8,10,12,14,15,16,20,24,28,32,40,48,56,60,64,96,128,176,
256,384,512,768,1024,2539,2048,4096,8192,16384
```

## 3. Theoretical reduce traffic

| M | C rows (`M*6`) | reduce traffic (`M*7*5120*2`) | MB (decimal) |
|---:|---:|---:|---:|
| 176 | 1,056 | 12,615,680 B | 12.616 |
| 2,539 | 15,234 | 181,995,520 B | 181.996 |
| 8,368 | 50,208 | 599,818,240 B | 599.818 |
| 16,384 | 98,304 | 1,174,405,120 B | 1,174.405 |

These values are roofline inputs computed by the validator from
`M*7*5120*2`, not measured times. The reported external 132.7 us per call at
M = 2,539 is recorded as provenance and is not attached to a row as a latency
claim.

## 4. What the manifest does not claim

- It does not claim that the down GEMM sees exactly these M values in
  production. The 35-row grid is a regression set inherited from the mHC/MoE
  work; Gate 2 must capture the actual serving rows before any activation
  claim.
- It does not contain a row-level measured latency, speedup, or utilization
  number. The only measured fields are the three external scalar
  `fixed.measured_*` provenance values (plus the descriptive
  `fixed.measurement_provenance` string), which are reported, not re-verified;
  the validator rejects a row-level `latency_us`/`measured_latency_us` without
  a provenance field, and rejects top-level latency fields.
- It does not assert that a C550/per-channel combine exists. See
  `docs/handoff.md`.

## 5. Reproduce and validate

```bash
python3 tools/generate_workloads.py
python3 tools/validate_workloads.py --json-out docs/evidence/workloads_validation_20261214.json
python3 -m unittest tools/test_validate_workloads.py -v
```

The validator checks the schema, the 39/36 counts, the exact grid, the four
production rows, the fixed dimensions, the traffic formula, the overlap and
missing-row declarations, the provenance hashes, the `config.toml` pointers,
and the no-latency-claim rule.
