# Dispatch table — shape-guarded candidate (evidence: `runs/run_004`)

Guard: `QK_CAND_ALLOWED_M_KV` / `QK_CAND_ALLOWED_M_QLORA` in `src/candidate.py` (`_parse_allowed`); token-count allowlists such as `1-60,1024`; `none` disables a chain. Shapes outside the list return False and the caller runs the deployed kernels. Empty (default) means no guard configured.

Deployed this round: `QK_CAND_ALLOWED_M_KV=4096,8192,16384`, `QK_CAND_ALLOWED_M_QLORA=none`.

Eligibility: regime-util >= 85%, or >= 70% with operator speedup >= 1.05x; every guarded shape must be >= 70%; unguarded shapes must stay within a 1% band (no regression).

| workload | used | regime | util % | speedup | weight | eligible |
|---|---|---|---:|---:|---:|---|
| `kvchain_m1` | no | launch/latency-bound | 37.37 | 1.000 | 1.0 | no |
| `kvchain_m2` | no | launch/latency-bound | 27.03 | 0.999 | 1.0 | no |
| `kvchain_m3` | no | launch/latency-bound | 26.82 | 0.999 | 1.0 | no |
| `kvchain_m4` | no | launch/latency-bound | 26.82 | 0.998 | 1.0 | no |
| `kvchain_m5` | no | launch/latency-bound | 26.74 | 0.997 | 1.0 | no |
| `kvchain_m6` | no | launch/latency-bound | 26.87 | 0.999 | 1.0 | no |
| `kvchain_m7` | no | launch/latency-bound | 26.68 | 0.997 | 1.0 | no |
| `kvchain_m8` | no | launch/latency-bound | 26.74 | 0.999 | 1.0 | no |
| `kvchain_m10` | no | launch/latency-bound | 27.11 | 0.999 | 1.0 | no |
| `kvchain_m12` | no | launch/latency-bound | 27.2 | 0.999 | 1.0 | no |
| `kvchain_m14` | no | launch/latency-bound | 27.2 | 1.000 | 1.0 | no |
| `kvchain_m15` | no | launch/latency-bound | 27.15 | 0.999 | 1.0 | no |
| `kvchain_m16` | no | launch/latency-bound | 27.19 | 0.999 | 0.0 | no |
| `kvchain_m20` | no | launch/latency-bound | 26.9 | 0.999 | 0.0 | no |
| `kvchain_m24` | no | launch/latency-bound | 26.93 | 1.000 | 0.0 | no |
| `kvchain_m28` | no | launch/latency-bound | 26.92 | 0.999 | 0.0 | no |
| `kvchain_m32` | no | launch/latency-bound | 26.89 | 1.000 | 0.0 | no |
| `kvchain_m36` | no | launch/latency-bound | 26.73 | 1.000 | 0.0 | no |
| `kvchain_m40` | no | launch/latency-bound | 26.68 | 0.999 | 0.0 | no |
| `kvchain_m44` | no | launch/latency-bound | 26.73 | 1.000 | 0.0 | no |
| `kvchain_m48` | no | launch/latency-bound | 27.11 | 1.000 | 0.0 | no |
| `kvchain_m52` | no | launch/latency-bound | 26.66 | 1.000 | 0.0 | no |
| `kvchain_m56` | no | launch/latency-bound | 26.81 | 1.000 | 0.0 | no |
| `kvchain_m60` | no | launch/latency-bound | 26.85 | 1.000 | 0.0 | no |
| `kvchain_m1024` | no | bandwidth-bound | 16.73 | 1.008 | 1.0 | no |
| `kvchain_m4096` | yes | bandwidth-bound | 70.57 | 2.942 | 1.0 | yes |
| `kvchain_m8192` | yes | bandwidth-bound | 73.72 | 2.924 | 1.0 | yes |
| `kvchain_m16384` | yes | bandwidth-bound | 82.37 | 3.175 | 1.0 | yes |
| `qlora_m1` | no | launch/latency-bound | 23.42 | 1.000 | 1.0 | no |
| `qlora_m2` | no | launch/latency-bound | 23.59 | 1.001 | 1.0 | no |
| `qlora_m3` | no | launch/latency-bound | 23.46 | 0.998 | 1.0 | no |
| `qlora_m4` | no | launch/latency-bound | 23.6 | 1.004 | 1.0 | no |
| `qlora_m5` | no | launch/latency-bound | 23.45 | 1.002 | 1.0 | no |
| `qlora_m6` | no | launch/latency-bound | 23.37 | 0.996 | 1.0 | no |
| `qlora_m7` | no | launch/latency-bound | 23.38 | 1.003 | 1.0 | no |
| `qlora_m8` | no | launch/latency-bound | 23.27 | 1.001 | 1.0 | no |
| `qlora_m10` | no | launch/latency-bound | 23.26 | 0.996 | 1.0 | no |
| `qlora_m12` | no | launch/latency-bound | 23.22 | 1.006 | 1.0 | no |
| `qlora_m14` | no | launch/latency-bound | 23.16 | 0.999 | 1.0 | no |
| `qlora_m15` | no | launch/latency-bound | 23.12 | 0.999 | 1.0 | no |
| `qlora_m16` | no | launch/latency-bound | 23.24 | 1.006 | 0.0 | no |
| `qlora_m20` | no | launch/latency-bound | 23.7 | 1.000 | 0.0 | no |
| `qlora_m24` | no | launch/latency-bound | 23.69 | 1.000 | 0.0 | no |
| `qlora_m28` | no | launch/latency-bound | 23.61 | 1.003 | 0.0 | no |
| `qlora_m32` | no | launch/latency-bound | 23.57 | 0.997 | 0.0 | no |
| `qlora_m36` | no | launch/latency-bound | 24.19 | 0.998 | 0.0 | no |
| `qlora_m40` | no | launch/latency-bound | 24.17 | 1.000 | 0.0 | no |
| `qlora_m44` | no | launch/latency-bound | 24.07 | 1.000 | 0.0 | no |
| `qlora_m48` | no | launch/latency-bound | 24.57 | 0.999 | 0.0 | no |
| `qlora_m52` | no | launch/latency-bound | 24.51 | 1.001 | 0.0 | no |
| `qlora_m56` | no | launch/latency-bound | 24.41 | 1.000 | 0.0 | no |
| `qlora_m60` | no | launch/latency-bound | 24.55 | 1.004 | 0.0 | no |
| `qlora_m1024` | no | bandwidth-bound | 17.49 | 1.011 | 1.0 | no |
| `qlora_m4096` | no | bandwidth-bound | 17.13 | 0.996 | 1.0 | no |
| `qlora_m8192` | no | bandwidth-bound | 18.02 | 0.994 | 1.0 | no |
| `qlora_m16384` | no | bandwidth-bound | 18.32 | 0.998 | 1.0 | no |

## Round summary

- guarded shapes: ['kvchain_m16384', 'kvchain_m4096', 'kvchain_m8192']
- guarded serving shapes: ['kvchain_m16384', 'kvchain_m4096', 'kvchain_m8192']
- util>=70 on every guarded shape: True (below70: [])
- util>=85 target: False (mid band: ['kvchain_m4096', 'kvchain_m8192', 'kvchain_m16384'])
- operator speedup, guarded shapes: 3.0139
- operator speedup, guarded serving weighted: 3.0139
- unguarded shapes outside the 1% band: []
- eligible shapes (allowlist candidates): ['kvchain_m16384', 'kvchain_m4096', 'kvchain_m8192']

