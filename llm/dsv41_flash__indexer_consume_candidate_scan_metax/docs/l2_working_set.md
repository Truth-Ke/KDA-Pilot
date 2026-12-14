# Synthetic L2 working-set model — candidate-only consume score

Status: **modeled, not measured.** No speedup is claimed. The overlap
fractions and the 128K block pool are synthetic; the production block-table
overlap must be measured in the standalone A/B.

Constants:

- position record: 132 B (128 int8 payload + 4 B fp32 scale)
- block: 8 positions = 1056 B
- row candidate set: 2048 blocks = 2162688 B (2.062 MiB)
- L2: 8388608 B (8 MiB)
- arithmetic intensity: 32.00 MACs per payload byte, 31.03 MACs per record byte
- modeled bandwidth ceiling: 1300 GB/s (measured copy range 1300-1333 GB/s)

## Group union for 1024 rows

| scenario | BM | union bytes | union MiB | fits 8 MiB L2 | modeled stream ms |
|---|---:|---:|---:|:---:|---:|
| full_overlap | 1 | 2162688 | 2.062 | yes | 1.704 |
| full_overlap | 2 | 2162688 | 2.062 | yes | 0.852 |
| full_overlap | 4 | 2162688 | 2.062 | yes | 0.426 |
| full_overlap | 8 | 2162688 | 2.062 | yes | 0.213 |
| full_overlap | 16 | 2162688 | 2.062 | yes | 0.106 |
| partial_0.5 | 1 | 2162688 | 2.062 | yes | 1.704 |
| partial_0.5 | 2 | 3244032 | 3.094 | yes | 1.278 |
| partial_0.5 | 4 | 5406720 | 5.156 | yes | 1.065 |
| partial_0.5 | 8 | 9732096 | 9.281 | no | 0.958 |
| partial_0.5 | 16 | 18382848 | 17.531 | no | 0.905 |
| partial_0.75 | 1 | 2162688 | 2.062 | yes | 1.704 |
| partial_0.75 | 2 | 2703360 | 2.578 | yes | 1.065 |
| partial_0.75 | 4 | 3784704 | 3.609 | yes | 0.745 |
| partial_0.75 | 8 | 5947392 | 5.672 | yes | 0.586 |
| partial_0.75 | 16 | 10272768 | 9.797 | no | 0.506 |
| independent_128k_pool | 1 | 2162688 | 2.062 | yes | 1.704 |
| independent_128k_pool | 2 | 4055040 | 3.867 | yes | 1.597 |
| independent_128k_pool | 4 | 7159680 | 6.828 | yes | 1.410 |
| independent_128k_pool | 8 | 11356553 | 10.830 | no | 1.118 |
| independent_128k_pool | 16 | 15258766 | 14.552 | no | 0.751 |

Largest power-of-two BM that fits the 8 MiB L2:

- full_overlap: BM=1024
- partial_0.5: BM=4
- partial_0.75: BM=8
- independent_128k_pool: BM=4

The modeled stream time is a lower bound on K traffic only; it excludes
the int8 MMA, the epilogue, the gather indexing, and launch overhead. It
is not a candidate latency and must not be promoted as one.
