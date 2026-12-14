# Priority recomputation — unowned gaps (2026-12-14)

Formula (from `docs/gap_matrix.md` §0):
`priority = trace_share_% × (1 − 1/S) × portability × evidence_grade`.

| rank | id | share (%) | share label | S | 1 − 1/S | portability | grade | computed | recorded | delta |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | GAP-MOE-01 | 1.17 | measured (T4) | 10 | 0.9 | 0.5 (MCTlass) | 1.0 | 1.17 × 0.9 × 0.5 × 1.0 = 0.5265 | 0.53 | +0.0035 |
| 2 | GAP-MOE-02 | 0.1 (documented upper bound) | unmeasured | 2 | 0.5 | 0.8 (mcTriton) | 0.3 | 0.1 × 0.5 × 0.8 × 0.3 = 0.0120 | 0.01 | −0.0020 |
| 3 | GAP-HYG-01 | 0 (no steady TPOT share) | unmeasured | — | — | 0.8 | 0.3 | 0 × … = 0 | 0 | 0 |
| 4 | GAP-GRAPH-01 | 0 (no steady share) | unmeasured | — | — | 0 (graph/backend work) | 0.3 | 0 × … = 0 | 0 | 0 |
| 5 | GAP-SCHED-01 | 0 (no steady share) | unmeasured | — | — | 0 (risky cross-rank) | 0.3 | 0 × … = 0 | 0 | 0 |

Notes:

- **GAP-IDX-01 is not an unowned gap.** In the 2026-12-14 review
  reconciliation it is **OWNED** by `prefill_sparse_attn` (P1 consume) per
  `prompt.md:24-29` and the report §12.9 `kda-idxscores` Phase 2. Its prior
  unowned score is retained only as an owner reference: 2.8 × 0.5 × 0.4 ×
  0.6 = 0.3360 (recorded 0.34). It is not ranked above and no competing task
  is proposed.
- GAP-MOE-02's matrix row gives `<0.1 %` as the estimate; the table uses the
  documented 0.1 % upper bound, so 0.01 is an upper bound, not a measurement.
- GAP-HYG-01 previously showed `≈0.01` with no numeric share and `S = —`;
  with no steady TPOT share the formula yields 0, which is now recorded.
- GAP-GRAPH-01 and GAP-SCHED-01 have portability 0 (not kernel work / risky
  cross-rank change), so their priority is 0 regardless of share.
- Measured vs extrapolated labels are part of the score; no extrapolated row
  is presented as measured.
