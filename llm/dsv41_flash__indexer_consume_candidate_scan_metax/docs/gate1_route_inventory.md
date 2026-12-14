# Gate 1 route inventory — operator category and legal candidate route

Status: **inventory/protocol only; not executed.** Read-only commands run only
after the coordinator confirms GPU recovery and assigns a physical card. This
task never starts, stops, or signals the service.

## Operator category (coordinator decision; PENDING)

The fused consume score is a per-query-row int8 contraction with a reduction
epilogue: M = 32 heads, N = 16,384 candidate columns, K = 128, int32
accumulator, followed by per-head ReLU, fp32 weighted head sum in four quads,
TF32 cross-quad reduce, post-sum K scale, and `-inf` masking.

| coordinator classification | route | consequence |
|---|---|---|
| Dense GEMM | MCTlassEx first, then MCTlass Base | exact-match and epilogue proof required |
| Reduction | mcTriton | keep the fused kernel; int8 `tl.dot` already proven exact |
| Anything else | **NO-CANDIDATE** | record the negative and stop; no forbidden route |

The category decision and the acceptability of an authored MCTlass Base
epilogue are recorded as DEC-2 / pending in the plan. Until then the route is
not final.

## MCTlassEx / MCTlass Base inventory (read-only, MACA 3.10.0.10)

Check on the deployment container, not from the SDK 3.8.2.6 wiki snapshot:

```bash
ls /opt/maca-3.10.0/include/mctlassEx /opt/maca-3.10.0/include/mctlass
grep -R "ScaledGEMM\|GemmUniversal\|LinearCombinationClamp" /opt/maca-3.10.0/include -n
nm -D --defined-only /opt/maca-3.10.0/lib/libmctlassEx.so | grep -i scaled
nm -D --defined-only /opt/maca-3.10.0/lib/libmctlass.so | grep -i int8
mxcc --version
sha256sum /opt/maca-3.10.0/include/mctlassEx/mctlassEx.h
```

MCTlassEx exact-match checklist (all must hold):

| dimension | requirement | evidence |
|---|---|---|
| dtype | int8 A/B, int32 (or reducible) accumulator, fp32 epilogue | header/symbol |
| layout | T-shaped vs NT vs TNT with the deployed operand strides | header/symbol |
| stride/alignment | K % 16 == 0; contiguous gathered K | header |
| scale layout | per-position K scale after the reduction, not in the GEMM epilogue | header |
| grouping | per-row gathered B (batch of ~1,024 independent contractions) | header |
| SDK/binary | MACA 3.10.0.10 specialization actually instantiated | `nm`/compile |
| epilogue | per-head ReLU + weighted head sum + post-sum scale + mask | header |

The KB (SDK 3.8.2.6) lead says `ScaledGEMM` is TNT-only, outputs bf16, and
applies scales in the GEMM epilogue, so it **fails** dtype, scale order, and
the reduction epilogue. Re-verify that negative on 3.10.0.10 before relying on
it. MCTlass Base has dense INT8 specializations with
`ElementAccumulator = int32` and `K % 16 == 0`; the stock
`LinearCombinationClamp` epilogue is not this reduction. The route is viable
only with a real specialization, or an authored MCTlass Base epilogue that the
coordinator accepts as MCTlass Base.

MCTlass proof (all five, not `can_implement()`/`Status::kSuccess`):

1. record which partial specialization was selected;
2. record the exact compile command/target and that it succeeded;
3. prove a GPU kernel actually launched (not an empty primary template);
4. prove the output buffer was written (poisoned before the run);
5. prove the output matches an independent reference (the CPU oracle).

## mcTriton reduction route (Step-0 already PASS)

The earlier single-GPU Step-0 probe on GPU7 (`runs/gate1_step0/probe.json`,
`docs/run_log.md`) proved on xcore1004:

- int8 `tl.dot` with int32 output is bit-exact for `A[64,128] × B[128,64]`,
  for `tl.trans(B[N,K])`, and for the heads-as-M `M=32` case;
- the LLIR has the integer MMA and **no `lds_trans`**;
- device `MetaX C550-PL`, capability `(8, 0)`, 104 APs.

Remaining Step-0 items: MCTlassEx/Base inventory on 3.10.0.10 and the
coordinator's category decision. Re-run the probe only if the assigned card or
SDK differs; do not re-run it blindly.

xcore1004 constraints: no `LDS_TRANS`; MACA swizzle-mask semantics differ from
NVIDIA. Load K as `[K,BN]` directly or use the SDK `Maca*` iterator/layout
types; never copy an NVIDIA swizzle mask.

## Forbidden-route audit

```bash
python3 -I scripts/candidate_route_audit.py --self-test
python3 -I scripts/candidate_route_audit.py --path solution
```

The audit flags TileLang-MACA, TileOPs-Metax, CuTe-DSL, `torch.compile`, CUDA
name tokens, and `.cu`/`.cuh` files. The current `solution/` tree passes; the
self-test covers every rule (18/18).

## Promotion prerequisite (production block tables)

Gate 1 cannot be promoted on the adapter's synthetic block tables (random
with replacement plus the newest block). The assigned-card correctness/A-B run
must substitute the production top-2048-by-block-max tables from the
coordinator capture, or record the run as a non-promotable scaffold result.
This is a hard Gate 1 checklist item.

## Route decision outcomes

| outcome | action |
|---|---|
| coordinator says Reduction; mcTriton probe passes | keep `solution/candidate_scores.py`; proceed to Gate 1 correctness |
| coordinator says Dense GEMM; MCTlassEx/Base exact match + five-point proof pass | record the specialization and proof; the candidate may be rewritten on that route |
| coordinator says Dense GEMM; no acceptable specialization/epilogue | **NO-CANDIDATE**; record the negative; do not use a forbidden route |
| coordinator says anything else | **NO-CANDIDATE**; record the negative |

## Evidence table (to fill at execution; do not fabricate)

| item | value |
|---|---|
| coordinator category decision | BLOCKED / PENDING |
| MCTlassEx header/symbol hashes on 3.10.0.10 | BLOCKED: coordinator container window |
| selected specialization / compile / launch / output / reference | BLOCKED: coordinator GPU slot |
| mcTriton Step-0 probe re-run (if needed) | historical PASS on GPU7; current slot BLOCKED |
| platform probe (`platforms/metax.py --json`) | BLOCKED: coordinator container window |
| forbidden-route audit | PASS (`solution/` clean, self-test 18/18) |
