# Gate 0 — GAP-IDX-01: candidate-only scoring for the prefill consume pass

Status: **CPU-only Gate 0. No GPU, no service action, no code integration, no
remote write.** Date 2026-12-13/14 (task launched 23:48). Task
`dsv41_flash__indexer_consume_candidate_scan_metax`.

Scope: the DSV4.1-Flash prefill indexer **consume score contraction** — score
only the published `topk_blocks × 8 = 16,384` candidate columns per query row
instead of the full compressed-KV width. It is **score-only**. Selection
(`topk_among_blocks` / `candidate_topk`) is owned by `prefill_sparse_attn` P1
and is not modified here; the score stream and `scoring.py` are owned by
`indexer_score_stream`.

Evidence tags used below:

| tag | meaning |
|---|---|
| **[S]** | derived from deployed source in this tree (exact, reproducible) |
| **[M]** | measured number quoted from the production report/trace (not re-measured here) |
| **[E]** | extrapolated / modeled by this Gate 0 (not measured) |
| **[P]** | prior-task probe evidence against the installed DeepGEMM/ mcoplib wheel |
| **[KB]** | MetaX-KernelWiki evidence (pinned corpus, not re-measured) |
| **[W]** | installed-wheel header/signature read on container 49477 (read-only, 2026-12-14) |
| **[R]** | authoritative MetaX rules / coordinator instruction |

**Authoritative MetaX contract.** `llm/docs/metax_kernel_optimization_rules.md`
(committed `9d37021`, copied into this worktree) **replaces**
`llm_kernel_optimization_rules.md` for C500/C550 tasks; the NVIDIA document is
not this task's contract. Consequences applied here [R]:

- candidates are **MCTlassEx / MCTlass Base for GEMM** and **mcTriton for
  norm / RoPE / elementwise / reduction / layout**; TileLang-MACA,
  hand-written CUDA-C++, CuTe-DSL and `torch.compile` are **forbidden
  candidate routes** (rules §3);
- platform facts are probed on the target container, never assumed
  (`platforms/metax.py --json`, rules §2);
- the deployment device is **xcore1004**: it has **no LDS_TRANS** (the
  xcore1500 path; also `[KB]` `wiki/api/mctlass-layout.md:20`), and MACA
  swizzle-mask semantics differ from NVIDIA's — the candidate must not rely on
  either assumption;
- there are **no hardware counters** (occupancy, memory throughput, stall
  reasons); profiling is `torch.profiler` + `mcTracer` + a measured roofline
  (rules §8; see §5.3 below).

Trees:

- **MX** = `/home/tk/work_new/metax_sglang` @ `a5817cbe` (`release/v0.5.22`
  merge) + the 11 staged KDA patches (`git status`/`git diff HEAD`); the live
  container tree must be re-hashed at the next window (the P1 task records that
  the remote `candidate_blocks.py` differs from the local one,
  `prefill_sparse_attn` `docs/gate0_p1_consume_aot.md` §1).
- **NV** = `/home/tk/work_new/data/nv_sglang` @ `03f956ea`.
- **KB** = `external/MetaX-KernelWiki` @
  `738a12684143734c19ebe749b4ee0990f82470ff` (cutoff 2026-11-30). The KB's
  MCTlass/MCTlassEx facts are pinned to SDK **3.8.2.6**; the deployment
  container is MACA **3.10.0.10** (mcoplib 0.4.15). Per rules §2/§7 a wiki
  page is a lead, not evidence: verify the selected specialization / API in
  the deployment headers and binary before relying on it.
- Deployed wheel evidence: DeepGEMM `0.6.0+maca3.10.0.4.dsv41torch2.10`,
  mcoplib 0.4.15 (live on container 49477; see `docs/run_log.md`).
- **Live tree** (container 49477, `/root/metax_sglang`): `scoring.py` and
  `index_logits.py` are identical to this worktree; `dense_blocks.py` is the
  P0c-patched `1cb20209…` variant (publish path only) with the consume path
  shifted **+3 lines** (`_consume_prefill_blocks` at `:448`,
  `_consume_tile_blocks` at `:471`, `topk_among_blocks` at `:485`);
  `candidate_blocks.py` is the larger deployed `774a9b1d…` variant (selection
  is P1-owned). Hashes in `docs/run_log.md`. Citations below use the local
  worktree lines; add the shift when reading the live tree.

Line numbers are from the MX working tree; function names are given so the
citations survive the staged-patch line shift.

---

## 0. One-paragraph result

The deployed prefill candidate flow re-scores the **full compressed-KV width**
on the four ratio-1 consumer layers (24/28/32/36) even though those layers then
select only inside the 2,048 published blocks (`dense_blocks.py:445-495`).
The candidate-only golden formula is derived exactly below: per-row int8 dot
with a **per-(row,head) Q scale folded into the fp32 head weight**, a
**per-position K scale applied after the RELU-and-weighted head sum**, int32
per-head accumulation, and `-inf` at invalid candidate columns. The
`candidate_width*2 <= lc` gate means the path is **ineligible at 8K/15,360 and
eligible for `lc >= 32,768`** (128K ratio-1 `lc = 131,072`: 8× narrower per
row). The deployed checkpoint's consume path exists **only on ratio-1 layers**,
so the audit's ratio-2/ratio-4 gate rows are generic arithmetic, not reachable
configurations for this model. The addressable share at 128K is modeled at
**f_consume ≈ 10–12.5 % of prefill kernel time** (the audit's 2.8 % flat-share
extrapolation ignores the quadratic growth of the indexer score with context;
sparse attention, MoE and the dense GEMMs are ~linear in rows).
The operator win is **not** a free 8×: per-row candidate gathering destroys the
full-width kernel's cross-row K reuse, so the candidate kernel becomes
K-traffic/L2-bound; the realistic per-call speedup must be measured
(Gate 1). Verdict: **conditional GO** — build the scorer only after a
coordinator-run **single-request `long1` 128K trace/counter** replaces the
estimate (never 8×128K), a **legal candidate route** is confirmed under the
MetaX rules (MCTlassEx/Base GEMM vs mcTriton Reduction; §2.5), and the
xcore1004 `LDS_TRANS`/swizzle constraints are respected.

---

## 1. What actually runs (deployed source)

### 1.1 Layer roles [S]

The served checkpoint (`indexer-mask-topk` `docs/gate0.md` §3 for the layer
ids/config; the role predicates are `dsv41_sparse.py:210-211`):

| item | value |
|---|---|
| `index_source_layer_ids` (8 layers own an indexer) | `[2, 8, 14, 20, 24, 28, 32, 36]` |
| `candidate_source_layer_id` | `20` |
| candidate **consumers** | `24, 28, 32, 36` (`uses_candidates = 20 < layer_id`) |
| full-top-k layers (no candidates) | `2, 8, 14` |
| `compress_ratios` | layers 2–19 ratio 2; layers 20–39 ratio 1 |
| `index_topk` | 512 |
| `candidate_topk_blocks` | 2048 |
| `candidate_block_size` | 8 |
| index heads × head dim | 32 × 128 |

Per prefill forward the backend dispatches exactly one of
publish / consume / full-top-k per indexer layer
(`deepseek_v4_backend.py:4073-4074`, `:4103-4109`; `dsv41_sparse.py:210-211`):

- layers 2/8/14 (ratio-2): `full_topk_indexer.topk_prefill` — one full-width
  score pass each;
- layer 20 (ratio-1 source): `publish_prefill` — one full-width score pass,
  block maxima → top-2048 blocks, plus its own token top-k;
- layers 24/28/32/36 (ratio-1 consumers): `consume_prefill` — **one more
  full-width score pass each**, then select inside the published blocks.

That is the 8 `int8_mqa_logits` calls per prefill step in the production report
`[M]` (5 ratio-1: layer 20 publish + 4 consumes; 3 ratio-2: full-top-k). **The
gap is exactly the four consume calls.**

### 1.2 Call chain [S]

```
deepseek_v4_backend.py:4073  is_source/is_consumer = layer.indexer.is_candidate_source / uses_candidates
  -> :4107  self.prefill_candidates.consume_prefill(inputs, published)   # layers 24/28/32/36
dense_blocks.py:171          DenseBlocksBackend.consume_prefill
  -> :301  _deep_gemm_consume_prefill
       kv = token_to_kv_pool.get_low_ratio_index_k_fp4(layer_id, data.k_slots)   # full flat K
  -> :311  selected = _consume_prefill_blocks(data, kv, topk, published.blocks, block_size)
dense_blocks.py:445          _consume_prefill_blocks
  -> :454  for tile, logits in score_tiles(data, kv, width_align=block_size)   # FULL WIDTH
  -> :468  _consume_tile_blocks
       :482  positions = topk_among_blocks(logits[rows, :ceil(lc/8)*8], lens[rows],
                                           blocks[rows], out.shape[1], block_size=8)
       :489  out[rows] = positions + starts[rows]   (request-local -> flat-K column)
scoring.py:301               score_tiles -> index_logits.py:72 flat_index_logits_tiles
index_logits.py:121          deep_gemm.int8_mqa_logits(q[tile], kv, weights[tile],
                                     starts, starts+lengths, clean_logits=False)
                             -> fp32 logits [rows_tile, width], width = align(max lc, 8)
```

The published blocks are produced by the source layer:

```
dense_blocks.py:380  _publish_prefill_blocks
  -> :391  width = min(topk_blocks, ceil(max(lens_per_request) / block_size))
  -> :400  for tile, logits in score_tiles(...)        # FULL WIDTH, unchanged by this task
  -> :401  _publish_tile_blocks -> select_candidate_block_ids  (candidate_blocks.py:409)
```

`blocks` layout: int32 `[rows, width]`, unordered, `-1` padded
(`candidate_blocks.py:409-430`); `CANDIDATE_BLOCK_SIZE = 8`
(`candidate_table.py:22`). At 128K: `width = min(2048, 16,384) = 2048`
→ candidate width `2048 × 8 = 16,384`.

### 1.3 The full-width consume score is real [S]

`_consume_prefill_blocks` calls `score_tiles` unconditionally; nothing slices
the logits to candidate columns before the GEMM. `int8_mqa_logits` is called
with the **request-start/length windows**, i.e. the whole visible compressed
context, and writes fp32 `[rows, align(max_lc)]`. The consume-only K gather is
the full flat K (`get_low_ratio_index_k_fp4(layer_id, data.k_slots)`,
`deepseek_v4_memory_pool.py:905-940`: int8 payload `[n,128]` + fp32 scale
`[n]`). The selection afterwards reads only candidate columns, but the score
pass has already paid for the full width.

Amdahl check against production `[M]` (report §12.9, lines 1878-1884; EXTEND
step `bs=14 / 2,539 rows`, per-request `lc ≈ 8,384` ratio-1):
5 ratio-1 calls × 733 µs = 3.665 ms, of which the **4 consume calls = 2.932 ms
= 60.0 % of the 4.886 ms score total**. The same step's prefill kernel time is
446.4 ms (`indexer_score_stream` trace analysis of the retained production
trace), so consume = **0.657 %** of that tail-chunk step. This is the
calibration anchor, not the 128K estimate.

---

## 2. Golden formula: candidate-only scoring

### 2.1 Operand semantics of the deployed int8 path [S]

The deployed int8 index cache is what `int8_mqa_logits` reads. All formulas
below are source-exact; the candidate kernel reads the **stored** q/K bytes and
must not re-quantize.

**Q (produced once per forward by the fused MACA kernel).**
`scoring.py:176-206` calls `fused_q_indexer_rope_hadamard_quant(...,
torch.int8, hadamard=False)`; the kernel is `main_norm_rope.cuh:770-789`:

```
q_scale[r,h] = max(1e-4, max_d |q_fp32_rope[r,h,d]|) / 127
q_int8[r,h,d] = clamp_trunc_toward_zero(q_fp32_rope[r,h,d] * (1/q_scale[r,h]), -128, 127)
w_eff[r,h]    = weight_bf16[r,h] * weight_scale * q_scale[r,h]        (fp32)
weight_scale  = softmax_scale * n_heads**-0.5 = index_head_dim**-0.5 * 32**-0.5
```

Key point: **the Q scale is per (row, head)** and is folded into the head
weight; `int8_mqa_logits` receives no separate Q scale. `pack_int8` is a
clamp-and-cast (truncation, not round; `main_norm_rope.cuh:44-54`). The int8
path applies **no Hadamard** on Q or K (`hadamard=False`;
`fused_norm_rope_v2_maca.cuh` `kUseHadamard=false` for the V4.1 reference
indexer).

**K (written once per compressed position).** `fused_norm_rope_indexer`
(`fused_norm_rope_v2_maca.cuh:225-299`, int8 branch at `:268-299`):

```
k_scale[j] = max(1e-4, max_d |k_fp32_norm_rope[j,d]|) / 127
k_int8[j,d] = clamp_trunc_toward_zero(k_fp32_norm_rope[j,d] * (1/k_scale[j]), -128, 127)
```

The pool packs one slot as `128 int8 + 4 B fp32` = 132 B
(`fp4_indexer.py:17-28`, `gather_int8_index_k` at `:565-596`;
`get_index_k_fp4` int8 branch at `deepseek_v4_memory_pool.py:922-938`). The
prefill `kv` operand is `(payload [columns,128] int8, scales [columns] fp32)`.

**Deployed full-width score (the reference) [W].** `flat_index_logits_tiles`
(`index_logits.py:72-140`) calls
`int8_mqa_logits(q[tile], kv, w_eff[tile], starts, starts+lens,
clean_logits=False)`. The live wheel
(`deep_gemm 0.6.0+maca3.10.0.4.dsv41torch2.10`, container 49477) has the
signature `(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end,
clean_logits=False, backend='maca_c', schedule_meta=None)` — **no
`max_seqlen_k`** (`docs/run_log.md`). The int8 nonpaged epilogue read from the
installed headers:

- `mqa_dtype_policy.hpp:67-142` (`Int8MqaPolicy`): `Accum = INT4` (int32); the
  per-head MMA is `int8_mma_16x16x16` (K16; the packed K32 builtin is
  xcore1500/1600, **not** xcore1004); `relu_pair` does exact integer
  `max(0, acc)` then widens to fp32; `relu_pair_x2` computes `2*relu` and
  exports `kCoeffScale = 0.5`.
- `mqa_dtype_policy.hpp:235-338`: `mqa_weight_acc_pair` fuses `relu * w_eff`
  into an fp32 packed FMA; `mqa_fold_kv_scale` folds the 0.5 into the KV scale
  (a power of two, so bit-identical to the plain-relu path).
- `mqa_epilogue.hpp:60-84` (`reduce_and_scale`): `reduce_total` first, then the
  KV scale — **KV scale after the cross-head reduction**.
- `mqa_reduce.hpp:28-48` (`mqa_quad_reduce_tf32`): the four head-quad partials
  are summed by a **TF32 MMA** (A=ones, B={partial,0}), not a plain fp32 sum.
- `nonpaged/dense_kv128.hpp:193-260` (windowed dense KV128 kernel): per query
  row, the head-fragment loop `m` and elements `e` run
  `sum = mqa_weight_acc_pair(accum[0], accum[1], coeff[e], sum, e)`; then
  `reduce_total<FLOAT2,false>` and
  `out = quad_total * cached_kv_scale_pair` (scale folded by 0.5).

Per valid cell:

```
acc_h = Σ_d q_int8[r,h,d] * k_int8[j,d]           # int32 exact, K=128, 16x16x16 MMA
pe_q  = Σ_{h in quad q} w_eff[r,h] * relu(acc_h)  # fp32 FMA within each of 4 head quads
total = TF32_quad_sum(pe_0..pe_3)                 # mqa_quad_reduce_tf32
score = k_scale[j] * total                        # KV scale after the reduction
```

The candidate must replicate the **head-quad split + TF32 cross-quad sum** for
bitwise equality; a plain fp32 32-head sum is mathematically equivalent but
differs by TF32 rounding (the prior two-route probe measured max abs ≈ 0.13).
Applying `kv_scale` before the reduction is a bug (alternative backends
measured max abs ≈ 10.6 in the 8K probe).

`relu` is per head **before** the weight multiply (the head weight may be
negative; the torch reference is identical: `dsv41_sparse.py:300-306`,
`(s.relu() * weights).sum(dim=1)`). The K scale is applied **once, after the
head sum** — not per head and not inside the dot.

### 2.2 Candidate-only score [S + NV structure]

For a request with visible compressed length `lc`, published blocks
`B[r, 0..n-1]` (`n = blocks.shape[1] = min(2048, ceil(lc/8))`, `-1` padded),
and candidate slot `m ∈ [0, 8n)`:

```
b        = B[r, m // 8]
pos      = b * 8 + (m % 8)
valid    = (b >= 0) and (pos < lens[r]) and (pos < lc)
flat_col = start_r + pos                  # request-local -> flat-K column
slot     = k_slots[flat_col]              # index-K pool slot
S[r,m]   = valid ? k_scale[flat_col] * Σ_h w_eff[r,h] * relu(acc_h(pos)) : -inf
```

Output: **fp32 `[rows, 8n]` in candidate/block order** (candidate slot `m`
↔ block `m//8`, offset `m%8`), `-inf` at every invalid column. This is exactly
NV's `candidate_scores` contract (`NV: candidate_scores.py:93-132`: per-head
`[rows, heads, width]`, `(relu * weights).sum(dim=1).float()`, then mask) and
its `ChunkScores.candidate_only` contract (`NV: scoring.py:392-398,489-513`).
The per-head dot in NV is bf16 `tl.dot`; **our candidate must use int8 dot with
int32 accumulation** to match the deployed int8 path.

Important layout consequence: `topk_among_blocks` cannot consume this buffer
unchanged — it indexes `logits[r, block_id*8 + j]` (position order). The
candidate-ordered selection is a **P1-owned** entry; NV has it as
`candidate_topk` (`NV: candidate_blocks.py:459-479`: top-k over candidate
columns → `blocks[slot//8]*8 + slot%8` → mask `-inf`). MX has no
`candidate_topk`. The P1 AOT consume candidate already runs the k=512
`topk_transform_v1` with `page_size=block_size=8` and `page_table=blocks`
(`prefill_sparse_attn/STATUS.md` P1 entry; `topk.py:138-146`), which is
exactly the mapping `candidate slot -> position` we need, and its guard
`flat_width <= 16384` (`prefill_sparse_attn`, `src/phase3_p1_consume_aot.py`)
equals our candidate width. Coordination item: P1 exposes a candidate-ordered
entry (or accepts `candidate_only=True`); this task does not add or modify
selection code.

### 2.3 Scale/accumulation semantics vs the deployed full-width int8 path

| aspect | deployed full-width int8 consume | candidate-only int8 scorer (required) |
|---|---|---|
| Q quant/scale | per (row,head), folded into `w_eff` | identical bytes/weights, no re-quant |
| K quant/scale | per position (128-dim row), fp32 scale | identical stored payload/scale |
| per-head dot | int8×int8 → int32, K=128 | identical; same operand order is exact |
| RELU | per head, before weight | identical |
| head reduction | `Σ_h w_eff[r,h]*relu(acc_h)`; fp32 FMA within each of 4 head quads, then `mqa_quad_reduce_tf32` across the quads; KV scale after | reproduce the same quad split + TF32 cross-quad MMA; otherwise report max abs/ULP and pass the indexer tolerance gate |
| K scale | **after** the head sum | **after** the head sum (never before RELU) |
| Hadamard | off on MACA int8 | off |
| output | fp32 `[rows, align(max_lc)]`, request-relative, garbage past `lens` | fp32 `[rows, 8n]` block order, `-inf` invalid |
| masking | selection masks `pos >= lens` and `-1` blocks | score kernel writes `-inf` at `b<0`, `pos>=lens`, `pos>=lc` |

**Bitwise target.** If the candidate kernel replicates the int32 dot and the
deployed `mqa_quad_reduce_tf32` tree (fp32 FMA within each of 4 head quads,
TF32 MMA across quads), scores at candidate positions can be bitwise
identical. The int8 `_x2` ReLU (2×) with the 0.5 KV-scale fold is
bit-identical to the plain ReLU (power-of-two), so either spelling is safe.
If the reduction order must change (e.g. `tl.dot` epilogue), the acceptance
drops to: report max abs/ULP per column; the **selected-score multiset** per
row must be identical to the deployed path (the indexer equivalence
contract); position sets may differ only on exact ties. Prior evidence shows
two *deployed* routes differ by max abs ≈ 0.13 purely from TF32 reduction
order (`indexer-score-stream` `docs/gate1.md:61`), so a TF32-order change is
expected noise, not a bug; a pre-RELU K-scale application is a bug (max
abs ≈ 10.6 in the probe).

**Column-convention caveat [P].** On the installed wheel (no `max_seqlen_k`),
`int8_mqa_logits` writes **global flat-KV columns**, while the deployed
consumer reads **request-relative** columns; for requests after the first
(`start > 0`) the deployed full-width selection and a true-position scorer
disagree (`indexer-score-stream` `docs/gate1.md:110-139`, probes
`p2_coherence.log`: `match_glob 4/4`, `match_ref 0/4`). The 128K `long1`
single-request case has `start = 0`, so the two conventions coincide and this
issue does not affect the Gate 1/3 A/B. For safety the candidate path is
guarded to **one request per batch** (or all requests eligible *and* the
column-convention issue resolved by the score-stream owner); any mixed batch
falls back to the deployed path. This task does not fix the column issue.

### 2.4 Candidate kernel shape (for Gate 1)

Per program: one **query row** × one candidate column tile `BN`
(NV `_candidate_matmul` structure, `NV: candidate_scores.py:12-55`), or one
`BM`-row group if the K-tile gather can be shared. Per program:

```
load B[r, n0//8 .. (n0+BN)//8]        # candidate block ids
pos = b*8 + (n%8)                     # gather rows
load k_int8[pos, :]  [BN,128]         # 8 positions/block are 1 KiB contiguous
for h in 0..31:
    q_h = q_int8[r, h, :]             # [128] int8
    acc = tl.dot(q_h[None,:], k.T)    # [1,BN] int32 (M=1) or [32,BN] if heads as M
    acc = relu(acc) * w_eff[r,h]
    sum += acc
score = sum * k_scale[pos]            # fp32
store fp32, -inf invalid
```

NV uses `M = heads` (`tl.dot(q [H,128], k [BN,128].T)` → `[H,BN]`), which is
the natural MMA tile (32 heads = 2×16). The K gather is per row, so the
full-width kernel's cross-row K reuse is lost: each row reads
`16,384 × 128 B = 2.0 MiB` of K, versus the full-width tile reading
`lc × 128 B` once for all rows. This is the dominant Gate 1 risk (see §4.3).

### 2.5 Candidate route under the MetaX rules [R]

The operator is a **fused dense int8 contraction + reduction**: per row, an
int8 dot (M = 32 heads, N = 16,384 candidate columns, K = 128, int32
accumulator) followed by a reduction epilogue (RELU per head, weighted 32-head
sum, post-sum K scale, `-inf` mask). The authoritative routing (rules §3):

1. **GEMM route (primary classification): MCTlassEx → MCTlass Base.**
   - Note the geometry: the contraction is **per query row** with the row's own
     gathered K (a batch of ~1,024 independent `[32,128] × [128,16,384]`
     contractions), not one shared-B dense GEMM. An exact match must cover the
     per-row B (grouped/batched form), the int8 A/B + int32 accumulator, the
     fp32 reduction epilogue, and the -inf mask.
   - MCTlassEx exact-match check **fails**: the shipped `ScaledGEMM` is TNT
     only, outputs bf16, and applies its scales in the GEMM epilogue
     (`[KB]` `wiki/api/mctlass-ex-scaled-gemm.md`); it cannot express
     RELU-per-head, the weighted head sum, or the post-sum K scale.
     MCTlassEx grouped GEMMs do not expose the reduction epilogue either.
   - MCTlass Base has real dense INT8 specializations with
     `ElementAccumulator = int32` and `K % 16 == 0`
     (`[KB]` `wiki/api/mctlass-authoring-guide.md`), but the stock
     `LinearCombinationClamp` epilogue is not this reduction. The KB is SDK
     3.8.2.6 evidence; re-verify the specialization and epilogue surface
     against the deployment's MACA 3.10.0.10 headers before committing. The
     route is viable only if a real INT8 specialization with an epilogue
     capable of the reduction exists, or if authoring that epilogue inside
     MCTlass Base (built with `mxcc`) counts as MCTlass Base. **Coordinator
     question at the Gate 1 kickoff.** If neither holds, rules §3
     "anything else → no candidate" applies and the task records the
     negative; it does not fall back to a forbidden route.
2. **Reduction route: mcTriton.** mcTriton is the allowed route for
   reduction / elementwise / layout. If the coordinator classifies the fused
   op as a Reduction, the fused mcTriton kernel in §2.4 is the candidate.
   A two-kernel split (stock MCTlass GEMM → mcTriton reduce) is **rejected**
   on the 32-head intermediate (2 MiB/row at N=16,384).
3. **Forbidden:** TileLang-MACA/TileOPs, hand-written CUDA-C++, CuTe-DSL,
   `torch.compile`, other vendors' kernel frameworks (rules §3).

**xcore1004 constraints.** The device has no `LDS_TRANS` (xcore1500-only;
`[KB]` `wiki/api/mctlass-layout.md:20`, `wiki/api/mctlass-cute-layer.md:71`).
A `tl.trans` / shared-memory B-transpose that lowers to LDS_TRANS will not
work; load K directly as `[K, BN]` (or use an MCTlass layout whose iterator
does not need the shared-memory transpose). MACA swizzle masks differ from
NVIDIA's: use the SDK's `Maca*` layout/iterator types and verify the exact
swizzle, never copy an NVIDIA mask. The Gate 1 MCTlass proof is the rules
§5.1 five-point check: selected specialization, compile, kernel launch, output
written, independent-reference match (a `can_implement()`/`Status::kSuccess`
is not an output check).

**Gate 1 Step-0 result (2026-12-14, GPU7).** The mcTriton int8 route is
**legal and exact** on xcore1004: `tl.dot` int8 × int8 → int32 was bit-exact
for B loaded `[K,N]` and for `tl.trans(B [N,K])`; the LLIR has the integer
MMA and **no `lds_trans`** (`docs/run_log.md`,
`runs/gate1_step0/probe.json`). The MCTlassEx/Base inventory and the
coordinator's category confirmation remain.

---

## 3. Gate check: `candidate_width * 2 <= lc`

NV gate: `candidate_width > 0 and candidate_width * 2 <= lc`
(`NV: candidate_scores.py:80-90`). MX `candidate_width` is
`blocks.shape[1] * block_size`, with `blocks.shape[1] = width` from
`_publish_prefill_blocks` (`dense_blocks.py:391`).

| `lc` (ratio-1 consumer) | blocks width `n` | candidate width `8n` | `2·8n <= lc` | per-row reduction |
|---:|---:|---:|:---:|---:|
| 8,192 (8K) | 1,024 | 8,192 | no | 1× (fallback) |
| 15,360 (15K) | 1,920 | 15,360 | no | 1× (fallback) |
| 16,384 | 2,048 | 16,384 | no | 1× (fallback) |
| 32,767 | 2,048 | 16,384 | no | fallback |
| **32,768** | 2,048 | 16,384 | **yes (boundary)** | 2× |
| 65,536 | 2,048 | 16,384 | yes | 4× |
| **131,072 (128K r1)** | 2,048 | 16,384 | **yes** | **8×** |
| 1,048,576 (1M context r1, illustrative) | 2,048 | 16,384 | yes | 64× |

`[S]`: the boundary is exactly `lc >= 32,768`; 8K/15,360 are ineligible and
must run the deployed full-width path bit-identically.

**Deployed-checkpoint correction.** The audit dossier's §3 lists ratio-2
(`lc=65,536 → 4×`) and ratio-4 (`lc=32,768 → 2×`) rows. In the served
checkpoint the candidate consume path exists **only on ratio-1 layers
24/28/32/36**; ratio-2 layers 2/8/14 are full-top-k (no published blocks), and
there is no ratio-4 candidate source. Those rows are generic gate arithmetic,
not reachable configurations; do not build a dispatch for them without a
config change. The 128K addressable calls are therefore four ratio-1 consume
calls at `lc = 131,072`, each 8× narrower per row.

**Per-call vs aggregate reduction.** The 8× is per **row** at a tail (all rows
see `lc = 131,072`). A from-scratch causal prefill has row windows
`lc_row = pos+1`, so the full-width work is `Σ lc_row = L²/2`, while the
candidate scores 16,384 columns for every eligible row (including early rows
that see fewer than 16,384 positions); the **aggregate** reduction is therefore
**4.0–4.3×** for any chunk size. Only a tail chunk (prefix-hit suffix, all rows
already at `lc ≈ 131,072`) gets the full 8×. Gate 1 must benchmark both
geometries; Gate 3 must state which one the 128K request exercises.

Chunking model `[E]` (single 128K request, ratio-1, gate per forward,
row-level causal windows):

| prefill chunk size | forwards | eligible forwards | aggregate work reduction |
|---:|---:|---:|---:|
| 8,368 (measured production chunk) | 16 | 13 | **4.19×** |
| 16,384 | 8 | 7 | 4.27× |
| 32,768 | 4 | 4 | 4.00× |
| 65,536 | 2 | 2 | 4.00× |
| 131,072 (one forward) | 1 | 1 | 4.00× |

The per-call reduction ramps from ~1.8× (first eligible 8,368-chunk, windows
25,105–33,472) to ~7.8× (last chunk, windows 125,521–131,072); the aggregate is
their work-weighted mean. Larger chunks are not better than 8,368-token chunks
for the aggregate because the first rows of a large chunk waste candidate
columns.

**Mixed batches.** `blocks.shape[1]` is batch-wide (max `lc`), so one short
request in a 128K batch would be scored on 16,384 columns even if its own `lc`
is smaller. Guard the candidate path to `len(lens_per_request) == 1` (the
`long1` target) or to "every request passes the gate"; otherwise fall back.
Combined with the column-convention caveat (§2.3), the single-request guard is
the safe Gate 2/3 contract.

---

## 4. Exact estimate

### 4.1 Measured anchors [M]

| anchor | value | source |
|---|---|---|
| 2,539-row / 14-req tail step, score GEMM | 8 calls, 4.886 ms (ratio-1 5×733 µs, ratio-2 3×407 µs) | report §12.9 line 1878 |
| consume share of the score total | 4×733 µs = 2.932 ms = **60.0 %** | derived from the same call split + layer roles [S] |
| same step's prefill kernel time | 446.4 ms → consume **0.657 %** | `indexer-score-stream` `docs/gate0_indexer_k.md` trace table |
| 15,360-row extrapolation | score 50–54 ms ≈ 5.6 % of 961 ms prefill | report §12.9 line 1879 |
| audit's current estimate | 2.8 % of 128K prefill (consume = half of 5.6 %) | audit dossier §3 / gap matrix |

The 2.8 % estimate assumes the *share* is context-independent. It is not: the
indexer score is the dominant quadratic term in prefill (rows × visible window),
while sparse attention (top-512), MoE and the dense GEMMs are ~linear in rows.
The trace (§5) measures the true share directly.

### 4.2 128K single-request model [E]

Scaling from the 15,360-row extrapolation to a from-scratch 128K request.
Consistency check on that extrapolation: the measured 2,539-row / `lc≈8,384`
step is 4.886 ms; scaling rows by 15,360/2,539 = 6.05 and window by
15,360/8,384 = 1.83 gives 54.2 ms, reproducing the report's 50–54 ms. That
fixes the extrapolation geometry at **15,360 rows × full 15,360 window**, so:

- ratio-1 call work scales `(131,072²/2) / 15,360² = 36.4×`;
- ratio-2 call work scales `(65,536²/2) / (15,360²/2) = 18.2×` (lc halves);
- the 15,360 score total decomposes as 5 ratio-1 units + 3 half-window units
  (6.5 units for 50–54 ms), so one ratio-1 full-window unit ≈ 7.7–8.3 ms;
- 128K: ratio-1 unit = 8.0 ms × 36.4 = **291 ms**; ratio-2 unit = 73 ms;
- score total = 5×291 + 3×73 = **1.67 s**; consume = 4×291 = **1.16 s**;
- non-score prefill = (961 − 54) ms × (131,072/15,360) = **7.74 s**;
- total prefill ≈ **9.4 s**; consume share **f_consume ≈ 12.4 %**.

At the measured 223.6–298.9 TFLOPS band (`indexer-score-stream`
`docs/gate1.md` §4) the full consume work is 281.6 TFLOP per 128K prefill
(4 layers × 70.4 TFLOP), i.e. **0.94–1.26 s** — consistent with 1.16 s.
Sensitivity: if the 128K score reaches 300 TFLOPS, f_consume ≈ 10.4 %; if the
non-score part scales worse than linearly, f_consume falls; if the 128K slot
is a **prefix-hit tail chunk** (few rows, `lc = 131,072`), the share rises
well above this (the score dominates a small-row TTFT).

### 4.3 The operator is not a free 8×: K traffic [S/E]

Per row the candidate reads `16,384 × 128 B = 2.0 MiB` of K, and each row has
its own block table, so there is **no K reuse across rows** in the candidate
kernel (32 MACs per K byte, one row × 32 heads). The full-width kernel shares
each K tile across `Q` query rows (DeepGEMM query grouping), i.e. `Q × 32`
MACs per K byte. Over a from-scratch 128K prefill:

| quantity | full width | candidate |
|---|---:|---:|
| GEMM work per layer | 70.4 TFLOP | 16.8 TFLOP (4.19× less aggregate) |
| logical K bytes per layer | `(131,072/Q) × 65,536 avg × 128 B` ≈ 1.1 TB / Q; 1.1 GB at Q=1024, 69 GB at Q=16, 275 GB at Q=4 | **222 GB** (105,968 eligible rows × 2.0 MiB) |
| output logits written per layer | 68.7 GB | 7.0 GB (105,968 eligible rows × 64 KiB) |
| arithmetic intensity per K byte | `Q × 32` MACs | **32 MACs** (H=32 only) |

The full-width `Q` is a DeepGEMM/wheel fact that must be read at Gate 1; at
128K its K matrix is 16.8 MB, larger than the 8 MiB L2 (`[KB]`
`wiki/hardware/c500.md`, family-inherited), so the full-width kernel may also
re-read K from HBM per query group. The candidate is memory/L2-bound **unless**
adjacent rows' top-2048 block sets overlap enough for L2 to serve the repeated
K rows; the overlap is data-dependent and must be **measured on production
blocks**. For a tile of `BM` adjacent query rows the union of their candidate
blocks is the working set. NV's structural references (`_candidate_matmul` per
row; `order_candidates` for block locality, `NV: dense_blocks.py:330`) show
the same issue is known on NV.

Consequence: the candidate's 8× (tail) / 4.0–4.3× (from-scratch) **compute**
reduction is an upper bound on `S_operator`; the K traffic can cap it. Gate 1
must report the achieved FLOP/s and a **measured roofline** for the K traffic
(`torch.profiler` per-kernel time; a measured copy bandwidth; the
`external/metax-profile-skill`). MACA exposes **no hardware counters**
(occupancy / memory throughput / stall reasons, rules §8) — do not claim
per-kernel HBM bytes; derive the bound from time and the measured copy
ceiling, and record anything unavailable as "not measured".

e2e model:

```
T_consume_after = T_full × (f_ineligible + f_eligible / S_operator)
Δ_e2e          = f_consume × (1 - f_ineligible - f_eligible/S_operator)
```

with `f_ineligible = 0.037` (the three 8,368-token chunk forwards below the
gate), `f_eligible = 0.963`, and
`S_operator = T_full_call / T_candidate_call` **measured at `lc=131,072`**.
Using `f_consume = 10–12.5 %`:

| S_operator | Δ_e2e (from-scratch 128K) |
|---:|---:|
| 1.5 | 3.2–4.0 % |
| 2 | 4.8–6.0 % |
| 3 | 6.4–8.0 % |
| 4 | 7.2–9.0 % |
| 8 | 8.4–10.5 % (tail only; a from-scratch prefill caps at ~4.3× compute) |

This is an **extrapolation (grade 0.6)**. The audit's 2.8 % is the low end of
the plausible band; the true value is set by the 128K trace (§5) and the Gate 1
operator speedup. **Do not claim any number above until both exist.**

### 4.4 Secondary effects

- **Memory**: candidate logits are `[rows, 16,384]` fp32 (64 MiB per 1,024-row
  tile) vs `[rows, 131,072]` (512 MiB); with the deployed 512 MiB score budget
  (`scoring.py:46`; report lines 703-704 record the deployment change from
  `2 << 30` to `512 << 20`) the candidate path can use 8× larger row tiles, or
  the same tiles with 8× lower peak. This helps the 128K OOM margin but is not
  the primary claim.
- **The publish pass and the three full-top-k passes are unchanged** (they must
  score the full width to find block maxima / full top-k). They remain 40 % of
  the score time at the tail geometry.
- **The selection** (`topk_among_blocks`, 29.0 ms CPU + 13.6 ms GPU at the
  production 8K step) is P1-owned and unchanged; its candidate-ordered variant
  must read 8× fewer score columns, which is a separate P1 win.

---

## 5. 128K trace/counter evidence required (the Gate 0 stop condition)

The audit's instruction stands: replace the 2.8 % estimate with a measured
128K counter/trace before building the kernel. Exact protocol:

### 5.1 Run

- **One request only** (`long1`), prompt as close to 131,072 server tokens as
  possible; record the exact `#new-token` (production 8K requests arrive as
  8,368, +2.1 %, per the policy-12 finding — a 128K request may arrive as
  ~133.9K, still eligible; record, do not assume).
- Single instance, TP8, coordinator-owned window; **never 8×128K** (the score
  workspace, the [rows, packed-KV] allocation and the index pools scale with
  concurrent long requests; the audit forbids it and it would invalidate the
  measurement).
- Service env: the deployed 0.5.22 launch flags + one counter/log switch; no
  other change. Record the live-tree hashes of `scoring.py`,
  `index_logits.py`, `dense_blocks.py`, `candidate_blocks.py`.

### 5.2 Counter (preferred; owned by `indexer_score_stream`)

Mirror the existing `_CAND_TOPK_STATS` pattern (`candidate_blocks.py:438-442`)
with a `_SCORE_TILE_STATS` in `scoring.py` or at the two `score_tiles` call
sites:

- per call: `role` ∈ {publish, consume, full_topk}, `layer_id`,
  `compress_ratio`, `rows`, `lc_max` = `max(lens_per_request)`,
  `blocks_width` = `published.blocks.shape[1]`, `width` = tile width,
  `bytes` = rows×width×4, and `us` (events) or the timestamp;
- per forward: request count, `rows_per_request`, chunk `#new-token`, total
  prefill kernel time;
- `consume` calls must additionally report the per-row `compress_lens` min/max
  (the causal ramp inside the chunk) and `Σ lc_row` (the full-width work);
- env-gated atexit log (`SGLANG_OPT_DSV4_SCORE_STATS_LOG=1`), default off, no
  behavior change. Owner: `indexer_score_stream` (owns `scoring.py`); the two
  call-site role tags should ride with the P1 `dense_blocks.py` edits.

### 5.3 Trace (fallback / cross-check)

- Profiling tools present on the target [R] (rules §8): `torch.profiler`
  (per-kernel device time/count — primary), `mcTracer`
  (`/opt/maca/bin/mcTracer -t api,stream`, Chrome-trace), and
  `mx-smi --show-clock/--show-power-mode/--show-dpm`. `mcProfiler`,
  `mcSanitizer`, `CycleTrace`, `cycle-trace-ng` are **absent**; there are
  **no hardware counters**. Do not write a protocol that depends on them.
- Retained `profile_by_stage` trace of one prefill step; count and µs of
  `int8_mqa_logits`-family kernels; attribute by the deterministic layer order
  `2,8,14` (full-topk), `20` (publish), `24,28,32,36` (consume), or use the
  counter if any layer is skipped.
- Record the logits allocation `[rows, width]` from the trace (the wheel
  allocates the packed-KV width, `[2540, 117504]` = 1.11 GiB at the 8K step,
  report line 1884) and the actual score budget (512 MiB vs 2 GiB) via the
  rows-per-tile.
- The counter is authoritative for `blocks_width`, `lc` and the role split;
  the trace is authoritative for wall/device time. Report event and wall
  latency separately (rules §8).

### 5.4 Acceptance data (must all be present)

1. The four consume calls at 128K have `lc_max >= 32,768` and
   `blocks_width == 2048`; record how many forwards/rows qualify.
2. `Σ rows × lc_row` and `Σ rows × 16,384` for the 128K prefill (the exact
   work ratio), and the consume share of prefill kernel time.
3. If the measured consume share is **< 0.5 %**, stop (project rule: no e2e
   claim); record the negative.
4. The chunk sizes actually used (from `#new-token`/rows per forward) — the
   aggregate reduction is ~4.0–4.3× for a from-scratch prefill (any chunk
   size) and 8× only for a tail chunk/all rows at `lc=131,072`.
5. Whether the batch ever mixes requests (it must not for the candidate path).

---

## 6. Go / no-go

**Conditional GO** to Gate 1, with hard stops:

Go conditions (all source-side, satisfied today):

- the deployed consume pass is a second full-width int8 score pass on four
  ratio-1 layers [S];
- the golden formula and scale/accumulation order are derived [S/P];
- the gate arithmetic is exact: 8K/15,360 ineligible, `lc >= 32,768` eligible
  [S];
- the addressable share scales with context and is modeled at 10–12.5 % of
  128K prefill, above the audit's 2.8 % [E];
- the candidate width (16,384) matches the P1 AOT consume's
  `flat_width <= 16384` guard, so the selection interface is plausible [S];
- a legal candidate route exists under the MetaX rules: GEMM →
  MCTlassEx/Base (exact-match check pending), or Reduction → mcTriton; no
  forbidden route is needed [R].

No-go / stop triggers:

1. the 128K counter cannot be run, or the measured consume share is **< 0.5 %**
   of prefill kernel time;
2. the 128K request is always chunked such that eligible rows are a small
   fraction and the measured `Σ rows×16,384 / Σ rows×lc_row` benefit is
   < 1.5×;
3. no legal candidate route exists under the authoritative rules: MCTlassEx
   has no exact match, MCTlass Base has no real specialization/epilogue for
   the fused per-head RELU+weighted-reduce, and the coordinator classifies the
   operator as "anything else" (rules §3 → no candidate). If it is classified
   as a Reduction, mcTriton must still lower int8 `tl.dot` on xcore1004 without
   LDS_TRANS and without an NVIDIA swizzle; otherwise the same no-candidate
   result;
4. the measured operator speedup `S_operator < 1.5` at `lc = 131,072` with
   production blocks (K-gather/L2 bound) — the rules' standalone promotion
   floor is 1.2×, and this task targets ≥2×;
5. P1 cannot provide a candidate-ordered selection entry (or accept
   `candidate_only=True`) without changing the deployed behavior for
   ineligible shapes.

Explicitly **not claimed**: the 2.8 % figure, any e2e number, bitwise logits,
or that the K-traffic/L2 issue is solved. All are Gate 1/3 deliverables.

---

## 7. M grid / frozen workload rows (shape source for Gate 1)

`config.toml` declares `shape_source_json` / `workloads_json = docs/gap0.md`;
the Gate 1 `bench/workloads.json` is built from these rows. Rows are one
**call** of the consume scorer. `lc_min..lc_max` is the causal ramp of the
chunk's rows; `lc = lc_max` is what the `candidate_width*2 <= lc` gate uses
(the request-level length); the score kernel masks per row.

Production geometry: `H=32`, `D=128`, `topk_blocks=2048`, `block_size=8`,
`candidate_width=16,384`; K payload int8 `[columns,128]` + fp32 scale
`[columns]`; logits fp32. Blocks are the production top-2048-by-block-max
tables (unsorted, `-1` padded past each row's real block count; the newest
block always present; the last block may be partial).

```json
[
  {"id": "tail_lc131k_m1024_b512m", "production": true, "headline": true,
   "function": "consume_score", "geometry": "tail (all rows see 131,072)",
   "rows": 1024, "lc_min": 131072, "lc_max": 131072,
   "reduction": 8.0, "baseline_budget_bytes": 536870912},
  {"id": "tail_lc131k_m4096_b2g", "production": true, "headline": false,
   "function": "consume_score", "geometry": "tail, 2 GiB-budget tile",
   "rows": 4096, "lc_min": 131072, "lc_max": 131072,
   "reduction": 8.0, "baseline_budget_bytes": 2147483648,
   "note": "budget variant: run only if the live trace shows the 2 GiB budget"},
  {"id": "chunk_late_ramp_m1024", "production": true, "headline": true,
   "function": "consume_score", "geometry": "last 8,368-chunk of a 128K prefill",
   "rows": 1024, "lc_min": 122705, "lc_max": 131072,
   "reduction": 7.83, "baseline_budget_bytes": 536870912},
  {"id": "chunk_first_elig_ramp_m1024", "production": true, "headline": true,
   "function": "consume_score", "geometry": "first eligible 8,368-chunk",
   "rows": 1024, "lc_min": 25105, "lc_max": 33472,
   "reduction": 1.79, "baseline_budget_bytes": 536870912},
  {"id": "chunk_aggregate_8k", "production": true, "headline": true,
   "function": "consume_aggregate", "geometry": "16 chunks x 8,368 rows, gate per chunk",
   "rows": 131072, "lc_min": 1, "lc_max": 131072,
   "reduction": 4.19, "baseline_budget_bytes": 536870912,
   "note": "publish/full-topk calls are excluded; this row sums the 4 consume layers"},
  {"id": "boundary_lc32768_m4096", "production": false, "headline": false,
   "function": "consume_score", "geometry": "gate boundary",
   "rows": 4096, "lc_min": 32768, "lc_max": 32768,
   "reduction": 2.0, "baseline_budget_bytes": 536870912},
  {"id": "boundary_below_lc32767", "production": false, "headline": false,
   "function": "consume_score", "geometry": "gate boundary - 1 (must fall back)",
   "rows": 4096, "lc_min": 32767, "lc_max": 32767,
   "reduction": 1.0, "fallback": true},
  {"id": "fallback_lc15360", "production": true, "headline": false,
   "function": "consume_score", "geometry": "15,360-row production extrapolation",
   "rows": 15360, "lc_min": 15360, "lc_max": 15360,
   "reduction": 1.0, "fallback": true},
  {"id": "fallback_8k_tail_lc8384", "production": true, "headline": false,
   "function": "consume_score", "geometry": "8K-c15 tail step (2,539 rows, lc=8,384)",
   "rows": 2539, "lc_min": 8384, "lc_max": 8384,
   "reduction": 1.0, "fallback": true},
  {"id": "edge_m1_lc131k", "production": false, "headline": false,
   "function": "consume_score", "geometry": "single row",
   "rows": 1, "lc_min": 131072, "lc_max": 131072, "reduction": 8.0},
  {"id": "edge_short_rows_lc131k", "production": false, "headline": false,
   "function": "consume_score", "geometry": "ramp with rows seeing 1..131,072",
   "rows": 8368, "lc_min": 1, "lc_max": 131072, "reduction": 8.0},
  {"id": "edge_partial_newest_block", "production": false, "headline": false,
   "function": "consume_score", "geometry": "lc % 8 != 0, newest block partial",
   "rows": 64, "lc_min": 131069, "lc_max": 131069, "reduction": 8.0},
  {"id": "edge_padded_blocks", "production": false, "headline": false,
   "function": "consume_score", "geometry": "rows with < 2048 real blocks, -1 padded",
   "rows": 64, "lc_min": 4096, "lc_max": 131072, "reduction": 1.0,
   "note": "exercises b<0 / pos>=lens / pos>=lc masking; only rows with lc>=32768 take the candidate path"}
]
```

Frozen tolerances (task-local, from `llm_correctness_contract.md` plus the
indexer equivalence contract):

- per-column logits at candidate positions: target bitwise; otherwise
  `max_abs` reported per row and the **selected-score multiset** checked
  exactly (ties may reorder; position sets may differ only on exact ties);
- masking: every invalid candidate column is exactly `-inf`; no NaN;
- fallback rows: candidate path not dispatched; output bit-identical to the
  deployed `int8_mqa_logits` path (poisoned buffers, no stale writes);
- output: fp32 `[rows, 8n]`, contiguous, dtype/device/shape match.

Edge/regression rows also include: `n=0` / `rows=0` (return empty), duplicate
block ids (same behavior as the full-width gather), block ids out of
`[0, ceil(lc/8))`, `lens=0`, `lens < 8`, negative `w_eff`, zero weights,
`k_scale` at the `1e-4` floor, and a q row with all-zero payload.

---

## 8. Corrections to the audit dossier (verified here)

1. **`_prefill_score_budget_bytes` is NV-only.** The dossier's risk bullet
   cites `MX: scoring.py:370-401`; the MX tree has no such function. NV has it
   at `NV: scoring.py:370-374`; MX uses a fixed
   `_DEEP_GEMM_SCORE_BUDGET_BYTES = 512 << 20` (`MX: scoring.py:46`). The
   deployment record (report lines 703-704, 1311) confirms 512 MiB was the
   live 0.5.22 value (a later audit note, report line 1597, suggests keeping
   2 GiB with 512 MiB as a 128K opt-in — the live value must be confirmed from
   the trace). The candidate path does not need a budget change.
2. **Ratio-2 / ratio-4 gate rows are not reachable.** The served checkpoint's
   candidate source is layer 20 (ratio 1); consumers 24/28/32/36 are ratio 1.
   Layers 2/8/14 (ratio 2) are full-top-k; there is no ratio-4 candidate
   source. Only the ratio-1 128K row matters.
3. **"Consume is half of the score path" is 60 %, not 50 %.** The 8 calls
   split 5 ratio-1 (layer 20 publish + 4 consumes) + 3 ratio-2; consume is
   4/5 of the ratio-1 time = 60.0 % of the score total at the tail geometry.
4. **The 8× is per row, not per prefill.** A from-scratch causal prefill has
   `Σ lc_row = L²/2`, so the aggregate is 4.0–4.3×; 8× applies to a tail chunk
   (all rows see 131,072) or a prefix-hit suffix.
5. **The candidate kernel is K-traffic-bound, not a free 8× GEMM win.** Per-row
   candidate gathering loses the full-width kernel's cross-row K reuse; see
   §4.3. The dossier's "candidate view is 8× narrower" is necessary but not
   sufficient for an 8× speedup.
6. **Column convention.** On the installed wheel, `int8_mqa_logits` writes
   global flat-KV columns; single-request 128K (`start=0`) is unaffected, but
   the Guard must exclude mixed batches (§2.3, §3).

---

## 9. Coordination and open questions

- **`indexer_score_stream`** (owns identifier K, `index_score_reduce`, the
  score stream, `scoring.py`): add the `_SCORE_TILE_STATS` counter (§5.2);
  confirm on the wheel that `int8_mqa_logits` is the publish **and** consume
  op, the 512 MiB vs 2 GiB live budget, the `mqa_quad_reduce_tf32` exact
  reduction tree (`mqa_epilogue.hpp:74-105`), and the global-column behavior.
  Do not let this task change the score stream without their sign-off.
- **`prefill_sparse_attn` P1** (owns consume selection, `topk_among_blocks`,
  P0c/P1): expose a candidate-ordered selection entry (or a
  `candidate_only=True` path) using the existing `topk_transform_v1` with
  `page_size=block_size=8`, `page_table=blocks`; their `flat_width <= 16384`
  AOT guard already equals the candidate width. This task does not add or
  modify selection code. Their consume AOT work and this scorer are
  complementary: P1 removes the torch top-k overhead, this removes the score
  work.
- **Coordinator** (actions queued by the coordinator, after the current qk
  Gate 3 arm sequence; no GPU now): (a) a **read-only** DeepGEMM header check
  on deployment container **49477** (MACA 3.10.0.10, mcoplib 0.4.15) for the
  `int8_mqa_logits` epilogue/reduction tree, scale order and live budget;
  (b) one single-request `long1` 128K trace/counter slot. Then one idle C550
  GPU for the Gate 1 operator A/B, then a single-instance service window for
  Gate 3 only if Gate 1 passes.
- **Open questions for the trace**: chunk size per forward at 128K; whether
  the 128K slot is from-scratch or prefix-hit; the live score budget; the
  production block-set overlap (the L2 question); whether a mixed batch can
  appear at 128K.
- **Rules contract (resolved)**: `llm/docs/metax_kernel_optimization_rules.md`
  now exists in this worktree (committed `9d37021`, copied in) and is
  authoritative; the NVIDIA `llm_kernel_optimization_rules.md` is **not** the
  MetaX contract. Remaining routing question for the Gate 1 kickoff: confirm
  the operator category (Dense GEMM vs Reduction vs "anything else") and
  whether an authored MCTlass Base epilogue counts as MCTlass Base. The
  candidate must also respect xcore1004's lack of LDS_TRANS and the MACA
  swizzle-mask semantics (§2.5).
- **Bench assets**: rules §1/§5/§2 name
  `standalone_metax_benchmark_template.py`, `metax_bench_common/` and
  `platforms/metax.py`; they are not in this worktree snapshot. Resolve them
  (committed repo or container) before Gate 1; do not substitute the NVIDIA
  template silently.

