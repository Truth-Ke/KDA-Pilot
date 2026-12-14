# Process log — dsv41_flash__nv_metax_gap_audit_metax

Append-only log: every command, output summary, and decision. CPU-only task:
no GPU, no service start/stop/signal, no remote writes.

## 2026-12-14 — resume session

### Read order (as instructed)

1. `prompt.md` — CPU-only nv_sglang→metax_sglang 0.5.22 gap audit, DSV4.1-Flash
   W4A8, MetaX C550; deliverables `docs/gap_matrix.md`, 2 Gate 0 dossiers,
   `docs/handoff.md`; hard rules: no fabricated evidence, no GPU/service, no
   duplicate candidate, cite file:line.
2. `docs/handover.md` — **does not exist**. The task's resume artifact is
   `docs/handoff.md` (written by the prior session, updated 2026-12-14 00:07).
   Noted; used `docs/handoff.md` instead.
3. `docs/process.md` — **did not exist**; created by this session (this file).
4. `task.yaml` — `mode: cpu_only_source_audit`, `policy.gpu: forbidden`,
   `policy.service: forbidden`, deliverables as above.
5. Dossier/gap material: `docs/gap_matrix.md` (22,087 B),
   `docs/dossier_moe_down_gemm_sum_epilogue.md` (14,625 B),
   `docs/dossier_prefill_consume_candidate_scan.md` (11,641 B),
   `docs/handoff.md` (11,748 B), `.humanize/kernel-agent/draft.md` (19,230 B).
6. `llm/docs/metax_kernel_optimization_rules.md` — MACA rules: mcTriton for
   norm/RoPE/elementwise/reduction/layout; MCTlassEx→Base for GEMM; forbidden:
   TileLang-MACA, hand-written CUDA-C++, CuTe-DSL, torch.compile.

Additional coordinator material read (prompt.md §Read first):

- `/home/tk/work_new/data/nv_to_metax_migration.md` (64 lines) — verified
  migration matrix; its rows must not be repeated as new findings.
- `/home/tk/work_new/data/mcoplib_deep_opt.md` (262 lines) — mcoplib 0.4.15
  entry points; e2e protocol (≥0.5 % + A/A noise band).
- `/home/tk/work_new/data/mcflashinfer_hw_brief.md` (93 lines) — MACA 128-bit
  BSM/cp.async, xcore1004 has no LDS_TRANS, swizzle/mask semantics.
- `/home/tk/work_new/data/special_patterns_brief.md` (168 lines) — swizzle
  D.1–D.3 and mask fill semantics (kFillZero vs kNoFill).
- `/home/tk/work_new/data/dsv41_flash_metax_v0522_report.md` §12.9 (line 1861),
  §12.10 (1906), §12.26 (2926), §12.27 (3044) — measured shares: score GEMM
  4.886 ms @2,539 tok; consume torch top-k 29.0 ms CPU + 13.6 ms GPU;
  INT8 quant 0.98 ms/step = 4.24 % TPOT; P0c AOT publish +2.93 % long1 TTFT.
- `/home/tk/work_new/data/AI-Infra-Auto-Driven-SKILLS/README.md` — evidence
  schema: benchmark rows keep model/commit/GPUs/workload/SLA/commands/raw
  artifacts; profiler reports separate prefill/decode.
- `llm/docs/standalone_llm_benchmark.md`, `llm/docs/llm_correctness_contract.md`
  — binding harness/correctness contracts (not exercised: this task has no
  build/benchmark stage per `config.toml`).

### Prior-session state (resume point)

- Branch `kda/dsv41_flash__nv_metax_gap_audit_metax-20261213-232322-3082255`,
  single commit `9fe831c` ("llm: add CPU-only nv->metax gap audit task").
- `git status`: `docs/` untracked (gap_matrix, 2 dossiers, handoff);
  `../docs/metax_dependencies.md`, `metax_env_snapshot.md`,
  `metax_kernel_optimization_rules.md` untracked (outside this task dir,
  created by the prior session; leave untouched).
- `.humanize/kernel-agent/draft.md` exists; no `refined-plan.md` yet.

### Decision

- Treat the prior session's CPU-only conclusions as the Gate 0 baseline to be
  re-verified and refined by this RLCR run, not re-derived from scratch.
- `docs/process.md` and `docs/run_log.md`-style logging begins here.

## 2026-12-14 — RLCR resume session

### Gen-plan invocation (humanize:gen-plan)

Command (Skill tool `humanize:gen-plan`):

```text
--input .humanize/kernel-agent/draft.md --output .humanize/kernel-agent/refined-plan.md --direct
```

- Merged config (`load_merged_config`, PROJECT_ROOT = worktree root):
  `codex_model=deepseek-v41-flash-1017`, `codex_effort=max`,
  `gen_plan_mode=discussion` (overridden by CLI `--direct`),
  `alternative_plan_language=""` → no translated variant.
- IO validation: exit 0, `VALIDATION_SUCCESS`, 269-line input,
  template = `prompt-template/plan/gen-plan-template.md`.
- Draft relevance check launched (haiku agent) before Phase 3.

### Verification of prior state (fresh reads this session)

- `git status --short`: `?? ../docs/metax_dependencies.md`,
  `?? ../docs/metax_env_snapshot.md`,
  `?? ../docs/metax_kernel_optimization_rules.md`, `?? docs/`;
  HEAD `9fe831c` == review-base branch tip; task branch checked out.
- `docs/handover.md` absent; `docs/handoff.md` is the resume artifact.
- `docs/` (gap_matrix.md, 2 dossiers, handoff.md, process.md) untracked;
  `.humanize/kernel-agent/refined-plan.md` not yet present.
- Re-read the rules doc: candidate routes mcTriton (non-GEMM) /
  MCTlassEx→MCTlass Base (GEMM); hand-written CUDA-C++ and TileLang forbidden;
  baseline = deployed MetaX call chain; no fabricated evidence; wall/event
  latency reported separately; no NCU on MACA.

### Gen-plan execution log

- Phase 2 relevance check: agent returned `RELEVANT: ...` — draft source
  prompt is verbatim this task's prompt.md; the deliverable set matches
  task.yaml after the documented ownership reconciliation: one Gate-0
  dossier for the sole unowned non-trivial gap (GAP-MOE-01), plus the
  GAP-IDX-01 dossier retained as an OWNED-direction reference; GAP-MOE-02 is
  no-action (<0.05%), so a second unowned dossier is not warranted (see
  `docs/handoff.md` "Dossier coverage").
- Phase 2 file creation: copied `gen-plan-template.md` + appended the 269-line
  draft → `.humanize/kernel-agent/refined-plan.md` (394 lines, template
  placeholders pending).
- Phase 3: `ask-codex.sh --codex-timeout 1500` launched with structured
  prompt `.humanize/kernel-agent/codex-first-pass-prompt.txt`
  (repo context + draft + required CORE_RISKS/MISSING_REQUIREMENTS/
  TECHNICAL_GAPS/ALTERNATIVE_DIRECTIONS/QUESTIONS_FOR_USER/CANDIDATE_CRITERIA
  format). Output → `codex-first-pass-output.md`, stderr →
  `codex-first-pass-stderr.log` (background).
- Fallback if the Codex endpoint rejects the structured call (HTTP 400):
  record the restriction in the run notes and continue with plain-text/Claude
  analysis (per coordinator instruction); no plan is blocked on Codex.
- Phase 3 result: `ask-codex.sh` exited 1 after ~2 s. Endpoint error:
  `{"error":{"message":"Custom tools with a grammar format are not supported;
  only free-form text custom tools are accepted. (parameter=tools)",
  "type":"BadRequestError","param":"tools","code":400}}`. The wrapper also
  rejected `deepseek-v41-flash-1017` (not a gpt-/o model) and `max` effort,
  falling back to `gpt-5.5:high` before the 400. Output is empty (0 B).
  Recorded in `.humanize/kernel-agent/codex-unavailable-note.md`; planning
  continued Claude-only (reduced cross-review confidence disclosed).
- Phase 2–8 grounding (read-only checks in this session):
  - NV HEAD `03f956ea` (2026-12-09); MX HEAD `a5817cbe` (2026-12-10) with
    11 staged KDA files (`git diff --cached --stat`) and three `MM` files
    (other sessions' in-flight edits: `candidate_blocks.py`, `environ.py`,
    `dense_blocks.py`) — recorded, not touched.
  - GAP-MOE-01 symbols verified: NV `FUSE_SUM_ALL_REDUCE` at
    `fused_moe_triton_kernels.py:372`, epilogue `:715-721`, launcher `:1127`;
    MX flag `fused_moe.py:698`, `moe_sum_reduce` `:1217/:1248`,
    `mctlass_output_supported` `fused_moe_triton_kernels.py:857`,
    `use_int4_w4a8` `:833/:921/:1022`.
  - GAP-IDX-01 symbols verified: NV `candidate_scores.py:12/59/80/84/93`,
    int8 consume `dense_blocks.py:493/520`; MX `dense_blocks.py:301/400/445/454/468`,
    `scoring.py:301`, `index_logits.py:72/121`.
  - Sibling owner folders exist for all eight tasks; follow-up worktree
    `dsv41_flash__moe_down_gemm_epilogue_metax` has `gap0.md`,
    `vendor_request_moe_down_gemm_epilogue.md`, `plan_gate1_gate3.md`,
    `handoff.md`, `status_resume_20261214.md`.
  - MetaX-KernelWiki present at `external/MetaX-KernelWiki`, commit `738a126`;
    strict query smoke test (`rmsnorm`, c550, bf16) returned 1 page.
- Gen-plan output: `.humanize/kernel-agent/refined-plan.md` written
  (584 lines: structured plan + preserved 269-line draft). Self-check:
  `grep` for template placeholders returns nothing; sections AC-1..AC-9,
  Path Boundaries, Feasibility, Milestones M1–M5, Task Breakdown T1–T12,
  Deliberation (`partially_converged`), Pending User Decisions (none blocking),
  Implementation Notes. 12 tasks all tagged `coding` (Codex unavailable).
- Language: structured plan and draft are English; no mixed-language
  unification question needed. `alternative_plan_language=""` → no `_zh`
  variant. `--direct` → no auto-start (RLCR started manually next).

### RLCR start (2026-12-14)

- Baseline commit before the loop: `ad78051` "llm: gap audit resume baseline
  (Gap-0 docs + MetaX reference material)" — commits the prior session's 5
  docs deliverables + 3 worktree-local MetaX reference files so the loop
  starts from a clean worktree. `.humanize/` stays gitignored/untracked.
- First attempt used the coordinator-provided command verbatim:
  `--codex-model deepseek-v41-flash-1017:max --codex-timeout 5400 --max 12
  --base-branch kda-base/... --yolo`. Setup exited 1:
  `Error: Invalid codex effort: max` (humanize 1.16.0 allows only
  xhigh/high/medium/low). The merged-config warnings for
  `codex_model=deepseek-v41-flash-1017` and `codex_effort=max` are the same
  client-side preset validator; they do not indicate endpoint failure.
- Adaptation (recorded): rerun with the highest legal effort `xhigh`; keep
  the requested model name on the CLI preset, which bypasses the config
  prefix heuristic. No plan/task content changes.

### Round 0 (RLCR) — provenance freeze + claim re-verification

- Loop: `.humanize/rlcr/2026-12-14_15-40-59`; plan copied to `plan.md`;
  round contract objective = AC-1 (provenance) + AC-2 (both-side evidence
  re-verification). Scope stays CPU-only, task-local `docs/` writes only.
- BitLesson: `.humanize/bitlesson.md` has no entries; selector returned
  `NONE` for T1–T4 (recorded in the round summary).
- T1: wrote `docs/collect_provenance.sh` (read-only) and generated
  `docs/evidence_index.md` (139 lines). Contents: NV `03f956ea`, MX
  `a5817cbe`, the 11-file staged `git diff --cached --stat`, the MX
  `git status --short` (3 `MM` files: `candidate_blocks.py`, `environ.py`,
  `dense_blocks.py`), sha256+bytes for 32 NV + 28 MX + 1 mcoplib cited files
  (0 missing), MetaX-KernelWiki `738a126` + the strict `rmsnorm` smoke page,
  and the reproduction commands. A second run reproduced every hash row
  identically after excluding the timestamp line.
- T2–T4: wrote `docs/verify_claims.sh` (read-only, 86 checks over the NV/MX/
  mcoplib symbols cited in `docs/gap_matrix.md` and both dossiers) and
  generated `docs/verification_log.md`.
  - First run: 3 FAILs. Two were checker-pattern errors, not audit errors:
    the MX wo_a guard at `deepseek_v4.py:1350` uses `self.` prefixes, and the
    NV tied-max fix uses `vals == top1` while MX uses `vals >= top1`.
  - One real drift: the GAP-IDX-01 dossier cited
    `_prefill_score_budget_bytes` at `scoring.py:370-401`; that symbol does
    not exist in the pinned MX working tree. The actual budget is
    `_DEEP_GEMM_SCORE_BUDGET_BYTES` (`scoring.py:46`, passed as `budget_bytes`
    at `:314`; TODO for a per-forward budget at `:44-45`). The dossier §6
    citation was corrected and the drift recorded in
    `docs/verification_log.md` §"Drift and reconciliation".
  - Second run: 86 checks, 0 failures. Observed lines match the cited ranges
    for all GAP-MOE-01 and GAP-IDX-01 symbols (e.g. NV `372/697/721/1127/
    1321`, MX `165/698/1217/857/1022`, mcoplib `:72`).
- `docs/gap_matrix.md` §0 gained a reproducibility paragraph pointing at the
  evidence index and verification log and stating the shared-tree caveat.
- No GPU, no service action, no remote write, no write to the NV/MX trees.
- Round 0 conclusion: AC-1 and AC-2 pass on the evidence above; the remaining
  ACs (ownership cross-check, dossier state, ranking consistency, handoff,
  process/evidence closure, no-op integrity) are deferred to later rounds by
  the round contract.

### Round 1 (RLCR) — review closure (G1–G9 / B1–B3)

- Codex Round-0 review verdict: ADVANCED but INCOMPLETE. Findings: G1 (unhashed
  cited files), G2 (GAP-SCHED-01 one-sided), G3 (partial/false-positive
  verification), G4 (ownership evidence missing), G5 (HYG-01 priority),
  G6/G9 (NV drift, process closure), G7 (mctlassEx hashes/label), G8
  (handoff "or" choices); B1–B3. The round-1 contract targets all ACs; no
  deferral.
- **NV tree drift (correction to the Round-0 statement):** the Round-0 hash
  reproducibility held at the 15:43 +0800 state. The shared NV tree was then
  externally fast-forwarded to `900b5d7b0` at `2026-12-14 15:46:13 +0800`
  (`git reflog`: `900b5d7b0 HEAD@{2026-12-14 15:46:13 +0800}: pull:
  Fast-forward`). Re-running the old script after that pull drifts 9/61
  working-tree hashes. This task made no NV write.
- **Re-pin:** `docs/collect_provenance.sh` now resolves
  `NV_PIN=$(git rev-parse 03f956ea)` and hashes/greps NV content with
  `git show 03f956ea:<path>`; it fails if the MX HEAD is not `a5817cbe`.
  Regenerated `docs/evidence_index.md`: 54 NV + 48 MX + 1 mcoplib = 103 hash
  rows, 0 MISSING, exact per-row command, current NV HEAD/reflog recorded, and
  a `--check` mode (`PROVENANCE_CHECK_OK`).
- **Verification harness v2:** `docs/verify_claims.sh` re-checks 165 claims
  (0 failures) against the pinned NV commit and the MX working tree; every
  check names an exact symbol/import/call (no catch-all `def` patterns), and
  the log records the command, observed line, and verdict per row. Coverage
  now includes GAP-MOE-01 dossier claims, GAP-IDX-01 dossier ranges, §3 prior
  evidence (9 `kda-tasks` artifacts + verdict lines), §4 checked-equivalent
  rows (8 `diff -q` SAME + symbols), GAP-SCHED-01 both-side scheduler files,
  and the OWNED directions' both sides.
- **Coverage gate:** `docs/check_citation_coverage.py` extracts every
  `NV:`/`MX:` source citation from the matrix/handoff/dossiers and matches it
  to a verification row by tree+basename: 69 cited keys, 69 covered,
  `CITATION_COVERAGE_OK`. Pathless `NV: ...:line` citations were expanded to
  full paths; the compressor_v2 path was corrected to
  `srt/layers/attention/dsv4/compressor_v2.py` (+ the `compress_v2.cuh`
  header).
- **Ownership:** `docs/ownership_map.md` records each of the eight owners'
  sibling folder path and a verbatim quoted line; matrix §2 and handoff §1
  carry the compact list and the `indexer_score_stream` vs GAP-IDX-01
  coordination note.
- **GAP-MOE-01 provenance:** dossier §0.1 and handoff §0 list the four
  mctlassEx artifacts with the recorded 8–10-hex prefixes, sizes, and
  `gap0.md` source lines, plus the explicit sentence "This audit run did not
  re-probe the deployment or the mctlassEx surface; these are prior evidence
  from the 49477 follow-up". State remains RE-OPENED / vendor-pending /
  conditional NO-GO; AR stays C7.
- **GAP-IDX-01:** dossier §8 adds the AC-5 checklist with line references; no
  substantive rewrite and no measured/e2e claim for the 2.8 % extrapolation.
- **Ranking:** `docs/rank_recompute.md` shows every row's arithmetic;
  GAP-HYG-01's unexplained `≈0.01` is replaced by `0 (no steady share)`; §1
  is stated as six rows (2 kernel gaps + 4 hygiene/observation rows).
- **Handoff closure:** §1 gains a `type` column and one definitive
  owner/action per row (GAP-MOE-02 no-action with a 0.1 % trace trigger;
  HYG-01a → `indexer_mask_topk`, HYG-01b → `prefill_sparse_attn`; GAP-SCHED-01
  observe with a 0.5 % non-overlapped-sync trigger); no "or" choices remain.
- **Process/no-op:** `docs/noop_integrity.md` records the NV/MX before/after
  status, the external NV pull, the negative
  `ssh|mx-smi|systemctl|docker|curl|rsync` scan (`NO_MATCHES`), and the
  task-worktree status (docs-only). Tracked round notes:
  `docs/rlcr_round0_notes.md` (the loop hook forbids a second `*-summary.md`
  outside `.humanize/`).
- **Round-1 conclusion:** AC-1…AC-9 each have a passing, committed check; no
  item is deferred. The audit remains CPU-only with no GPU/service/remote
  writes.

### Round 1 final gates (2026-12-14)

- `collect_provenance.sh` twice → identical rows excluding the timestamp;
  `--check` → `PROVENANCE_CHECK_OK`; 106 rows (55 NV pinned + 50 MX + 1
  mcoplib), 0 MISSING.
- `verify_claims.sh` → 165 checks, 0 failures.
- `check_citation_coverage.py` → 69/69 cited keys covered, 69/69 hashed,
  `CITATION_COVERAGE_OK`.
- Revisions: NV pin `03f956ead`, MX `a5817cbe`, wiki `738a126`; eight §4
  identical files 8/8 `diff -q` SAME; rank deltas ≤ 0.004.
- `git status --short`: only `docs/`; `.humanize/` gitignored. No GPU,
  service, remote write, or benchmark was performed.

### Round 1 review correction (2026-12-14, append-only)

- **Manifest count correction.** The committed manifest was 104 rows because
  `NV_FILES` listed `moe_fused_gate.py` twice. The duplicate was removed; the
  manifest is now exactly **103 rows = 53 NV + 49 MX + 1 mcoplib**, 103 unique,
  0 MISSING. Earlier "103 = 54+48+1" and "106 = 55+50+1" lines were grep
  counts that included the two §1 tree-revision rows; they are superseded by
  this entry.
- **MX live-tree drift (external).** The audit snapshot is
  `c6d3d9efa888f358f3c19e9bfd57dfdf04b556da` (parent
  `a5817cbea75f11e59446c912f2d70145ad81a9af`), created at
  `2026-12-14 16:20:14 +0800`. The external session then checked out
  `release/v1.0.0-local` at `6cbf08f72` at 16:20:20 and started a cherry-pick
  with seven unmerged paths; the live branch later advanced to `15ec9fce0`
  with a clean status. This task made no MX write.
- **Gate failure and fix.** The committed gates failed with
  `ERROR: MX HEAD is 6cbf08f72, expected a5817cbe` because they read the live
  working tree. Both scripts now read MX with
  `git show c6d3d9efa:<path>`, assert `c6d3d9efa^ == a5817cbea`, and treat the
  live HEAD/branch/status as an external observation only. All 49 MX manifest
  hashes equal the values recorded from the audited working tree.
- **Fail-closed fix.** `verify_claims.sh` now exits 1 when `Failures > 0` and
  has a static guard against catch-all patterns; `collect_provenance.sh`
  returns nonzero when the manifest contains `MISSING` and `--check` rejects
  MISSING explicitly.
- **Command provenance fix.** `ckrange` and `ckcount` command columns now
  include `git show <full-sha>:<path>` (or `cat <path>` for mcoplib), and the
  stray `grep ... - <file>` stdin operand was removed.
- **Recursive absence proof.** One new recursive `git grep` row
  (`index_score_reduce|fused_head_scores` over the MX snapshot) brings the
  check count to 166; matrix §2 cites it and scopes the no-equivalent result
  to `c6d3d9efa` (the newer `release/v1.0.0-local` contains an equivalent).
- **Actual exit codes after the fix:** `collect_provenance.sh --check` → 0
  (`PROVENANCE_CHECK_OK`); `verify_claims.sh` → 0 (166 checks, 0 failures);
  `check_citation_coverage.py` → 0 (69/69 + 69/69);
  `check_handoff_table.py` → 0 (14 rows, 5 columns). Negative tests are
  recorded in the Round-2 summary.

### Round 2 final gates (2026-12-14)

- Duplicate NV manifest row removed: manifest is 103 rows = 53 NV + 49 MX +
  1 mcoplib, 103 unique, 0 MISSING.
- MX evidence re-pinned to snapshot
  `c6d3d9efa888f358f3c19e9bfd57dfdf04b556da` (parent `a5817cbea...`);
  49/49 MX files exist at the snapshot; live tree `15ec9fce0` on
  `release/v1.0.0-local` is an external observation only.
- Positive gates (actual exits): `collect_provenance.sh` twice identical
  (excluding timestamp), `--check` exit 0 (`PROVENANCE_CHECK_OK`);
  `verify_claims.sh` exit 0 (166 checks, 0 failures);
  `check_citation_coverage.py` exit 0 (69/69 covered, 69/69 hashed);
  `check_handoff_table.py` exit 0 (14 rows, 5 columns).
- Negative gates (temp copies, shared trees untouched): mutated hash →
  `PROVENANCE_CHECK_FAILED`, exit 1; mutated verification pattern → 1 FAIL
  row, exit 1.
- No GPU, service action, remote write, or benchmark.

### Round 2 review correction (2026-12-14, append-only)

- **Pre-fix `--check` MISSING behavior (reproduced):** with a temp copy and one
  MX path renamed, `--check` exited 1 with empty stdout and stderr, because
  `emit_manifest` returns 1 under `set -e` before the explicit branch. The
  earlier claim that “`--check` rejects MISSING explicitly” was false.
- **Fix:** `emit_manifest > "$tmp_new" 2>/dev/null || true`, then
  `grep -q 'MISSING'` and `PROVENANCE_CHECK_FAILED: manifest contains MISSING
  rows`. Post-fix temp-copy test: exit 1, stderr exactly that message.
- **Restored AC-1 audit-time blocks:** `docs/evidence_index.md` §2 now carries
  the verbatim 11-file staged stat (`11 files changed, 472 insertions(+),
  38 deletions(-)`) and §3 the M/MM/?? status (three `MM` files, two `??`
  modules), both labeled as recorded observations from `fbb4041`; §2b/§3b
  keep the snapshot delta and live status as external, not gated.
- **Corrected MX hashing text:** §4 says MX hashes are immutable-snapshot
  content; §6 documents
  `git -C /home/tk/work_new/metax_sglang show c6d3d9efa888f358f3c19e9bfd57dfdf04b556da:<path> | sha256sum`,
  which reproduces the recorded `candidate_blocks.py` hash
  `d96e5cda973cac22a90f4de3a827895d3b5a332c2234bc1330d441168e91c7af`.
  `verify_claims.sh` header now says the same.
- **Matrix §2 repaired:** the scope note moved below the `comm_overlap` row;
  the escaped `\|` inside the recursive-grep quote is restored;
  `docs/check_matrix_section2.py` → `MATRIX_SECTION2_OK (8 rows, 5 columns)`,
  exit 0.
- **Tracked Round-2 notes:** `docs/rlcr_round2_notes.md` added; the Round-1
  pointer no longer says “if present”.
- **Final exits (Round 3):** `collect_provenance.sh` twice identical
  (excluding timestamp); `--check` exit 0 (`PROVENANCE_CHECK_OK`);
  `verify_claims.sh` exit 0 (166/0); `check_citation_coverage.py` exit 0
  (69/69 + 69/69); `check_handoff_table.py` exit 0 (14x5);
  `check_matrix_section2.py` exit 0 (8x5).
- **Negative exits:** mutated hash → exit 1 with
  `PROVENANCE_CHECK_FAILED: recorded manifest differs from current content`;
  MISSING path → exit 1 with `PROVENANCE_CHECK_FAILED: manifest contains
  MISSING rows`; mutated pattern → exit 1 with 1 FAIL row.
- No GPU, service action, remote write, or benchmark.

### Round 3 finalization (2026-12-14, append-only)

This subsection records the exact negative-test procedures so the
`Failures`/stderr/exit claims are reproducible. All tests use temp copies; the
shared NV/MX trees were not modified.

1. **MISSING path.** Temp dir `d=$(mktemp -d)`; `mkdir -p "$d/docs"`; copy
   `docs/collect_provenance.sh` and `docs/evidence_index.md` into
   `"$d/docs/"`; `sed -i "s|^TASK_DIR=.*|TASK_DIR=$d|"
   "$d/docs/collect_provenance.sh"`; rename one MX path with
   `sed -i 's|python/sglang/kernels/ops/attention/dsv4/index_logits.py|python/sglang/kernels/ops/attention/dsv4/NONEXISTENT_index_logits.py|'
   "$d/docs/collect_provenance.sh"`; run
   `bash "$d/docs/collect_provenance.sh" --check`.
   Observed: `EXIT=1`; stderr
   `PROVENANCE_CHECK_FAILED: manifest contains MISSING rows`.
2. **Mutated hash.** Temp dir as above; `sed -i "s|^TASK_DIR=.*|TASK_DIR=$d|"`
   on the script; replace the recorded `candidate_blocks.py` snapshot hash
   `d96e5cda973cac22a90f4de3a827895d3b5a332c2234bc1330d441168e91c7af` with 64
   zeros in `"$d/docs/evidence_index.md"`; run `--check`.
   Observed: `EXIT=1`; stderr
   `PROVENANCE_CHECK_FAILED: recorded manifest differs from current content`.
3. **Mutated pattern.** Temp dir; copy `docs/verify_claims.sh` into
   `"$d/docs/"`; `sed -i 's/FUSE_SUM_ALL_REDUCE: tl.constexpr/FUSE_SUM_ALL_REDUCE: tl.constexpr_XYZ/'
   "$d/docs/verify_claims.sh"` (the unique pattern in check #1); run
   `bash "$d/docs/verify_claims.sh" > "$d/out.md" 2>&1`.
   Observed: `EXIT=1`; `grep -n 'Failures' "$d/out.md"` →
   `193:- Failures: 1`.

Positive gates rerun in this finalization:

- `collect_provenance.sh` twice → identical excluding `Recorded at (UTC)`.
- `collect_provenance.sh --check` → `PROVENANCE_CHECK_OK`, exit 0.
- `verify_claims.sh` → `Checks run: 166`, `Failures: 0`, exit 0.
- `check_citation_coverage.py` → 69/69 covered, 69/69 hashed,
  `CITATION_COVERAGE_OK`, exit 0.
- `check_handoff_table.py` → `HANDOFF_TABLE_OK (14 rows, 5 columns)`, exit 0.
- `check_matrix_section2.py` → `MATRIX_SECTION2_OK (8 rows, 5 columns)`,
  exit 0.
- Queued fix: the evidence-index §3 heading again says "other sessions'
  in-flight edits included" (generator updated and index regenerated).
- No GPU, service action, remote write, or benchmark.

### Round 5 (review phase) — P3 citation fix and C500 read-only check (2026-12-14)

- **Codex review finding [P3]:** `docs/gap_matrix.md` §4 cited
  `NV: .../online_c128_mtp.py:1-116` and `MX: .../online_c128_mtp.py:1-320`.
  Verified with
  `git -C /home/tk/work_new/data/nv_sglang show 03f956ea:python/sglang/kernels/ops/attention/dsv4/online_c128_mtp.py | awk 'END{print NR}'`
  → `115` and
  `git -C /home/tk/work_new/metax_sglang show c6d3d9efa:python/sglang/kernels/ops/attention/dsv4/online_c128_mtp.py | awk 'END{print NR}'`
  → `319`. Trimmed to `1-115` / `1-319`; no other citation changed.
- **Coordinator-opened C500 host (read-only only):** `10.201.6.8` /
  `kezengxiang_sglang` (8×C500). Per `task.yaml` (`gpu: forbidden`, read-only
  ssh, no rsync of task dirs) and the access note, only a read-only identity
  probe was performed: `hostname` and CPU-side version prints. Observed
  sglang `0.5.19+512ddff883.maca3.10.1.13`, torch
  `2.10.0+metax3.10.1.3`, mcoplib `0.4.13` (`Build_Maca_Version 3.9.0.31`);
  `/root/metax_sglang` absent. Labeled **C500 / NON-DEPLOY**; no GPU, no
  staging, no remote write, and no audit verdict was changed by this probe.
- No service action, benchmark, or GPU execution.

### C500 probe environment reconciliation (2026-12-14, append-only)

The 10.201.6.8 probe records identifiers from two different layers; they are
not conflicting environment claims:

- SGLang wheel build tag: `0.5.19+512ddff883.maca3.10.1.13` (the `maca3.10.1.13`
  suffix is the wheel's build tag).
- Host MACA SDK: `3.10.1.11` (per the coordinator access note and the earlier
  non-deployment probe recorded in `docs/gap_matrix.md:101-102` and
  `docs/dossier_moe_down_gemm_sum_epilogue.md:11`).
- `mcoplib 0.4.13` reports its own `Build_Maca_Version = 3.9.0.31`.

The host remains **C500 / NON-DEPLOY**; no audit verdict uses it.

### Round 6 review fixes (2026-12-14, append-only)

- **P2 no-op attestation:** `docs/noop_integrity.md` §3 now records the actual
  scan output (two prose hits) and discloses the single coordinator-approved
  read-only SSH identity probe of 10.201.6.8; no GPU/service/write/rsync
  command was executed.
- **P2 full-path coverage:** `docs/check_citation_coverage.py` now resolves
  every citation to an exact tree-relative path (full path or unique
  `.../` suffix) and keys coverage/hashes by `(tree, full_path)`. Result:
  70 exact paths, 70 covered, 70 hashed, `CITATION_COVERAGE_OK`, exit 0.
  `docs/gap_matrix.md` §0 now states 70/70 exact paths.
- **P3 environment wording:** appended the C500 probe reconciliation
  (SGLang wheel build tag `maca3.10.1.13`; host MACA SDK `3.10.1.11`;
  mcoplib `0.4.13` `Build_Maca_Version 3.9.0.31`).
- **P3 metadata citation:** matrix §4 now cites the three exact entry lines
  (`NV: ...:29,299,534`; `MX: ...:27,289,469`), and the verification checks
  use `^class ExpandPrefillCausally:` (observed at 29 and 27; no
  `...Result` prefix match).
- **P3 int8 range:** matrix §2/§4 now cite
  `int8_kernel.py:64-106` (the `per_token_quant_int8` body; no leak into
  `_per_token_group_int8` at 112).
- **P3 handoff checker:** `docs/check_handoff_table.py` now splits cells
  escape-aware, checks the exact five header names, requires non-empty
  column 5, and cross-references every `gap_matrix.md` §1 gap ID. Result:
  `HANDOFF_TABLE_OK (14 rows, 5 columns)`, exit 0.
- **P3 script portability:** `collect_provenance.sh` and
  `verify_claims.sh` take `NV_ROOT`/`MX_ROOT`/`MCOPLIB_ROOT`/`TASK_DIR`/
  `WIKI` from the environment with defaults; `TASK_DIR` defaults to the
  script's parent; scratch uses `mktemp` (no `/tmp/ck_content.$$`).
  `--check` remains `PROVENANCE_CHECK_OK`.
- **Gates after the fixes:** `--check` exit 0; `verify_claims.sh` exit 0
  (166 checks, 0 failures); coverage 70/70 + 70/70; handoff 14x5; matrix
  8x5. Negative tests: MISSING exit 1 with
  `PROVENANCE_CHECK_FAILED: manifest contains MISSING rows`; mutated hash
  exit 1 with `PROVENANCE_CHECK_FAILED: recorded manifest differs from
  current content`; mutated pattern exit 1 with `Failures: 1`.
- No GPU, service action, remote write, or benchmark.

### Round 7 review reconciliation (2026-12-14, append-only)

Five review findings; all blocking items addressed in this round.

- **P1 — GAP-IDX-01 is OWNED by `prefill_sparse_attn` (P1 consume), not a
  new task.** `prompt.md:24-29` names `prefill_sparse_attn (P0c + P1
  consume)`; the report §12.9 Phase-2 table (line 1555) assigns prefill
  consume/publish top-k to `kda-idxscores` → `prefill-sparse-attn-c550`
  Phase 2. The consume-pass score contraction is inside P1 consume, so the
  audit removed GAP-IDX-01 from matrix §1 (renumbered the five remaining
  rows), marked it OWNED in matrix §2, `handoff.md` §1, `ownership_map.md`,
  `rank_recompute.md` (prior 0.34 kept only as a reference), and the IDX
  dossier status. The dossier is now a Gate-0 reference for that owner; the
  proposed new task `dsv41_flash__indexer_consume_candidate_scan_metax` is
  withdrawn. A coordinator split, if wanted, is an explicit split to the
  owner's scope, not a competing audit task.
- **P2 — MoE dossier fp32/bf16.** Re-read the pinned NV source:
  `tl.atomic_add` writes `accumulator` (fp32 registers) into `C`, and
  `NV: srt/layers/moe/moe_runner/triton_utils/fused_moe.py:660` allocates
  `out_hidden_states = torch.empty_like(hidden_states)` (bf16). Dossier §3
  now states each per-expert contribution is rounded to bf16; §6 keeps the
  fp32-per-token / one-bf16-cast design as a deliberate divergence. Added
  verification check #167 (appended after §3 so existing check numbers stay
  stable; 167 checks total).
- **P2 — MetaX reference docs.** `platforms/`, `platforms/metax.py`,
  `platforms/NOTICE.md`, `llm/docs/metax_bench_common/`,
  `standalone_metax_benchmark_template.py`, and
  `external/metax-profile-skill/` are absent at HEAD/base (only
  `external/MetaX-KernelWiki` exists). `llm/docs/metax_dependencies.md`,
  `llm/docs/metax_kernel_optimization_rules.md`, and the related
  `llm/docs/metax_env_snapshot.md` sections now mark them optional/base-ref
  artifacts; the dependency verify loop skips absent directories.
- **P3 — static guard.** Removed the `g="__global__""|plan"` fixed-string
  alternation branch (it could not match an alternation-based catch-all)
  and narrowed the closing claim to the enforced `def `/`class ` checks.
- **P3 — kda-tasks root.** Added
  `KDA_TASKS_ROOT=${KDA_TASKS_ROOT:-/home/tk/work_new/data/kda-tasks}` and
  converted the nine §3 `ckfile` rows to use it.
- **Regenerated evidence:** `docs/evidence_index.md` (104 manifest rows:
  54 NV + 49 MX + 1 mcoplib; manifest table only, not the §1 tree rows) and
  `docs/verification_log.md` (167 checks).
  Gates: `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71 covered + 71/71
  hashed; handoff 14x5; matrix 8x5. Negative tests re-run in temp copies:
  MISSING exit 1 with `PROVENANCE_CHECK_FAILED: manifest contains MISSING
  rows`; mutated hash exit 1 with `PROVENANCE_CHECK_FAILED: recorded
  manifest differs from current content`; mutated pattern exit 1 with
  `Failures: 1`.
- No GPU, service action, remote write, or benchmark.

### Round 8 review reconciliation (2026-12-14, append-only)

Two P3 review findings; both fixed.

- **P3 — manifest row count.** The final-round records counted 106 (55 NV +
  50 MX + 1 mcoplib) because `grep -c '^| NV |'` / `'^| MX |'` also matched
  the §1 tree-revision rows. The manifest table itself has **104 rows = 54 NV
  + 49 MX + 1 mcoplib**, matching the `NV_FILES`/`MX_FILES` arrays. Corrected
  `docs/rlcr_round7_notes.md` and the Round-7 block above; the historical
  Round-1 entry remains as recorded and is already marked superseded at the
  Manifest count correction above.
- **P3 — tautological sha256 gate.** `docs/check_citation_coverage.py` now
  parses `NV_FILES`/`MX_FILES` from `docs/collect_provenance.sh` as the
  audited path universe, resolves every citation against that set, and only
  then intersects the resolved set with the `docs/evidence_index.md` sha256
  rows. A cited-but-unhashed path now fails independently of resolution.
  Normal run: 71/71 covered, 71/71 hashed, exit 0. Temp-copy negative tests:
  delete the NV `fused_moe.py` hash row → `hashed: 70`, `UNHASHED exact
  paths: NV: python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py`,
  exit 1; mutate the citation to `fused_moe_XYZ.py` → `unresolved path ...
  for NV`, exit 1.
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Three standing negative tests re-run: MISSING / mutated hash /
  mutated pattern all exit 1.
- No GPU, service action, remote write, or benchmark.

### Round 9 review reconciliation (2026-12-14, append-only)

One P2 review finding; fixed.

- **P2 — prior-evidence `gap0.md` line citations went stale.** The sibling
  `dsv41_flash__moe_down_gemm_epilogue_metax` live tip is `a60cc80` at audit
  time, where the cited lines 60/64/197 are blank or unrelated. The citations
  match commit `b4fceaa89a35e19cff97491ad607ebbf8e4cecfb` ("llm: add
  GAP-MOE-01 Gate 0 docs and Gate 1A plan baseline"). Pinned every `gap0.md`
  line citation in the GAP-MOE-01 dossier §0.1 and `handoff.md` §0 to
  `@b4fceaa:...`, and added the reproduction command
  `git -C <follow-up task dir> show b4fceaa89a35e19cff97491ad607ebbf8e4cecfb:llm/dsv41_flash__moe_down_gemm_epilogue_metax/docs/gap0.md`
  plus a note that the inline hash prefixes/sizes are the primary provenance.
  Verified all 11 cited lines at the pin (60, 61, 64, 65, 142, 155, 173, 197,
  377, 379, 380) with read-only sibling `git show`; each line carries the
  claimed artifact and hash prefix.
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Three standing negative tests re-run: MISSING / mutated hash /
  mutated pattern all exit 1.
- No GPU, service action, remote write, or benchmark. The sibling worktree was
  read-only (`git show`); no file there was modified.

### Round 10 review reconciliation (2026-12-14, append-only)

One P2 and three P3 review findings; all fixed.

- **P2 — profiling-tool probe container.**
  `llm/docs/metax_kernel_optimization_rules.md` §8 labeled the tool table as
  the "target container" probe. The only probe is the non-deployment C500
  `kezengxiang_sglang` @ `10.201.6.8` (2026-12-10; MACA 3.10.1.11, mcoplib
  0.4.13), not the C550 deployment (`10.140.158.130`; MACA 3.10.0.10.dsv41,
  mcoplib 0.4.15). §8 now labels the C500 probe explicitly, requires a C550
  re-check before relying on the tool list, and qualifies the 1300–1333 GB/s
  copy / 1267–1586 GB/s GEMM bounds as C500-probe numbers to re-measure on
  the deployment.
- **P3 — router near-miss citation.** The matrix/handoff sentence said "NV's
  `moe_route_radix` requires `sigmoid`" and cited only `topk.py:2121-2136`,
  which is the CUDA `moe_route_warp` branch. Corrected: `moe_route_warp` is
  CUDA-only, gated by `num_expert_group > 1` with a sigmoid scoring check
  (`:2121-2136`); `moe_route_radix4` is the ROCm/AITER `elif _use_aiter:`
  branch (`:2237`), env-gated by `SGLANG_K3_RADIX4_TOPK` (`:2253-2254`) and
  K3-specialized (`:2259-2264`). Verification checks #35/#36 now `ckrange`
  the env gate and the warp gate (167 checks unchanged).
- **P3 — process pointer.** `docs/process.md` now points at
  `docs/gap_matrix.md:101-102` (the real "(0.5.19, MACA 3.10.1.11) is
  non-deployment contrast only" sentence) instead of the blank line 97.
- **P3 — dossier coverage claim.** `docs/process.md`'s "deliverables match
  task.yaml" is qualified: one Gate-0 dossier for the sole unowned
  non-trivial gap (GAP-MOE-01), the GAP-IDX-01 dossier as an OWNED-direction
  reference, and GAP-MOE-02 as no-action (<0.05%). Added a "Dossier coverage"
  note to `docs/handoff.md` §1.
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Three standing negative tests re-run: MISSING / mutated hash /
  mutated pattern all exit 1.
- No GPU, service action, remote write, or benchmark.

### Round 11 review reconciliation (2026-12-14, append-only)

One P2 and two P3 review findings; all fixed.

- **P2 — prior-evidence hash-prefix label.** The four mctlassEx hashes were
  described as "10-hex prefixes", but only `35bb2c9725` is 10 hex;
  `6809b894`, `55043afb`, and `772bb7e5` are 8 hex. Updated the label to
  "8–10-hex" in the GAP-MOE-01 dossier §0.1, `handoff.md` §0, the prior
  round record at `docs/process.md:251`, and `docs/rlcr_round9_notes.md`.
  The "full sha256 not captured" caveat is unchanged.
- **P3 — no-op scan record.** `docs/noop_integrity.md` §3 quoted two hits at
  `process.md:262`/`:429`; the stated scan now returns three prose hits at
  `process.md:267`, `:434`, and `:460` (the third is the Round-6 attestation
  sentence itself). Updated the quoted output, count, and bullets; the
  substantive conclusion (all matches are explanatory prose, `docs/*.sh`
  clean) is unchanged.
- **P3 — `MX/NV:` citation form.** `docs/check_citation_coverage.py` now
  matches `(NV|MX)(/(MX|NV))?` and expands both trees, so the dossier's
  `MX/NV: srt/layers/moe/moe_runner/flashinfer_trtllm.py` citation is
  validated. Normal run stays 71/71 covered + 71/71 hashed. Temp-copy
  negative test: mutate that citation to `..._XYZ.py` → `unresolved path ...
  for MX` and `... for NV`, exit 1.
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Three standing negative tests re-run: MISSING / mutated hash /
  mutated pattern all exit 1.
- No GPU, service action, remote write, or benchmark.

### Round 12 review reconciliation (2026-12-14, append-only)

One P1 and one P2 review finding; both fixed.

- **P1 — unescaped `|` in the hash manifest.** `emit_manifest()`
  interpolated `git ... show ... | sha256sum` into the manifest's command
  cell; 103 of 104 rows parsed as 6 cells and the command column rendered
  truncated. Escaped the pipe in the NV/MX command cells
  (`${cmd//|/\\|}`), regenerated `docs/evidence_index.md`, and verified all
  104 manifest rows now parse as exactly 5 cells with an escape-aware split.
  `--check` remains `PROVENANCE_CHECK_OK`; hashes/bytes are unchanged.
- **P2 — `ckdiff` both-missing false PASS.** `diff -q` over two failing
  process substitutions exits 0, so a path absent from both trees printed
  `PASS: SAME`. Added `git cat-file -e` guards for both sides; an
  either-side missing path now yields `FAIL: missing file (NV=... MX=...)`
  and a nonzero script exit. Regenerated `docs/verification_log.md`: 167/0;
  the eight `SAME` rows now show the cat-file guards in their command
  column. Temp-copy negative test: change the `gate_topk.py` ckdiff path to
  `gate_topk_XYZ.py` → `FAIL: missing file (NV=0 MX=0)`, `Failures: 1`,
  exit 1.
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Four standing negative tests (MISSING, mutated hash, mutated
  pattern, MX/NV typo) all exit 1.
- No GPU, service action, remote write, or benchmark.

### Round 13 review reconciliation (2026-12-14, append-only)

One P3 review finding; fixed.

- **P3 — dossier risk completeness.** `prompt.md:35` requires each Gate-0
  dossier to cover `risks (MACA swizzle/mask, NaN, accumulation order)`; both
  covered accumulation order but omitted the other two. Added one risk bullet
  to the GAP-IDX-01 dossier §6 (int8 `tl.dot` candidate-block gather:
  xcore1004 lacks `LDS_TRANS`, swizzle/mask semantics differ, the mask
  contract must match, and non-finite inputs must match `int8_mqa_logits`)
  and one to the GAP-MOE-01 dossier §7 (mctlassEx epilogue: xcore1004-legal
  layout, `c_mask` token/column semantics for `-1`/non-local slots, and
  NaN/Inf propagation must match the deployed `moe_sum_reduce`). No new
  NV:/MX: citations; coverage stays 71/71.
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Four standing negative tests (MISSING, mutated hash, mutated
  pattern, MX/NV typo) all exit 1.
- No GPU, service action, remote write, or benchmark.

### Round 14 review reconciliation (2026-12-14, append-only)

One P3 review finding; fixed.

- **P3 — atomic-contention token count.** The GAP-MOE-01 dossier §7 bullet
  said `2520-token × 5120-wide`; the same sentence and every other reference
  (`grid=(10, 2539)`, `M=2539`, the IDX dossier, and
  `kda-tasks/kda-router2/docs/gate0.md`) use 2539. Changed to
  `2539-token × 5120-wide`; the width is unchanged. No other artifact token
  count changes (the `2520` substring in an `evidence_index.md` hash is
  unrelated).
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Four standing negative tests (MISSING, mutated hash, mutated
  pattern, MX/NV typo) all exit 1.
- No GPU, service action, remote write, or benchmark.

### Round 15 review reconciliation (2026-12-14, append-only)

Two P3 review findings; both fixed.

- **P3 — output-aliasing citation tree.** The GAP-MOE-01 dossier §7 said
  "nv zeroes `out_slice` before the GEMM" but cited only
  `MX: .../fused_moe.py:1111-1113`. Changed to "Both trees zero `out_slice`
  before the GEMM (`NV: .../fused_moe.py:956-959`;
  `MX: .../fused_moe.py:1110-1113`)"; the pinned sources place `zero_()` at
  NV 959 and MX 1113.
- **P3 — 8K-profile tag.** The §2.2 baseline-identity line tagged the
  `MacaGemmMoe` `2×1,284` calls / 129.3 + 119.1 ms as `T1`; T1 is report
  §10.4.5 (line 1206), while those figures are report §10.4.1 (8K profile,
  line 975). Retagged to `report §10.4.1 line 975`; the T4 measured-share
  lines are unchanged.
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Four standing negative tests (MISSING, mutated hash, mutated
  pattern, MX/NV typo) all exit 1.
- No GPU, service action, remote write, or benchmark.

### Round 16 review reconciliation (2026-12-14, append-only)

One P2 review finding; fixed.

- **P2 — Triton-GEMM speed attribution.** The GAP-MOE-01 dossier §5 route
  item 3 claimed the Triton GEMM fallback "is slower than the mctlass auto
  kernel at every measured prefill shape (`moe-gemm-c550` Gate 2)". Gate 2
  swept only mctlassEx `GEMM_W4A8_*` keys against mctlassEx auto (nine valid
  keys 0.26–0.93x; `STATUS.md`, `stopwindow_results.md` §8–11) and never
  benchmarked the Triton `invoke_fused_moe_kernel` path; §8 item 4 already
  treats that speed as unmeasured. Retagged: the fallback speed is **not
  measured** in this audit, with a pointer to §8 item 4 and the Gate 2
  scope. The flag-off recommendation still rests on the §2.1 unsupported
  output layout.
- **Gates:** `PROVENANCE_CHECK_OK`; 167/0; coverage 71/71; handoff 14x5;
  matrix 8x5. Four standing negative tests (MISSING, mutated hash, mutated
  pattern, MX/NV typo) all exit 1.
- No GPU, service action, remote write, or benchmark.
