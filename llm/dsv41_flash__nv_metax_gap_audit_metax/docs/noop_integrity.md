# No-op integrity check (2026-12-14)

Scope: this CPU-only audit performs no GPU work, no service start/stop/signal,
no remote write, and no write to either shared SGLang tree. This file records
the before/after evidence for both trees and the task worktree.

## 1. NV tree (`/home/tk/work_new/data/nv_sglang`)

- Round-0 evidence was collected while the shared NV tree was at `03f956ea`
  (clone state). The audit made no writes to this tree.
- Current state: HEAD `900b5d7b0`; `git status --short` is empty (clean).
- Reflog: `900b5d7b0 HEAD@{2026-12-14 15:46:13 +0800}: pull: Fast-forward`.
- Classification: **external fast-forward pull after Round 0**, not this
  task. A before/after `status` pair was not separately captured at Round 0;
  the pinned content hashes (`git show 03f956ea:<path>`) reproduce the audited
  content, and the reflog shows the only movement is the external pull. No
  task-attributable change exists.
- Resolution: all NV hashes and symbol checks read the pinned commit, so the
  audit evidence is immune to further working-tree movement.

## 2. MX tree (`/home/tk/work_new/metax_sglang`)

- **Audited content (pinned):** the immutable snapshot
  `c6d3d9efa888f358f3c19e9bfd57dfdf04b556da` (parent
  `a5817cbea75f11e59446c912f2d70145ad81a9af`), created by an external session
  at `2026-12-14 16:20:14 +0800` from the audited `a5817cbe` + working-tree
  state. The audit reads this snapshot with `git show`; it made no MX write.
- **Live tree timeline (external, not a task write):** `a5817cbe` during the
  audit → external WIP commit `c6d3d9efa` at 16:20:14 → checkout
  `release/v1.0.0-local` at `6cbf08f72` at 16:20:20 with a cherry-pick (seven
  unmerged paths during the review) → now `15ec9fce0` with a clean
  `git status --short`.
- The live tree is recorded in `docs/evidence_index.md` as an external
  observation and is **not** gated; only the snapshot content is hashed.
- Classification: no task-attributable change.

## 3. Negative command scan

```text
rg -n "ssh |mx-smi|systemctl|docker |curl |rsync" docs/process.md docs/*.sh
-> NO_MATCHES
```

This task's scripts and process log contain no executed GPU/service/remote
command. The `ssh -p 49477` deployment provenance quoted in
`docs/dossier_moe_down_gemm_sum_epilogue.md` and `docs/handoff.md` is prior
evidence from the follow-up Gate 0, not an action of this audit.

## 4. Task worktree

- `git status --short` before the round commit shows only `docs/` changes
  (the audit deliverables).
- `.humanize/` is gitignored and untracked; no `.humanize/` file is staged.
- No rsync of task directories; no writes outside `docs/` and
  `.humanize/kernel-agent/` scratch.
