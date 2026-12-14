#!/usr/bin/env bash
# Collect reproducible provenance for the CPU-only nv->metax gap audit.
# Read-only over both trees. Emits docs/evidence_index.md on stdout.
#   bash docs/collect_provenance.sh          # write the report
#   bash docs/collect_provenance.sh --check  # compare current hashes to the
#                                            # recorded manifest; nonzero on drift
set -euo pipefail

NV_ROOT=/home/tk/work_new/data/nv_sglang
MX_ROOT=/home/tk/work_new/metax_sglang
MCOPLIB_ROOT=/home/tk/work_new/mcoplib-0.4.15
WIKI=/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__nv_metax_gap_audit_metax-20261213-232322-3082255/external/MetaX-KernelWiki
TASK_DIR=/home/tk/work_new/data/KDA-Pilot-worktrees/dsv41_flash__nv_metax_gap_audit_metax-20261213-232322-3082255/llm/dsv41_flash__nv_metax_gap_audit_metax
EVIDENCE_INDEX="$TASK_DIR/docs/evidence_index.md"
NV_PIN=03f956eadd1956662cf85080dd2d64cd6a078ad2
NV_PIN_SHORT=03f956ea
MX_BASE=a5817cbea75f11e59446c912f2d70145ad81a9af
MX_SNAPSHOT=c6d3d9efa888f358f3c19e9bfd57dfdf04b556da
MX_SNAPSHOT_SHORT=c6d3d9efa

# The audit reads NV from a pinned commit and MX from an immutable snapshot
# commit. The shared working trees may move; that is recorded separately and
# is never a gate.
if [[ "$(git -C "$NV_ROOT" rev-parse "$NV_PIN")" != "$NV_PIN" ]]; then
  echo "ERROR: cannot resolve NV pin $NV_PIN" >&2; exit 1
fi
if [[ "$(git -C "$MX_ROOT" rev-parse "$MX_SNAPSHOT^")" != "$MX_BASE" ]]; then
  echo "ERROR: MX snapshot $MX_SNAPSHOT does not have parent $MX_BASE" >&2
  exit 1
fi
MX_LIVE_HEAD=$(git -C "$MX_ROOT" rev-parse HEAD)
MX_LIVE_SHORT=$(git -C "$MX_ROOT" rev-parse --short HEAD)
MX_LIVE_BRANCH=$(git -C "$MX_ROOT" rev-parse --abbrev-ref HEAD)
MX_LIVE_DIRTY=$(git -C "$MX_ROOT" status --short | wc -l | tr -d ' ')
NV_HEAD=$(git -C "$NV_ROOT" rev-parse --short HEAD)
NV_REFLOG=$(git -C "$NV_ROOT" reflog -1 --date=iso 2>/dev/null | head -1 || true)

NV_FILES=(
  python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py
  python/sglang/kernels/ops/moe/moe_finalize_fuse_shared.py
  python/sglang/kernels/ops/moe/moe_align.py
  python/sglang/kernels/ops/moe/dsv4.py
  python/sglang/kernels/ops/moe/fill_padded_rows.py
  python/sglang/kernels/ops/moe/moe_fused_gate.py
  python/sglang/kernels/ops/moe/gate_topk.py
  python/sglang/kernels/ops/moe/shared_expert_gate.py
  python/sglang/kernels/ops/moe/shuffle_rows_with_scales.py
  python/sglang/kernels/ops/moe/deepep_waterfill_kernels.py
  python/sglang/kernels/ops/attention/dsv4/candidate_scores.py
  python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py
  python/sglang/kernels/ops/attention/dsv4/index_score_reduce.py
  python/sglang/kernels/ops/attention/dsv4/norm_rope.py
  python/sglang/kernels/ops/attention/dsv4/kv_layout.py
  python/sglang/kernels/ops/attention/dsv4/wo_a.py
  python/sglang/kernels/ops/attention/dsv4/kv_norm_rope_store.py
  python/sglang/kernels/ops/attention/dsv4/low_ratio_compress.py
  python/sglang/kernels/ops/attention/dsv4/attn_metadata_kernels.py
  python/sglang/kernels/ops/attention/dsv4/online_c128_mtp.py
  python/sglang/kernels/ops/attention/dsv4/decode_attention_sm100.py
  python/sglang/kernels/ops/attention/dsv4/compress.py
  python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py
  python/sglang/kernels/ops/attention/dsa/indexer_k.py
  python/sglang/kernels/ops/attention/dsa/index_k_norm_store.py
  python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py
  python/sglang/kernels/ops/quantization/int8_kernel.py
  python/sglang/kernels/ops/quantization/per_token_group_quant.py
  python/sglang/kernels/ops/quantization/per_token_group_quant_8bit_v2.py
  python/sglang/kernels/ops/layernorm/fused_rmsnorm.py
  python/sglang/kernels/ops/layernorm/fused_eh_norm.py
  python/sglang/kernels/ops/layernorm/norm.py
  python/sglang/kernels/ops/layernorm/mhc.py
  python/sglang/kernels/ops/layernorm/mhc_pre_batch_invariant.py
  python/sglang/kernels/ops/layernorm/mhc_post_combine_norm_decode.py
  python/sglang/kernels/ops/communication/all_reduce.py
  python/sglang/kernels/ops/communication/all_reduce_mhc_hip.py
  python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/compress_v2.cuh
  python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py
  python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py
  python/sglang/srt/layers/attention/dsv4/indexer.py
  python/sglang/srt/layers/attention/dsv4/compressor_v2.py
  python/sglang/srt/layers/moe/topk.py
  python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py
  python/sglang/srt/arg_groups/fields/exec_.py
  python/sglang/srt/models/deepseek_v4.py
  python/sglang/srt/models/deepseek_v4_replay_tail.py
  python/sglang/srt/layers/attention/deepseek_v4_backend.py
  python/sglang/srt/hardware_backend/sail/moe/topk_ids.py
  python/sglang/srt/environ.py
  python/sglang/srt/managers/scheduler.py
  python/sglang/srt/managers/cache_controller.py
  python/sglang/srt/managers/scheduler_components/dp_attn.py
)

MX_FILES=(
  python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py
  python/sglang/kernels/ops/moe/dsv4.py
  python/sglang/kernels/ops/moe/moe_fused_gate.py
  python/sglang/kernels/ops/moe/fill_padded_rows.py
  python/sglang/kernels/ops/moe/gate_topk.py
  python/sglang/kernels/ops/moe/shared_expert_gate.py
  python/sglang/kernels/ops/moe/shuffle_rows_with_scales.py
  python/sglang/kernels/ops/moe/deepep_waterfill_kernels.py
  python/sglang/kernels/ops/attention/dsv4/index_logits.py
  python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py
  python/sglang/kernels/ops/attention/dsv4/candidate_table.py
  python/sglang/kernels/ops/attention/dsv4/kv_layout.py
  python/sglang/kernels/ops/attention/dsv4/wo_a.py
  python/sglang/kernels/ops/attention/dsv4/kv_norm_rope_store.py
  python/sglang/kernels/ops/attention/dsv4/low_ratio_compress.py
  python/sglang/kernels/ops/attention/dsv4/elementwise.py
  python/sglang/kernels/ops/attention/dsv4/online_c128_mtp.py
  python/sglang/kernels/ops/attention/dsv4/compress.py
  python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py
  python/sglang/kernels/ops/attention/dsv4_attn_metadata_kernels.py
  python/sglang/kernels/ops/quantization/int8_kernel.py
  python/sglang/kernels/ops/quantization/per_token_group_quant.py
  python/sglang/kernels/ops/quantization/per_token_group_quant_8bit_v2.py
  python/sglang/kernels/ops/layernorm/mhc.py
  python/sglang/kernels/ops/layernorm/mhc_pre_candidate.py
  python/sglang/kernels/ops/layernorm/mhc_post_candidate.py
  python/sglang/kernels/ops/layernorm/fused_eh_norm.py
  python/sglang/kernels/ops/layernorm/norm.py
  python/sglang/kernels/ops/communication/all_reduce.py
  python/sglang/kernels/ops/communication/all_reduce_fusion.py
  python/sglang/kernels/ops/communication/all_reduce_mhc_hip.py
  python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/compress_v2.cuh
  python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py
  python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py
  python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py
  python/sglang/srt/layers/attention/dsv4/indexer.py
  python/sglang/srt/layers/attention/dsv4/compressor_v2.py
  python/sglang/srt/layers/moe/topk.py
  python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py
  python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py
  python/sglang/srt/arg_groups/fields/exec_.py
  python/sglang/srt/models/deepseek_v4.py
  python/sglang/srt/models/deepseek_v4_mhc.py
  python/sglang/srt/models/deepseek_v2.py
  python/sglang/srt/configs/deepseek_v4.py
  python/sglang/srt/environ.py
  python/sglang/srt/managers/scheduler.py
  python/sglang/srt/managers/cache_controller.py
  python/sglang/srt/managers/scheduler_components/dp_attn.py
)

MANIFEST_START='<!-- HASH-MANIFEST-START -->'
MANIFEST_END='<!-- HASH-MANIFEST-END -->'

emit_manifest() {
  local f hash bytes cmd
  local missing=0
  echo "$MANIFEST_START"
  echo '| tree | path | sha256 | bytes | command |'
  echo '|---|---|---|---|---|'
  for f in "${NV_FILES[@]}"; do
    if git -C "$NV_ROOT" cat-file -e "$NV_PIN:$f" 2>/dev/null; then
      hash=$(git -C "$NV_ROOT" show "$NV_PIN:$f" | sha256sum | cut -d' ' -f1)
      bytes=$(git -C "$NV_ROOT" cat-file -s "$NV_PIN:$f")
      cmd="git -C $NV_ROOT show $NV_PIN:$f | sha256sum"
      printf '| NV | `%s` | `%s` | %s | `%s` |\n' "$f" "$hash" "$bytes" "$cmd"
    else
      missing=$((missing + 1))
      printf '| NV | `%s` | MISSING | - | `git -C %s cat-file -e %s:%s` |\n' \
        "$f" "$NV_ROOT" "$NV_PIN" "$f"
    fi
  done
  for f in "${MX_FILES[@]}"; do
    if git -C "$MX_ROOT" cat-file -e "$MX_SNAPSHOT:$f" 2>/dev/null; then
      hash=$(git -C "$MX_ROOT" show "$MX_SNAPSHOT:$f" | sha256sum | cut -d' ' -f1)
      bytes=$(git -C "$MX_ROOT" cat-file -s "$MX_SNAPSHOT:$f")
      cmd="git -C $MX_ROOT show $MX_SNAPSHOT:$f | sha256sum"
      printf '| MX | `%s` | `%s` | %s | `%s` |\n' "$f" "$hash" "$bytes" "$cmd"
    else
      missing=$((missing + 1))
      printf '| MX | `%s` | MISSING | - | `git -C %s cat-file -e %s:%s` |\n' \
        "$f" "$MX_ROOT" "$MX_SNAPSHOT" "$f"
    fi
  done
  if [[ -f "$MCOPLIB_ROOT/op/sglang/csrc/moe/moe_sum_reduce.cu" ]]; then
    f=op/sglang/csrc/moe/moe_sum_reduce.cu
    hash=$(sha256sum "$MCOPLIB_ROOT/$f" | cut -d' ' -f1)
    bytes=$(stat -c '%s' "$MCOPLIB_ROOT/$f")
    cmd="sha256sum $MCOPLIB_ROOT/$f"
    printf '| mcoplib | `%s` | `%s` | %s | `%s` |\n' "$f" "$hash" "$bytes" "$cmd"
  else
    missing=$((missing + 1))
    printf '| mcoplib | `op/sglang/csrc/moe/moe_sum_reduce.cu` | MISSING | - | `test -f %s/op/sglang/csrc/moe/moe_sum_reduce.cu` |\n' "$MCOPLIB_ROOT"
  fi
  echo "$MANIFEST_END"
  echo "MISSING_COUNT=$missing" >&2
  if [[ "$missing" -ne 0 ]]; then
    echo "ERROR: manifest has $missing MISSING rows" >&2
    return 1
  fi
  return 0
}

if [[ "${1:-}" == "--check" ]]; then
  [[ -f "$EVIDENCE_INDEX" ]] || { echo "ERROR: $EVIDENCE_INDEX missing" >&2; exit 1; }
  tmp_new=$(mktemp)
  tmp_old=$(mktemp)
  trap 'rm -f "$tmp_new" "$tmp_old"' EXIT
  emit_manifest > "$tmp_new" 2>/dev/null || true
  if grep -q 'MISSING' "$tmp_new"; then
    echo "PROVENANCE_CHECK_FAILED: manifest contains MISSING rows" >&2
    exit 1
  fi
  sed -n "/$MANIFEST_START/,/$MANIFEST_END/p" "$EVIDENCE_INDEX" > "$tmp_old"
  if diff -u "$tmp_old" "$tmp_new"; then
    echo "PROVENANCE_CHECK_OK"
    exit 0
  else
    echo "PROVENANCE_CHECK_FAILED: recorded manifest differs from current content" >&2
    exit 1
  fi
fi

echo "# Evidence index — nv→metax operator gap audit"
echo
echo "Generated by \`docs/collect_provenance.sh\` (read-only). The manifest"
echo "hashes below were produced in this run; \`bash docs/collect_provenance.sh"
echo "--check\` recomputes them and fails on any drift or MISSING row. NV evidence"
echo "is hashed from the pinned commit \`$NV_PIN\`; MX evidence is hashed from the"
echo "immutable snapshot \`$MX_SNAPSHOT\` (parent \`$MX_BASE\`). The §2/§3 audit-time"
echo "blocks are transcribed verbatim from commit \`fbb4041\` and labeled as"
echo "recorded observations (the live tree has moved, so they are not"
echo "re-observable); the live/snapshot delta blocks are external observations and"
echo "are never gated."
echo
echo "Recorded at (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo
echo "## 1. Tree revisions (pinned)"
echo
echo '| tree | path | pinned | subject |'
echo '|---|---|---|---|'
printf '| NV | `%s` | `%s` | %s |\n' "$NV_ROOT" "$NV_PIN" \
  "$(git -C "$NV_ROOT" log -1 --format='%h %ci %s' "$NV_PIN")"
printf '| MX | `%s` | `%s` | %s |\n' "$MX_ROOT" "$MX_SNAPSHOT" \
  "$(git -C "$MX_ROOT" log -1 --format='%h %ci %s' "$MX_SNAPSHOT")"
echo
echo "MX snapshot lineage: parent of \`$MX_SNAPSHOT\` is \`$MX_BASE\` (asserted by"
echo "the script). The snapshot commit was created by an external session from"
echo "the audited \`a5817cbe\` + staging/working-tree state on 2026-12-14"
echo "16:20:14 +0800; it is the immutable content this audit reads."
echo
echo "### External observation — NV live working tree"
echo
echo "HEAD \`$NV_HEAD\`; reflog:"
echo
echo '```text'
echo "$NV_REFLOG"
echo '```'
echo
echo "The shared NV tree advanced from \`$NV_PIN_SHORT\` to \`$NV_HEAD\` via an"
echo "external \`pull: Fast-forward\` after Round 0. This audit made no NV write;"
echo "all NV rows below are hashed from \`git show $NV_PIN:<path>\` and stay"
echo "valid if the working tree moves again."
echo
echo "### External observation — MX live working tree"
echo
echo "- live HEAD: \`$MX_LIVE_HEAD\` (\`$MX_LIVE_SHORT\`)"
echo "- live branch: \`$MX_LIVE_BRANCH\`"
echo "- live \`git status --short\` lines: $MX_LIVE_DIRTY"
echo
echo "The live MX tree moved after the audit snapshot was taken (external WIP"
echo "commit + checkout/cherry-pick on 2026-12-14 16:20–16:30 +0800). That is not"
echo "a task write; the audit reads the snapshot, not this checkout."
echo
echo "## 2. MX staged KDA patches as recorded at audit time (\`git diff --cached --stat\`)"
echo
echo "Recorded observation, source \`fbb4041\` \`docs/evidence_index.md\`; the live"
echo "tree has moved, so this block is not re-observable. It is the staged KDA"
echo "patch set the audit read."
echo
echo '```text'
cat <<'RECORDED_STAT_EOF'
 .../sglang/kernels/jit/utils/compile/toolchain.py  |   9 +
 .../kernels/ops/attention/dsv4/candidate_blocks.py | 259 ++++++++++++++++++++-
 .../kernels/ops/attention/dsv4/index_logits.py     |  59 ++++-
 python/sglang/kernels/ops/layernorm/mhc.py         |  14 ++
 .../kernels/ops/moe/fused_moe_triton_kernels.py    |   2 +
 python/sglang/srt/environ.py                       |   7 +
 .../attention/dsv4/v41_indexer/dense_blocks.py     |  79 +++++--
 .../layers/attention/dsv4/v41_indexer/full_topk.py |  19 +-
 .../layers/attention/dsv4/v41_indexer/scoring.py   |  11 +-
 python/sglang/srt/models/deepseek_v4.py            |   9 +
 python/sglang/srt/models/deepseek_v4_mhc.py        |  42 ++++
 11 files changed, 472 insertions(+), 38 deletions(-)
RECORDED_STAT_EOF
echo '```'
echo
echo "## 2b. MX snapshot delta (\`git diff --stat $MX_BASE $MX_SNAPSHOT\`)"
echo
echo "External/derived observation; not gated (the snapshot content is hashed in"
echo "§4)."
echo
echo '```text'
git -C "$MX_ROOT" diff --stat "$MX_BASE" "$MX_SNAPSHOT"
echo '```'
echo
echo "## 3. MX working-tree status as recorded at audit time (M/MM/??; other sessions' in-flight edits included)"
echo
echo "Recorded observation, source \`fbb4041\` \`docs/evidence_index.md\`; the live"
echo "tree has moved, so this status is not re-observable."
echo
echo '```text'
cat <<'RECORDED_STATUS_EOF'
M  python/sglang/kernels/jit/utils/compile/toolchain.py
MM python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py
M  python/sglang/kernels/ops/attention/dsv4/index_logits.py
M  python/sglang/kernels/ops/layernorm/mhc.py
M  python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py
MM python/sglang/srt/environ.py
MM python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py
M  python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py
M  python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py
M  python/sglang/srt/models/deepseek_v4.py
M  python/sglang/srt/models/deepseek_v4_mhc.py
?? python/sglang/kernels/ops/layernorm/mhc_post_candidate.py
?? python/sglang/kernels/ops/layernorm/mhc_pre_candidate.py
RECORDED_STATUS_EOF
echo '```'
echo
echo "Files with \`MM\` carry both a staged KDA patch and an unstaged edit at"
echo "audit time; line numbers in the audit are quoted 'as of the hash below' and"
echo "function names remain authoritative."
echo
echo "## 3b. MX live working-tree status (external observation; not gated)"
echo
echo '```text'
git -C "$MX_ROOT" status --short
echo '```'
echo
echo "## 4. Per-file sha256 (cited sources)"
echo
echo "Each row's command is exact and reproducible. NV: pinned commit content;"
echo "MX: immutable snapshot \`$MX_SNAPSHOT\` content; mcoplib: local source tree."
echo
emit_manifest
echo
echo "## 5. MetaX-KernelWiki (lead source, not evidence)"
echo
printf -- '- Checkout: `%s`\n' "$WIKI"
printf -- '- Commit: `%s` (%s)\n' \
  "$(git -C "$WIKI" rev-parse --short HEAD)" \
  "$(git -C "$WIKI" log -1 --format='%ci %s')"
echo "- Queries used:"
echo '  - `python3 external/MetaX-KernelWiki/scripts/query.py --operator rmsnorm --chip c550 --dtype bf16 --strict` → page `kernel-rmsnorm` (smoke test).'
echo "- Wiki pages are leads for candidate routes; no wiki claim is used as"
echo "  measured evidence in this audit."
echo
echo "## 6. Reproducibility commands"
echo
echo '```bash'
echo 'git -C /home/tk/work_new/data/nv_sglang rev-parse 03f956eadd1956662cf85080dd2d64cd6a078ad2'
echo 'git -C /home/tk/work_new/metax_sglang rev-parse c6d3d9efa888f358f3c19e9bfd57dfdf04b556da'
echo 'git -C /home/tk/work_new/data/nv_sglang show 03f956eadd1956662cf85080dd2d64cd6a078ad2:<path> | sha256sum  # NV rows'
echo 'git -C /home/tk/work_new/metax_sglang show c6d3d9efa888f358f3c19e9bfd57dfdf04b556da:<path> | sha256sum        # MX rows'
echo 'bash docs/collect_provenance.sh --check   # must print PROVENANCE_CHECK_OK'
echo '# external observations, not hash inputs:'
echo 'git -C /home/tk/work_new/data/nv_sglang rev-parse --short HEAD'
echo 'git -C /home/tk/work_new/metax_sglang rev-parse --short HEAD'
echo 'git -C /home/tk/work_new/metax_sglang status --short'
echo 'git -C /home/tk/work_new/metax_sglang diff --cached --stat'
echo '```'
