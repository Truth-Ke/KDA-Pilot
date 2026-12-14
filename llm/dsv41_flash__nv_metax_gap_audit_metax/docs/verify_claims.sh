#!/usr/bin/env bash
# Re-verify every source claim in the nv->metax gap audit against the pinned
# trees. Read-only. Emits docs/verification_log.md on stdout.
#   NV: content comes from `git show 03f956eadd1956662cf85080dd2d64cd6a078ad2:<path>`
#       (immune to the shared working tree moving after Round 0).
#   MX: content comes from the immutable snapshot
#       `git show c6d3d9efa888f358f3c19e9bfd57dfdf04b556da:<path>` (parent
#       a5817cbea); the live working tree is an external observation only.
set -euo pipefail

NV=${NV_ROOT:-/home/tk/work_new/data/nv_sglang}
MX=${MX_ROOT:-/home/tk/work_new/metax_sglang}
MC=${MCOPLIB_ROOT:-/home/tk/work_new/mcoplib-0.4.15}
KDA_TASKS_ROOT=${KDA_TASKS_ROOT:-/home/tk/work_new/data/kda-tasks}
WORK_TMP=$(mktemp)
trap 'rm -f "$WORK_TMP"' EXIT
NV_PIN=03f956eadd1956662cf85080dd2d64cd6a078ad2
NV_PIN_SHORT=03f956ea
MX_BASE=a5817cbea75f11e59446c912f2d70145ad81a9af
MX_SNAPSHOT=c6d3d9efa888f358f3c19e9bfd57dfdf04b556da
MX_SNAPSHOT_SHORT=c6d3d9efa

if [[ "$(git -C "$NV" rev-parse "$NV_PIN")" != "$NV_PIN" ]]; then
  echo "ERROR: cannot resolve NV pin $NV_PIN" >&2; exit 1
fi
if [[ "$(git -C "$MX" rev-parse "$MX_SNAPSHOT^")" != "$MX_BASE" ]]; then
  echo "ERROR: MX snapshot $MX_SNAPSHOT does not have parent $MX_BASE" >&2
  exit 1
fi

# Static guard: reject catch-all checks that can pass on comments/imports.
guard_static() {
  local d="def " c="class " bad=0
  if grep -nF "'${d}'" "$0" >/dev/null 2>&1; then
    echo "ERROR: catch-all pattern '${d}' found in $0" >&2; bad=1
  fi
  if grep -nF "'${c}'" "$0" >/dev/null 2>&1; then
    echo "ERROR: catch-all pattern '${c}' found in $0" >&2; bad=1
  fi
  return "$bad"
}
guard_static || exit 1

N=0
FAIL=0
MISS=0

esc() { printf '%s' "$1" | sed 's/|/\\|/g'; }

root_of() {
  case "$1" in
    NV) echo "$NV" ;;
    MX) echo "$MX" ;;
    MC) echo "$MC" ;;
    *) echo "?" ;;
  esac
}

content_of() { # tree rel -> stdout; nonzero if missing
  local tree="$1" rel="$2"
  case "$tree" in
    NV) git -C "$NV" cat-file -e "$NV_PIN:$rel" 2>/dev/null || return 1
        git -C "$NV" show "$NV_PIN:$rel" ;;
    MX) git -C "$MX" cat-file -e "$MX_SNAPSHOT:$rel" 2>/dev/null || return 1
        git -C "$MX" show "$MX_SNAPSHOT:$rel" ;;
    MC) [[ -f "$MC/$rel" ]] || return 1; cat "$MC/$rel" ;;
    *) return 1 ;;
  esac
}

source_cmd() { # tree rel -> command that prints the audited content
  local tree="$1" rel="$2"
  case "$tree" in
    NV) printf 'git -C %s show %s:%s' "$NV" "$NV_PIN" "$rel" ;;
    MX) printf 'git -C %s show %s:%s' "$MX" "$MX_SNAPSHOT" "$rel" ;;
    MC) printf 'cat %s/%s' "$MC" "$rel" ;;
  esac
}

cmd_of() { # tree rel pipeline
  local tree="$1" rel="$2" pipe="${3:-}"
  printf '%s | %s' "$(source_cmd "$tree" "$rel")" "$pipe"
}

# ck <label> <tree> <relpath> <pattern> <present|absent> [note]
ck() {
  N=$((N + 1))
  local label="$1" tree="$2" rel="$3" pat="$4" expect="$5" note="${6:-}"
  local observed verdict cmd
  cmd=$(cmd_of "$tree" "$rel" "grep -n -m1 -E '$pat'")
  if ! content_of "$tree" "$rel" >"$WORK_TMP" 2>/dev/null; then
    if [[ "$expect" == "absent" ]]; then verdict="PASS: file absent"
    else verdict="FAIL: file missing"; FAIL=$((FAIL + 1)); fi
    observed="(file absent)"
  else
    observed=$(grep -n -m1 -E -- "$pat" "$WORK_TMP" 2>/dev/null || true)
    if [[ -n "$observed" ]]; then
      observed=$(printf '%s' "$observed" | cut -c1-140 | sed 's/|/\\|/g')
      if [[ "$expect" == "present" ]]; then verdict="PASS: found"
      else verdict="FAIL: unexpected present"; FAIL=$((FAIL + 1)); fi
    else
      observed="(no match)"
      if [[ "$expect" == "absent" ]]; then verdict="PASS: absent"
      else verdict="FAIL: not found"; FAIL=$((FAIL + 1)); fi
    fi
  fi
  printf '| %d | %s | %s | `%s` | `%s` | `%s` | %s | `%s` | %s |\n' \
    "$N" "$label" "$tree" "$rel" "$(esc "$pat")" "$observed" "$verdict" \
    "$(esc "$cmd")" "$note"
}

# ckrange <label> <tree> <relpath> <start> <end> <pattern> <present|absent> [note]
ckrange() {
  N=$((N + 1))
  local label="$1" tree="$2" rel="$3" start="$4" end="$5" pat="$6" expect="$7" note="${8:-}"
  local observed verdict cmd
  cmd="$(source_cmd "$tree" "$rel") | sed -n '${start},${end}p' | grep -n -m1 -E '$pat'"
  if ! content_of "$tree" "$rel" >"$WORK_TMP" 2>/dev/null; then
    if [[ "$expect" == "absent" ]]; then verdict="PASS: file absent"
    else verdict="FAIL: file missing"; FAIL=$((FAIL + 1)); fi
    observed="(file absent)"
  else
    observed=$(sed -n "${start},${end}p" "$WORK_TMP" 2>/dev/null \
      | grep -n -m1 -E -- "$pat" 2>/dev/null || true)
    if [[ -n "$observed" ]]; then
      local rel_line="${observed%%:*}"
      observed="$((rel_line + start - 1)):${observed#*:}"
      observed=$(printf '%s' "$observed" | cut -c1-140 | sed 's/|/\\|/g')
      if [[ "$expect" == "present" ]]; then verdict="PASS: found in range"
      else verdict="FAIL: unexpected present in range"; FAIL=$((FAIL + 1)); fi
    else
      observed="(no match in range)"
      if [[ "$expect" == "absent" ]]; then verdict="PASS: absent in range"
      else verdict="FAIL: not found in range"; FAIL=$((FAIL + 1)); fi
    fi
  fi
  printf '| %d | %s | %s | `%s` | `%s` | `%s` | %s | `%s` | %s |\n' \
    "$N" "$label" "$tree" "$rel" "L${start}-${end}: $(esc "$pat")" "$observed" \
    "$verdict" "$(esc "$cmd")" "$note"
}

# ckcount <label> <tree> <relpath> <pattern> <expected-count> [note]
ckcount() {
  N=$((N + 1))
  local label="$1" tree="$2" rel="$3" pat="$4" want="$5" note="${6:-}"
  local got verdict cmd
  cmd="$(source_cmd "$tree" "$rel") | grep -c -E '$pat'"
  if ! content_of "$tree" "$rel" >"$WORK_TMP" 2>/dev/null; then
    got="(file absent)"; verdict="FAIL: file missing"; FAIL=$((FAIL + 1))
  else
    got=$(grep -c -E -- "$pat" "$WORK_TMP" 2>/dev/null || true)
    if [[ "$got" == "$want" ]]; then verdict="PASS: count=$got"
    else verdict="FAIL: count=$got expected $want"; FAIL=$((FAIL + 1)); fi
  fi
  printf '| %d | %s | %s | `%s` | `%s` | `%s` | %s | `%s` | %s |\n' \
    "$N" "$label" "$tree" "$rel" "$(esc "$pat")" "$got" "$verdict" \
    "$(esc "$cmd")" "$note"
}

# ckdiff <label> <rel> <SAME|DIFF> [note]
ckdiff() {
  N=$((N + 1))
  local label="$1" rel="$2" want="$3" note="${4:-}"
  local verdict cmd nv_ok=0 mx_ok=0
  cmd="git -C $NV cat-file -e $NV_PIN:$rel && git -C $MX cat-file -e $MX_SNAPSHOT:$rel && diff -q <(git -C $NV show $NV_PIN:$rel) <(git -C $MX show $MX_SNAPSHOT:$rel)"
  if git -C "$NV" cat-file -e "$NV_PIN:$rel" 2>/dev/null; then nv_ok=1; fi
  if git -C "$MX" cat-file -e "$MX_SNAPSHOT:$rel" 2>/dev/null; then mx_ok=1; fi
  if [[ "$nv_ok" -ne 1 || "$mx_ok" -ne 1 ]]; then
    verdict="FAIL: missing file (NV=$nv_ok MX=$mx_ok)"; FAIL=$((FAIL + 1))
  elif diff -q <(git -C "$NV" show "$NV_PIN:$rel") \
       <(git -C "$MX" show "$MX_SNAPSHOT:$rel") >/dev/null 2>&1; then
    if [[ "$want" == "SAME" ]]; then verdict="PASS: SAME"
    else verdict="FAIL: expected DIFF, got SAME"; FAIL=$((FAIL + 1)); fi
  else
    if [[ "$want" == "DIFF" ]]; then verdict="PASS: DIFF"
    else verdict="FAIL: expected SAME, got DIFF"; FAIL=$((FAIL + 1)); fi
  fi
  printf '| %d | %s | NV/MX | `%s` | `diff -q` | %s | %s | `%s` | %s |\n' \
    "$N" "$label" "$(esc "$rel")" "$verdict" "$verdict" "$(esc "$cmd")" "$note"
}

# ckfile <label> <abs-path> <pattern-or-empty> <present|absent> [note]
ckfile() {
  N=$((N + 1))
  local label="$1" path="$2" pat="$3" expect="$4" note="${5:-}"
  local observed verdict cmd
  if [[ -z "$pat" ]]; then
    cmd="test -f $path"
    if [[ -f "$path" ]]; then observed="(exists)"; else observed="(missing)"; fi
    if [[ "$expect" == "present" && -f "$path" ]]; then verdict="PASS: exists"
    elif [[ "$expect" == "absent" && ! -f "$path" ]]; then verdict="PASS: absent"
    else verdict="FAIL: existence mismatch"; FAIL=$((FAIL + 1)); fi
  else
    cmd="grep -n -m1 -E '$pat' $path"
    observed=$(grep -n -m1 -E -- "$pat" "$path" 2>/dev/null || true)
    if [[ -n "$observed" ]]; then
      observed=$(printf '%s' "$observed" | cut -c1-140 | sed 's/|/\\|/g')
      if [[ "$expect" == "present" ]]; then verdict="PASS: found"
      else verdict="FAIL: unexpected present"; FAIL=$((FAIL + 1)); fi
    else
      observed="(no match)"
      if [[ "$expect" == "absent" ]]; then verdict="PASS: absent"
      else verdict="FAIL: not found"; FAIL=$((FAIL + 1)); fi
    fi
  fi
  printf '| %d | %s | fs | `%s` | `%s` | `%s` | %s | `%s` | %s |\n' \
    "$N" "$label" "$(esc "$path")" "$(esc "$pat")" "$observed" "$verdict" \
    "$(esc "$cmd")" "$note"
}

# ckgrep_empty <label> <pattern> [paths...] — recursive absence proof in the
# MX snapshot. `git grep` exits 1 on no match; that is PASS.
ckgrep_empty() {
  N=$((N + 1))
  local label="$1" pat="$2"; shift 2
  local paths=("$@") observed verdict cmd rc
  cmd="git -C $MX grep -n -E '$pat' $MX_SNAPSHOT -- ${paths[*]}"
  set +e
  observed=$(git -C "$MX" grep -n -E "$pat" "$MX_SNAPSHOT" -- "${paths[@]}" 2>/dev/null)
  rc=$?
  set -e
  if [[ "$rc" -eq 1 ]]; then
    observed="(no match)"; verdict="PASS: absent (recursive)"
  elif [[ "$rc" -eq 0 ]]; then
    observed=$(printf '%s' "$observed" | head -1 | cut -c1-140 | sed 's/|/\\|/g')
    verdict="FAIL: unexpected present"; FAIL=$((FAIL + 1))
  else
    observed="(git grep error rc=$rc)"; verdict="FAIL: grep error"; FAIL=$((FAIL + 1))
  fi
  printf '| %d | %s | MX | `(recursive)` | `%s` | `%s` | %s | `%s` | %s |\n' \
    "$N" "$label" "$(esc "$pat")" "$observed" "$verdict" "$(esc "$cmd")" \
    "recursive absence over python/sglang/srt + python/sglang/kernels/ops"
}

echo "# Verification log — nv→metax operator gap audit"
echo
echo "Generated by \`docs/verify_claims.sh\` against the pinned revisions: NV"
echo "\`$NV_PIN\` and MX snapshot \`$MX_SNAPSHOT\` (parent \`$MX_BASE\`), both"
echo "read with \`git show\`. The shared working trees may move; that is recorded"
echo "in \`docs/evidence_index.md\` as an external observation and is not gated."
echo "Every row records the exact input command, the observed line, and the"
echo "verdict. \`PASS: found\` means the exact symbol is present (line numbers"
echo "may drift; function names are authoritative); \`PASS: absent\` means the"
echo "grep found nothing, matching the audit's absence claim; \`FAIL\` means the"
echo "claim did not reproduce."
echo
echo "Recorded at (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo
echo "| # | claim area | tree | file | pattern | observed | verdict | command | note |"
echo "|---|---|---|---|---|---|---|---|---|"

echo "### GAP-MOE-01 — fuse weighted top-k sum into the down-GEMM epilogue"
ck "GAP-MOE-01" NV "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 'FUSE_SUM_ALL_REDUCE: tl.constexpr' present "dossier §3 NV switch"
ck "GAP-MOE-01" NV "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 'offs_token_out = offs_token // ROUTER_TOPK' present "dossier §3 epilogue"
ck "GAP-MOE-01" NV "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 'tl\.atomic_add\(c_ptrs, accumulator' present "dossier §3 atomic epilogue"
ck "GAP-MOE-01" NV "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 'FUSE_SUM_ALL_REDUCE=fuse_sum_all_reduce' present "dossier §3 launcher"
ckrange "GAP-MOE-01" NV "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 1263 1345 'def moe_sum_reduce_triton' present "dossier §3 fallback reduce"
ck "GAP-MOE-01" NV "python/sglang/kernels/ops/moe/moe_finalize_fuse_shared.py" 'def moe_finalize_fuse_shared' present "matrix §1 separate fused finalize form"
ckrange "GAP-MOE-01" NV "python/sglang/kernels/ops/moe/moe_finalize_fuse_shared.py" 33 83 'def moe_finalize_fuse_shared' present "dossier §3 finalize range 33-83"
ck "GAP-MOE-01" MX "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 'enable_fused_moe_sum_all_reduce' present "dossier §2.1 flag"
ck "GAP-MOE-01" MX "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 'moe_sum_reduce\(' present "dossier §2.1 deployed reduce call"
ck "GAP-MOE-01" MX "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 'enable_mctlass_fused_moe_python_api' present "dossier §2.1 mctlass branch"
ckrange "GAP-MOE-01" MX "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 165 172 'enable_mctlass_fused_moe_python_api' present "dossier §2.1 mctlass gate range"
ck "GAP-MOE-01" MX "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 'def _use_moe_sum_reduce_torch_compile' present "dossier §2.1 fallback predicate"
ck "GAP-MOE-01" MX "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 'return num_tokens <= 32' present "dossier §2.1 M>32 reduce fallback"
ckrange "GAP-MOE-01" MX "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 690 696 'use_symmetric_memory' present "dossier §7 symmetric-memory output"
ckrange "GAP-MOE-01" MX "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 1109 1118 'out_slice\.zero_\(\)' present "dossier §7 zero-init contract"
ck "GAP-MOE-01" MX "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 'mctlass_output_supported = \(' present "dossier §2.1 support predicate"
ckcount "GAP-MOE-01" MX "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 'mctlass_output_supported' 1 "dossier §2.1 'not consumed anywhere' claim"
ckrange "GAP-MOE-01" MX "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 1022 1080 'gemm\(' present "dossier §2.1 W4A8 branch calls gemm"
ckrange "GAP-MOE-01" MX "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 1022 1080 'sorted_token_ids' present "dossier §2.1 sorted-token layout"
ckrange "GAP-MOE-01" MX "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 718 724 'elif FUSE_SUM_ALL_REDUCE' present "metax own Triton epilogue (equivalent under another name)"
ckrange "GAP-MOE-01" MX "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py" 1275 1282 'FUSE_SUM_ALL_REDUCE=fuse_sum_all_reduce' present "metax Triton launcher"
ck "GAP-MOE-01" MX "python/sglang/srt/arg_groups/fields/exec_.py" 'enable_fused_moe_sum_all_reduce' present "flag default OFF (MX)"
ck "GAP-MOE-01" NV "python/sglang/srt/arg_groups/fields/exec_.py" 'enable_fused_moe_sum_all_reduce' present "NV default also OFF"
ckrange "GAP-MOE-01" NV "python/sglang/srt/arg_groups/fields/exec_.py" 981 987 'enable_fused_moe_sum_all_reduce' present "NV flag range 981-983"
ck "GAP-MOE-01" MC "op/sglang/csrc/moe/moe_sum_reduce.cu" 'moe_sum_reduce_kernel' present "deployed AOT reduce identity"
ck "GAP-MOE-01" MC "op/sglang/csrc/moe/moe_sum_reduce.cu" 'BF16Vec8' present "128-bit load family"

echo "### Near-miss rejections (matrix §1 notes)"
ck "near-miss" NV "python/sglang/kernels/ops/moe/moe_align.py" 'write_inactive_prefix_count' present "EP/DeepEP-only arg"
ck "near-miss" NV "python/sglang/kernels/ops/moe/dsv4.py" 'mask_topk_ids_to_int64' present "SAIL-only op"
ck "near-miss" NV "python/sglang/srt/hardware_backend/sail/moe/topk_ids.py" 'mask_topk_ids_to_int64' present "SAIL backend caller"
ck "near-miss" NV "python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py" 'moe_finalize_fuse_shared' present "trtllm-only finalize"
ck "near-miss" NV "python/sglang/kernels/ops/attention/dsv4/wo_a.py" 'n_local_groups' present "wo_a groups=4"
ck "near-miss" NV "python/sglang/kernels/ops/attention/dsv4/kv_layout.py" 'V41_NEW' present "NV interleaved KV layout"
ck "near-miss" MX "python/sglang/kernels/ops/attention/dsv4/kv_layout.py" 'V41_INT8' present "MX own layout"
ck "near-miss" MX "python/sglang/srt/models/deepseek_v4.py" '\(self\.n_local_groups, self\.o_lora_rank\) == \(2, 1024\)' present "deployed wo_a uses 2 groups"
ckrange "near-miss" NV "python/sglang/srt/layers/moe/topk.py" 2237 2264 'SGLANG_K3_RADIX4_TOPK' present "NV radix4 is the AITER branch, env-gated"
ckrange "near-miss" NV "python/sglang/srt/layers/moe/topk.py" 2121 2136 'num_expert_group > 1' present "NV warp is gated to grouped routing"
ck "near-miss" MX "python/sglang/srt/models/deepseek_v2.py" 'use_grouped_topk=False' present "DSV4.1 ungrouped routing"
ck "near-miss" MX "python/sglang/srt/configs/deepseek_v4.py" 'sqrtsoftplus' present "deployed scoring_func"
ck "near-miss" MX "python/sglang/srt/layers/moe/topk.py" 'biased_topk_jit_kernel_impl' present "deployed topk impl"
ck "near-miss" MX "python/sglang/srt/layers/moe/topk.py" 'moe_fused_gate' present "router call"
ck "near-miss" MX "python/sglang/kernels/ops/moe/moe_fused_gate.py" 'vals2 = tl\.where\(vals >= top1' present "MX comparator drops all ties"
ck "near-miss" NV "python/sglang/kernels/ops/moe/moe_fused_gate.py" 'vals == top1' present "NV tied-max: drop only first copy"
ckrange "near-miss" MX "python/sglang/kernels/ops/moe/moe_fused_gate.py" 360 376 'sqrtsoftplus' present "docstring scoring_func"

echo "### GAP-IDX-01 — candidate-only consume scoring"
ck "GAP-IDX-01" NV "python/sglang/kernels/ops/attention/dsv4/candidate_scores.py" 'def _candidate_matmul' present "dossier §2.2"
ck "GAP-IDX-01" NV "python/sglang/kernels/ops/attention/dsv4/candidate_scores.py" 'def _mask_scores' present "dossier §2.2"
ckrange "GAP-IDX-01" NV "python/sglang/kernels/ops/attention/dsv4/candidate_scores.py" 80 90 'candidate_width \* 2 <= lc' present "dossier §2.2 gate"
ck "GAP-IDX-01" NV "python/sglang/kernels/ops/attention/dsv4/candidate_scores.py" 'def candidate_scores' present "entry"
ck "GAP-IDX-01" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py" 'def _score_chunks' present "call site"
ckrange "GAP-IDX-01" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py" 473 513 'candidate_only' present "dossier §2.2 call-site range"
ckrange "GAP-IDX-01" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py" 392 398 'candidate_only' present "ChunkScores.candidate_only"
ckrange "GAP-IDX-01" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py" 403 415 'candidate_blocks' present "prefill_requests candidate_blocks arg"
ck "GAP-IDX-01" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'def _consume_prefill_blocks' present "NV int8 consume (full width)"
ck "GAP-IDX-01" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'def _consume_tile_blocks' present "NV selection tile"
ckrange "GAP-IDX-01" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 493 518 'def _consume_prefill_blocks' present "dossier §1 NV full-width consume"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'def consume_prefill' present "dossier §2.1 entry"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'def _deep_gemm_consume_prefill' present "dossier §2.1"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'def _consume_prefill_blocks' present "deployed consume"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'score_tiles\(data, kv, width_align=block_size\)' present "full-width re-score"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'def _consume_tile_blocks' present "selection tile"
ckrange "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 468 495 'topk_among_blocks\(' present "dossier §2.1 selection call"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'def _publish_tile_blocks' present "P0c publish"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py" 'def score_tiles' present "score entry"
ckrange "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py" 301 316 'budget_bytes=_DEEP_GEMM_SCORE_BUDGET_BYTES' present "score_tiles budget pass-through"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py" '_DEEP_GEMM_SCORE_BUDGET_BYTES' present "score budget constant (dossier citation corrected)"
ck "GAP-IDX-01" MX "python/sglang/kernels/ops/attention/dsv4/index_logits.py" 'def flat_index_logits_tiles' present "score kernel wrapper"
ckrange "GAP-IDX-01" MX "python/sglang/kernels/ops/attention/dsv4/index_logits.py" 95 95 'from deep_gemm import int8_mqa_logits' present "dossier §2.1 import site"
ckrange "GAP-IDX-01" MX "python/sglang/kernels/ops/attention/dsv4/index_logits.py" 121 121 'int8_mqa_logits\(' present "dossier §2.1 DeepGEMM call"
ck "GAP-IDX-01" MX "python/sglang/kernels/ops/attention/dsv4/candidate_table.py" 'CANDIDATE_BLOCK_SIZE' present "block_size=8"
ck "GAP-IDX-01" MX "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py" 'def topk_among_blocks' present "P1-owned selection"
ckrange "GAP-IDX-01" NV "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py" 210 293 'def _radix_select_candidate_ids' present "matrix §1 NV radix select"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py" 'class FullTopKIndexer' present "MX full top-k surface"
ck "GAP-IDX-01" MX "python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py" 'def topk_decode' present "MX decode top-k entry"

echo "### OWNED directions (matrix §2)"
ck "OWNED qk_norm_rope" NV "python/sglang/kernels/ops/attention/dsv4/norm_rope.py" 'def fused_q_norm_rope' present "candidate_006/007 surface"
ck "OWNED qk_norm_rope" NV "python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py" 'def fused_qk_norm_rope_swa_store' present "NV fused store entry"
ck "OWNED qk_norm_rope" MX "python/sglang/kernels/ops/attention/dsv4/elementwise.py" 'def fused_q_norm_rope' present "deployed equivalent"
ckrange "OWNED qk_norm_rope" MX "python/sglang/srt/models/deepseek_v4.py" 1416 1420 'def _normalize_q_lora' present "model q-norm site"
ckrange "OWNED qk_norm_rope" MX "python/sglang/srt/models/deepseek_v4.py" 1478 1503 'fused_q_norm_rope\(' present "model fused call"
ck "OWNED indexer_mask_topk" NV "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py" 'def select_candidate_block_ids' present "NV radix select"
ck "OWNED indexer_mask_topk" NV "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py" 'do_not_specialize' present "specialization hygiene"
ck "OWNED indexer_mask_topk" MX "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py" 'def select_candidate_block_mask' present "MX mask select"
ck "OWNED indexer_mask_topk" MX "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py" 'def _mask_candidate_scores_kernel' present "MX mask kernel"
ck "OWNED indexer_mask_topk" MX "python/sglang/kernels/ops/attention/dsv4/candidate_blocks.py" 'do_not_specialize' absent "MX selection lacks NV specialization hygiene (GAP-HYG-01)"
ck "OWNED rmsnorm_quant_prefill" NV "python/sglang/kernels/ops/quantization/int8_kernel.py" 'def _per_token_quant_int8' present "NV per-token quant"
ck "OWNED rmsnorm_quant_prefill" NV "python/sglang/kernels/ops/layernorm/fused_rmsnorm.py" 'def fused_rmsnorm' present "NV fused RMSNorm"
ckrange "OWNED rmsnorm_quant_prefill" NV "python/sglang/kernels/ops/moe/dsv4.py" 189 213 'def silu_and_mul_masked_post_quant' present "NV MoE masked post-quant"
ck "OWNED rmsnorm_quant_prefill" MX "python/sglang/kernels/ops/quantization/int8_kernel.py" '_per_token_quant_int8_multirow' present "MX multirow (ahead)"
ck "OWNED rmsnorm_quant_prefill" MX "python/sglang/srt/environ.py" 'MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL' present "prefill fusion flag"
ck "OWNED rmsnorm_quant_prefill" MX "python/sglang/kernels/ops/moe/dsv4.py" 'silu_and_mul_clamp' present "MX MoE act/quant (ahead)"
ck "OWNED rmsnorm_quant_prefill" MX "python/sglang/kernels/ops/moe/dsv4.py" 'silu_and_mul_contig_post_quant' present "MX masked post-quant"
ckrange "OWNED rmsnorm_quant_prefill" MX "python/sglang/srt/models/deepseek_v4.py" 2905 2916 'MX_ENABLE_FUSE_RMSNORM_QUANT_PREFILL' present "model flag site"
ck "OWNED indexer_score_stream" NV "python/sglang/kernels/ops/attention/dsv4/index_score_reduce.py" 'def fused_head_scores' present "NV fused head scores"
ck "OWNED indexer_score_stream" NV "python/sglang/kernels/ops/attention/dsv4/index_score_reduce.py" 'def reduce_head_scores' present "NV head-score reduce"
ck "OWNED indexer_score_stream" MX "python/sglang/kernels/ops/attention/dsv4/index_score_reduce.py" 'fused_head_scores' absent "MX has no equivalent"
ckgrep_empty "OWNED indexer_score_stream" 'index_score_reduce|fused_head_scores' python/sglang/srt python/sglang/kernels/ops
ck "OWNED indexer_score_stream" NV "python/sglang/kernels/ops/attention/dsa/indexer_k.py" 'def fused_k_indexer_norm_rope' present "matrix §2 indexer_k surface"
ck "OWNED indexer_score_stream" NV "python/sglang/kernels/ops/attention/dsa/index_k_norm_store.py" 'def index_k_norm_store' present "matrix §2 index-K norm+store"
ck "GAP-HYG-01" NV "python/sglang/srt/layers/attention/dsv4/indexer.py" '_arange_buffers' present "NV doubling buffer (matrix §1 rank 4)"
ck "near-miss" MX "python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py" 'moe_finalize_fuse_shared\(' present "MX trtllm-only finalize call"
ck "near-miss" MX "python/sglang/kernels/ops/attention/dsv4/wo_a.py" 'GROUPS = 2' present "MX wo_a hardcodes 2 groups (deployed)"
ck "GAP-GRAPH-01" NV "python/sglang/srt/layers/attention/deepseek_v4_backend.py" 'def _use_dsv4_cutedsl_h16_forward' present "NV replay-tail backend surface"
ck "OWNED prefill_sparse_attn" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 'def _consume_tile_blocks' present "NV P1 consume tile"
ckrange "OWNED prefill_sparse_attn" NV "python/sglang/srt/layers/attention/dsv4/v41_indexer/dense_blocks.py" 520 545 'def _consume_tile_blocks' present "NV consume-tile range 520-545"
ck "OWNED decode_attn" NV "python/sglang/kernels/ops/attention/dsv4/decode_attention_sm100.py" 'def swapab_attention' present "NV decode attention surface"
ck "OWNED decode_attn" NV "python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py" 'def _paged_decode_fused_kernel' present "NV unified paged decode"
ck "OWNED decode_attn" MX "python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py" 'def _paged_decode_fused_kernel' present "MX fused decode (line 260)"
ck "OWNED decode_attn" MX "python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py" 'def _paged_decode_split_kernel' present "MX split decode (line 412)"
ck "OWNED decode_attn" MX "python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py" 'def _paged_decode_reduce_kernel' present "MX reduce decode (line 556)"
ck "OWNED mhc_pre" NV "python/sglang/kernels/ops/layernorm/mhc.py" 'def mhc_pre_big_fuse_tilelang' present "NV mHC pre tilelang"
ck "OWNED mhc_pre" NV "python/sglang/kernels/ops/layernorm/mhc_pre_batch_invariant.py" 'def mhc_pre_batch_invariant' present "NV batch-invariant pre"
ckrange "OWNED mhc_pre" NV "python/sglang/kernels/ops/layernorm/mhc_post_combine_norm_decode.py" 118 125 'def mhc_post_combine_norm_decode' present "NV post+combine+norm (line 121)"
ck "OWNED mhc_pre" MX "python/sglang/kernels/ops/layernorm/mhc.py" 'def mhc_pre_big_fuse_tilelang' present "MX mHC pre tilelang"
ck "OWNED mhc_pre" MX "python/sglang/kernels/ops/layernorm/mhc.py" 'def mhc_pre\(' present "MX mhc_pre"
ck "OWNED mhc_pre" MX "python/sglang/kernels/ops/layernorm/mhc.py" 'def mhc_post_tilelang' present "MX mHC post"
ck "OWNED mhc_pre" MX "python/sglang/kernels/ops/layernorm/mhc_pre_candidate.py" 'def mhc_pre_candidate' present "MX candidate module"
ck "OWNED mhc_pre" MX "python/sglang/kernels/ops/layernorm/mhc_post_candidate.py" 'def supports' present "MX post candidate"
ckrange "OWNED mhc_pre" MX "python/sglang/srt/models/deepseek_v4_mhc.py" 445 452 'mhc_pre_candidate\(' present "model candidate call"
ck "OWNED comm_overlap" NV "python/sglang/kernels/ops/communication/all_reduce.py" 'TWO_SHOT_PUSH' present "NV two-shot push"
ck "OWNED comm_overlap" NV "python/sglang/kernels/ops/communication/all_reduce.py" 'default_blocks' present "NV push-plane launch width"
ck "OWNED comm_overlap" MX "python/sglang/kernels/ops/communication/all_reduce.py" 'TWO_SHOT_PUSH' absent "MX one-shot push"
ck "OWNED comm_overlap" MX "python/sglang/kernels/ops/communication/all_reduce_fusion.py" 'def register_comm' present "MX fused finalize + AR"
ck "OWNED comm_overlap" MX "python/sglang/kernels/ops/communication/all_reduce_fusion.py" 'fits_push_slot' present "MX push-plane predicate"

echo "### Checked-equivalent / hygiene (matrix §4, §1 ranks 3-5)"
ckdiff "§4 identical" "python/sglang/kernels/ops/moe/gate_topk.py" SAME "diff = 0"
ckdiff "§4 identical" "python/sglang/kernels/ops/moe/shared_expert_gate.py" SAME "diff = 0"
ckdiff "§4 identical" "python/sglang/kernels/ops/moe/shuffle_rows_with_scales.py" SAME "diff = 0"
ckdiff "§4 identical" "python/sglang/kernels/ops/moe/deepep_waterfill_kernels.py" SAME "diff = 0"
ckdiff "§4 identical" "python/sglang/kernels/ops/attention/dsv4/low_ratio_compress.py" SAME "diff = 0"
ckdiff "§4 identical" "python/sglang/kernels/ops/attention/dsv4/kv_norm_rope_store.py" SAME "diff = 0"
ckdiff "§4 identical" "python/sglang/kernels/ops/layernorm/fused_eh_norm.py" SAME "diff = 0"
ckdiff "§4 identical" "python/sglang/kernels/ops/communication/all_reduce_mhc_hip.py" SAME "diff = 0"
ck "equiv metadata" NV "python/sglang/kernels/ops/attention/dsv4/attn_metadata_kernels.py" '^class ExpandPrefillCausally:' present "NV metadata kernels (exact class)"
ck "equiv metadata" MX "python/sglang/kernels/ops/attention/dsv4_attn_metadata_kernels.py" '^class ExpandPrefillCausally:' present "MX metadata kernels (exact class)"
ck "equiv online c128" NV "python/sglang/kernels/ops/attention/dsv4/online_c128_mtp.py" 'def online_c128_mtp_write_prefix_states' present "NV free functions"
ck "equiv online c128" MX "python/sglang/kernels/ops/attention/dsv4/online_c128_mtp.py" 'class OnlineC128MTPController' present "MX controller (ahead)"
ck "equiv compress" NV "python/sglang/kernels/ops/attention/dsv4/compress.py" 'def _jit_compress_norm_rope_module' present "NV compress plan"
ck "equiv compress" MX "python/sglang/kernels/ops/attention/dsv4/compress.py" 'fused_norm_rope_v2_maca' present "MX MACA-specific v2"
ck "equiv compressor_v2" NV "python/sglang/srt/layers/attention/dsv4/compressor_v2.py" 'class CompressorBackendMixin' present "NV compressor_v2 (path corrected)"
ck "equiv compressor_v2" MX "python/sglang/srt/layers/attention/dsv4/compressor_v2.py" 'class CompressorBackendMixin' present "MX compressor_v2 (path corrected)"
ck "equiv compress_v2.h" NV "python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/compress_v2.cuh" 'struct alignas\((16|8)\) (DecodePlan|CompressPlan|WritePlan)' present "NV compress_v2.cuh plan structs"
ck "equiv norm" NV "python/sglang/kernels/ops/layernorm/norm.py" 'class RMSNormMode' present "NV schedule/mode"
ck "equiv norm" MX "python/sglang/kernels/ops/layernorm/norm.py" 'RMSNormWarpKernel' present "MX vendor JIT classes"
ck "equiv quant" NV "python/sglang/kernels/ops/quantization/per_token_group_quant.py" 'def _per_token_group_quant_custom_op' present "NV group quant"
ck "equiv quant" MX "python/sglang/kernels/ops/quantization/per_token_group_quant.py" 'def _per_token_group_quant_custom_op' present "MX group quant"
ck "GAP-MOE-02" NV "python/sglang/kernels/ops/moe/fill_padded_rows.py" '_use_strided' present "NV strided branch"
ck "GAP-MOE-02" MX "python/sglang/kernels/ops/moe/fill_padded_rows.py" '_use_strided' absent "MX one-program-per-row"
ck "GAP-HYG-01" NV "python/sglang/srt/environ.py" 'LARGE_PREFILL_SCORE_BUDGET' present "NV score budget env"
ck "GAP-HYG-01" MX "python/sglang/srt/layers/attention/dsv4/indexer.py" '_arange_cache' present "MX unbounded cache"
ck "GAP-GRAPH-01" NV "python/sglang/srt/models/deepseek_v4_replay_tail.py" 'def in_replay_tail_graph' present "NV replay tail"
ck "GAP-GRAPH-01" MX "python/sglang/srt/models/deepseek_v4_replay_tail.py" 'decode_projection_overlap|replay_tail' absent "MX has no replay tail / projection overlap"
ck "GAP-GRAPH-01" MX "python/sglang/srt/environ.py" 'DECODER_TAIL_GRAPH' absent "MX has no tail-graph env"
ck "GAP-SCHED-01" NV "python/sglang/srt/managers/scheduler_components/dp_attn.py" 'use_all_reduce' present "NV scheduler-side sync"
ckrange "GAP-SCHED-01" NV "python/sglang/srt/managers/scheduler_components/dp_attn.py" 288 300 'torch\.distributed\.all_reduce' present "NV gloo all-reduce path"
ck "GAP-SCHED-01" NV "python/sglang/srt/managers/cache_controller.py" 'backend="gloo"' present "NV dedicated gloo group"
ck "GAP-SCHED-01" NV "python/sglang/srt/managers/cache_controller.py" 'def _all_reduce' present "NV cache-controller reduce"
ck "GAP-SCHED-01" MX "python/sglang/srt/managers/scheduler_components/dp_attn.py" 'use_all_reduce' present "MX scheduler-side sync"
ckrange "GAP-SCHED-01" MX "python/sglang/srt/managers/scheduler_components/dp_attn.py" 219 234 'torch\.distributed\.all_reduce' present "MX gloo all-reduce path"
ck "GAP-SCHED-01" MX "python/sglang/srt/managers/cache_controller.py" 'backend="gloo"' present "MX dedicated gloo group"
ck "GAP-SCHED-01" MX "python/sglang/srt/managers/cache_controller.py" 'def _all_reduce' present "MX cache-controller reduce"

echo "### §3 prior-evidence rows (already closed/escalated)"
ckfile "§3 moe-gemm" "${KDA_TASKS_ROOT}/moe-gemm-c550/STATUS.md" 'Gate 2 NEGATIVE' present "prior task closed negative"
ckfile "§3 moe-gemm" "${KDA_TASKS_ROOT}/moe-gemm-c550/docs/escalation_proposal.md" 'Option \(b\): preferred' present "escalation proposal"
ckfile "§3 router-fuse" "${KDA_TASKS_ROOT}/router-fuse-v2-c550/candidates.jsonl" 'candidate_000' present "candidate record"
ckfile "§3 mhc-post-v2" "${KDA_TASKS_ROOT}/mhc-post-v2-c550/STATUS.md" 'S=1\.074x' present "measured reject"
ckfile "§3 int8-quant" "${KDA_TASKS_ROOT}/int8-quant-c550/STATUS.md" '1\.496' present "kept candidate"
ckfile "§3 int8-quant-v2" "${KDA_TASKS_ROOT}/int8-quant-v2-c550/STATUS.md" 'Gate 1 PASS' present "STATUS verdict; e2e estimate 0.40-0.46% is from report §12.26"
ckfile "§3 hc-combine-norm" "${KDA_TASKS_ROOT}/hc-combine-norm-c550/STATUS.md" 'STOPPED' present "no landing point"
ckfile "§3 draft-fusion" "${KDA_TASKS_ROOT}/draft-fusion-c550/STATUS.md" 'REJECT' present "preliminary reject"
ckfile "§3 prefill-kv-reuse" "${KDA_TASKS_ROOT}/prefill-compressed-kv-reuse-c550/STATUS.md" 'WITHDRAWN' present "withdrawn (CP-gated)"

echo "### Round-7 addition — GAP-MOE-01 bf16 atomic target"
ck "GAP-MOE-01" NV "python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py" 'out_hidden_states = torch\.empty_like\(hidden_states\)' present "dossier §3 bf16 atomic target; appended after §3 so existing check numbers stay stable"

echo
echo "## Summary"
echo
echo "- Checks run: $N"
echo "- Failures: $FAIL"
echo
if [[ "$FAIL" -eq 0 ]]; then
  echo "All re-checked claims reproduced (symbol presence/absence as cited)."
else
  echo "Some claims did not reproduce; see FAIL rows above and reconcile with"
  echo "the matrix/dossiers before relying on them."
  exit 1
fi
echo
echo "## Drift and reconciliation"
echo
echo "| item | cited form | observed in pinned tree | action |"
echo "|---|---|---|---|"
echo "| MX score-budget accounting | \`_prefill_score_budget_bytes\`, \`scoring.py:370-401\` | symbol absent; actual constant \`_DEEP_GEMM_SCORE_BUDGET_BYTES\` at \`scoring.py:46\`, passed at \`:314\`; TODO at \`:44-45\` | dossier §6 citation corrected |"
echo "| MX wo_a guard | \`(n_local_groups, o_lora_rank) == (2, 1024)\` | present at \`deepseek_v4.py:1350\` with \`self.\` prefixes | no doc change; check pattern corrected |"
echo "| NV tied-max correction | \`vals >= top1\` | NV uses \`vals == top1\` + first-copy drop (\`moe_fused_gate.py:179-181\`); MX uses \`vals >= top1\` (\`:245\`) | no doc change; NV/MX contrast checks added |"
echo "| NV tree advance after Round 0 | cited \`03f956ea\` working tree | shared tree pulled to \`$(git -C "$NV" rev-parse --short HEAD)\` at \`2026-12-14 15:46:13 +0800\`; NV checks read \`git show 03f956ea:<path>\` | evidence re-pinned; external pull recorded (not this task's write) |"
echo "| MX live tree moved during the audit | cited \`a5817cbe\` working tree | external WIP snapshot \`c6d3d9efa\` (parent \`a5817cbe\`) at 16:20:14; live checkout/cherry-pick continued to \`$(git -C "$MX" rev-parse --short HEAD)\` on \`$(git -C "$MX" rev-parse --abbrev-ref HEAD)\` | all MX evidence now reads \`git show c6d3d9efa:<path>\`; live tree is an external observation, not a gate |"
echo "| compressor_v2 citation | \`kernels/ops/attention/dsv4/compressor_v2.py\` | actual path \`srt/layers/attention/dsv4/compressor_v2.py\`; the JIT header is \`kernels/jit/include/sgl_kernel/deepseek_v4/compress_v2.cuh\` | matrix §4 path corrected |"
echo
echo "No tautological \`def \`/\`class \` patterns are used; every check names an"
echo "exact symbol or an exact import/call site. Line numbers can drift as the"
echo "shared MX tree is edited; the per-file sha256 in \`docs/evidence_index.md\`"
echo "pins the content read here."
