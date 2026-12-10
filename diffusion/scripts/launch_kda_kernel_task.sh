#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/launch_kda_kernel_task.sh <kernel-task-dir> [extra claude args...]

Creates a task-owned git worktree, enters the kernel task directory inside that
worktree, and launches Claude Code with CLAUDE_PROJECT_DIR set to the kernel
directory so official Humanize hooks stay local to that task's .humanize state.

Environment overrides:
  KDA_BASE_BRANCH       Base branch/ref for the worktree
                        (default: current checkout branch, or HEAD if detached)
  KDA_WORKTREE_BASE     Parent directory for generated worktrees
                        (default: ../KDA-Pilot-worktrees next to this repo)
  KDA_RUN_ID            Run suffix (default: timestamp-pid)
  KDA_BRANCH            Exact branch name to create
  KDA_BRANCH_PREFIX     Branch prefix when KDA_BRANCH is unset (default: kda)
  KDA_REVIEW_BASE       Exact local branch name to create for RLCR review base
  KDA_REVIEW_BASE_PREFIX
                        Review-base branch prefix when KDA_REVIEW_BASE is unset
                        (default: kda-base)
  KDA_WORKTREE_ROOT     Exact worktree path to create
  CLAUDE_BIN            Claude executable (default: claude)
  CLAUDE_MODEL          Claude model flag value (default: opus)
  CLAUDE_EFFORT         Claude effort flag value (default: max)
  KDA_BASH_BIN          Bash used for KDA-Pilot launch + spawned Claude hooks.
                        Must survive empty-array expansion under set -u
                        (default: first usable bash from PATH, Homebrew paths).
  KDA_LAUNCHER_NAME     Friendly launcher/task-card name, normally set by
                        scripts/launch_kernels/kXX_*.sh
  KDA_TASK_LABEL        Override the friendly label used for branch/worktree names
  KDA_GPU_ID            Optional explicit remote GPU id to pin.
                        Leave unset to let the task autonomously select a
                        completely idle GPU on the matching remote host.
  KDA_BOOTSTRAP_DRAFT=0 Skip automatic .humanize/kernel-agent/draft.md creation
  KDA_NO_CLAUDE=1       Create the worktree and print commands without launching Claude
  IS_SANDBOX            Forwarded to the spawned Claude process (default: 1).
                        Required for Claude/Codex sessions that may run under a
                        root user inside Docker.
  HUMANIZE_CODEX_BYPASS_SANDBOX
                        Forwarded to the spawned Claude process (default: true).
                        Lets Codex inside the RLCR loop skip its per-call sandbox /
                        approval prompts. Set to anything other than true|1 to
                        re-enable the sandbox; only safe to leave on for trusted
                        dev environments (the worktree is task-isolated already).
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

TASK_DIR="${1%/}"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR" && git rev-parse --show-toplevel)"
if [[ -n "${KDA_BASE_BRANCH:-}" ]]; then
  BASE_BRANCH="$KDA_BASE_BRANCH"
else
  BASE_BRANCH="$(
    git -C "$REPO_ROOT" symbolic-ref --quiet --short HEAD ||
      git -C "$REPO_ROOT" rev-parse --verify HEAD
  )"
fi
DEFAULT_WORKTREE_BASE="$(cd "$REPO_ROOT/.." && pwd)/KDA-Pilot-worktrees"
WORKTREE_BASE="${KDA_WORKTREE_BASE:-$DEFAULT_WORKTREE_BASE}"
RUN_ID="${KDA_RUN_ID:-$(date +%Y%m%d-%H%M%S)-$$}"
TASK_SLUG="${TASK_DIR##*/}"
LAUNCHER_NAME="${KDA_LAUNCHER_NAME:-direct}"
TASK_LABEL="${KDA_TASK_LABEL:-${LAUNCHER_NAME%.sh}}"
if [[ "$TASK_LABEL" == "direct" || -z "$TASK_LABEL" ]]; then
  TASK_LABEL="$TASK_SLUG"
fi
BRANCH_PREFIX="${KDA_BRANCH_PREFIX:-kda}"
BRANCH="${KDA_BRANCH:-${BRANCH_PREFIX}/${TASK_LABEL}-${RUN_ID}}"
REVIEW_BASE_PREFIX="${KDA_REVIEW_BASE_PREFIX:-kda-base}"
REVIEW_BASE="${KDA_REVIEW_BASE:-${REVIEW_BASE_PREFIX}/${TASK_LABEL}-${RUN_ID}}"
WORKTREE_ROOT="${KDA_WORKTREE_ROOT:-${WORKTREE_BASE}/${TASK_LABEL}-${RUN_ID}}"
CLAUDE_BIN="${CLAUDE_BIN:-claude}"
CLAUDE_MODEL="${CLAUDE_MODEL:-opus}"
CLAUDE_EFFORT="${CLAUDE_EFFORT:-max}"

# diffusion has no config.toml arch path: the slug prefix is the ONLY arch
# signal here. A new chip that is not listed below silently falls through to
# the generic "target" label and host hint.
IS_METAX=0
case "$TASK_SLUG" in
  b200_*)
    TARGET_GPU_LABEL="B200"
    # Keep B200 runners behind the public community alias; do not embed internal hostnames.
    REMOTE_HOST_HINT="ion-b200"
    ;;
  h200_*)
    TARGET_GPU_LABEL="H200"
    REMOTE_HOST_HINT="ion8-h200 or ion9-h200"
    ;;
  c500_*)
    TARGET_GPU_LABEL="C500"
    # Same convention as B200: no internal hostnames, IPs or container names.
    REMOTE_HOST_HINT="the MetaX MACA host and container named in the task prompt"
    IS_METAX=1
    ;;
  c550_*)
    TARGET_GPU_LABEL="C550"
    REMOTE_HOST_HINT="the MetaX MACA host and container named in the task prompt"
    IS_METAX=1
    ;;
  *)
    TARGET_GPU_LABEL="target"
    REMOTE_HOST_HINT="the task prompt's target host"
    ;;
esac

# Platform-specific draft blocks. The NVIDIA values are the original wording
# byte-for-byte; the MetaX branch replaces only what is factually wrong on MACA
# (nvidia-smi, NCU, the NVIDIA skill submodules, and the "resolve upstream
# SGLang main" baseline rule). Everything else in the draft is shared.
# The llm / diffusion / mega_kernel launchers are INDEPENDENT copies: this
# block is deliberately duplicated here, not sourced from a shared file.
SMI_TOOL="nvidia-smi"
PROFILER_LABEL="NCU"

RULES_BLOCK=$(cat <<EOF
- Read \`../../docs/standalone_diffusion_benchmark.md\` if it exists for this
  task. Its local-baseline and A/B benchmark rules are mandatory for diffusion
  kernels.
- Read \`../../docs/diffusion_kernel_rules.md\` and
  \`../../docs/diffusion_correctness_contract.md\` if they exist for this task.
  Their compile-flag, registration, correctness-grid, profiling, and completion
  rules are mandatory for diffusion kernels.
EOF
)

KNOWLEDGE_BLOCK=$(cat <<EOF
- Read \`${WORKTREE_ROOT}/external/KernelWiki/SKILL.md\` and
  \`${WORKTREE_ROOT}/external/ncu-report-skill/SKILL.md\` before implementation.
  The launcher auto-runs git submodule update --init --recursive in this
  worktree so these are checked out; if any SKILL.md is missing, re-run that
  command from the worktree root.
- Use KernelWiki for upstream design ideas and ncu-report-skill for
  evidence-backed kernel diagnosis when profiling would change the next edit.
EOF
)

# diffusion has no CUDA-only candidate rule of its own (it inherits one from
# diffusion_kernel_rules.md), so the NVIDIA value here is empty and the MetaX
# value carries the routing rule that replaces that inherited CUDA rule.
LANGUAGE_BLOCK=""

REFRESH_BLOCK=$(cat <<EOF
- In every RLCR iteration, refresh the context from the source prompt,
  diffusion rules, current benchmark/profile evidence, KernelWiki, and
  ncu-report-skill before choosing the next edit, profiling command, benchmark
  command, or no-go conclusion.
EOF
)

BASELINE_BLOCK=$(cat <<EOF
- For diffusion kernels, resolve the latest upstream SGLang \`main\` commit at
  baseline-recovery time and copy the relevant kernel source from that exact
  commit. Record the SGLang repository URL, branch, resolved commit SHA,
  resolution time, and copied files in \`docs/baseline_source.md\`.
EOF
)

PLAN_BASELINE_BLOCK=$(cat <<EOF
- Resolve upstream SGLang \`main\` to its latest commit, copy the matching
  baseline source into \`baseline/\`, and record upstream URL, branch, commit,
  resolution time, copied files, and local edits in
  \`docs/baseline_source.md\`.
EOF
)

PLAN_REFRESH_BLOCK=$(cat <<EOF
- At the start of every RLCR iteration, record the refreshed KernelWiki and
  ncu-report-skill context that affects the next edit or explain why no new
  query/profile is needed for that iteration.
EOF
)

if [[ "$IS_METAX" == "1" ]]; then
  SMI_TOOL="mx-smi"
  PROFILER_LABEL="MACA measurement"
  RULES_BLOCK=$(cat <<EOF
- Read \`../../docs/standalone_diffusion_benchmark.md\` if it exists for this
  task. Its local-baseline and A/B benchmark rules are platform-neutral and
  still mandatory for diffusion kernels.
- Read \`${WORKTREE_ROOT}/llm/docs/metax_kernel_optimization_rules.md\` before
  implementation. It REPLACES \`../../docs/diffusion_kernel_rules.md\` for this
  task: candidate routing, baseline provenance, device identity, build
  toolchain and measurement policy. Where the two conflict, the MetaX document
  wins.
- Read \`../../docs/diffusion_correctness_contract.md\` if it exists. Its
  correctness grid still applies, but the bitwise (\`torch.equal\`) rows are
  arch-sensitive: reduction order and instructions differ on MACA, so re-derive
  those expectations here instead of inheriting a B200/H200 verdict.
- The captured shape set and every baseline number in this task must come from
  a MetaX capture on the target ${TARGET_GPU_LABEL}. Do not reuse a B200/H200
  \`workloads.json\`, dispatch table, or promotion floor on MACA.
EOF
)
  KNOWLEDGE_BLOCK=$(cat <<EOF
- MetaX knowledge comes from MetaX-KernelWiki, referenced through
  \`KDA_METAX_WIKI_DIR\` (a local checkout) or
  https://github.com/Truth-Ke/MetaX-KernelWiki. It is NOT a submodule of this
  repo; do not run git submodule update for it. Query it with
  \`python3 "\$KDA_METAX_WIKI_DIR/scripts/query.py" --operator <op> --chip ${TASK_SLUG%%_*} --dtype <dtype> --strict\`
  and read pages with \`get_page.py <page-id> --summary\`. \`--strict\` exits 3 when
  nothing matches: that means stop searching that route, not widen the query.
- Record the wiki commit, pages consulted and APIs used. A wiki page is a lead,
  not evidence: compile and verify against the installed SDK before adopting.
- The NVIDIA \`external/\` skill submodules (KernelWiki, ncu-report-skill,
  warp-specialization-report-skill) do NOT apply to this task. NCU and
  warp-specialization clock() timelines do not exist on MACA.
EOF
)
  LANGUAGE_BLOCK=$(cat <<EOF
- IMPLEMENTATION LANGUAGE (MCTlass or mcTriton only): route by operator category.
  GEMM / Grouped GEMM / MoE GEMM -> MCTlassEx first, MCTlass Base only when Ex has
  no exact instantiated match. Norm / RoPE / Elementwise / Reduction / Layout /
  Copy / Concat -> mcTriton. Do not run a MCTlass API search for a non-GEMM
  operator. If the operator matches neither route, create NO candidate: keep the
  baseline and record why.
- Do NOT use TileLang-MACA, TileOPs-Metax, hand-written CUDA-C++ kernels,
  CuTe-DSL, \`torch.compile\`, or another vendor's kernel framework as the
  candidate. Existing CUDA-compatible .cu files in mcoplib are valid BASELINE
  source, not a third candidate route.
- mcTriton must be the container's MetaX wheel, never an upstream NVIDIA Triton
  wheel. Record the actual torch / triton / Python / MACA SDK combination.
- MCTlass availability must be proven, not assumed. A header declaration does
  not mean the binary instantiated that layout. Confirm which partial
  specialization was selected, that it compiled, that a GPU kernel actually
  launched, that the output was written, and that the output matches an
  independent reference. \`can_implement()\` and \`Status::kSuccess\` are NOT output
  checks.
- MEASUREMENT (MACA has no NCU): report TWO latency families and never merge
  them. Event latency is the same-stream event window normalized per call; wall
  latency includes Python dispatch, wrapper, launch and the end-of-window sync.
  WALL latency judges standalone operator call cost; event latency explains the
  kernel change. A candidate that wins on event but loses on wall because of
  Python dispatch overhead is a real result and must be reported as such.
  Record JIT compile time, autotune time and warmup separately from
  steady-state latency, and prove the candidate actually ran by recording the
  ACTUAL loaded .so path, not just the build output path.
EOF
)
  REFRESH_BLOCK=$(cat <<EOF
- In every RLCR iteration, refresh the context from the source prompt,
  the MetaX rules, current dual event/wall benchmark evidence, and
  MetaX-KernelWiki before choosing the next edit, profiling command, benchmark
  command, or no-go conclusion.
EOF
)
  BASELINE_BLOCK=$(cat <<EOF
- Baseline comes from the DEPLOYED MetaX call chain, not from upstream SGLang
  \`main\`. Trace model code -> sglang/diffusion layer -> registered custom op ->
  actual kernel library in the INSTALLED packages and record every hop. Then
  either copy the minimal source closure into \`baseline/\` (source baseline) or
  call the exact deployed API through a task-local adapter (binary/API
  baseline), and say which you used. Do not claim a source baseline while
  calling a prebuilt binary.
- Record in \`docs/baseline_source.md\`: image and SGLang-MetaX build string,
  baseline package and version, MACA SDK / KMD, PyTorch / Python / mcTriton /
  MCTlassEx versions, physical GPU id + PCI bus + UUID, the real operator call
  path, dispatch/fusion switches, baseline source file list, and the build
  target, compile command and loaded path actually used.
EOF
)
  PLAN_BASELINE_BLOCK=$(cat <<EOF
- Trace the deployed MetaX call chain in the installed packages, choose a
  source or binary/API baseline accordingly, and record the image, SGLang-MetaX
  build string, baseline package version, MACA SDK, toolchain versions, physical
  GPU identity, real call path and loaded .so path in
  \`docs/baseline_source.md\`.
EOF
)
  PLAN_REFRESH_BLOCK=$(cat <<EOF
- At the start of every RLCR iteration, record the refreshed MetaX-KernelWiki
  and dual event/wall benchmark context that affects the next edit or explain
  why no new query/profile is needed for that iteration.
EOF
)
fi

# Join the knowledge / language / refresh bullets into one interpolation point so
# an empty LANGUAGE_BLOCK (the NVIDIA case) adds no blank line to the draft.
PLATFORM_MID_BLOCK="$KNOWLEDGE_BLOCK"
if [[ -n "$LANGUAGE_BLOCK" ]]; then
  PLATFORM_MID_BLOCK="${PLATFORM_MID_BLOCK}
${LANGUAGE_BLOCK}"
fi
PLATFORM_MID_BLOCK="${PLATFORM_MID_BLOCK}
${REFRESH_BLOCK}"

# Optional pinned GPU. Leave KDA_GPU_ID unset for the default autonomous idle-GPU
# selection policy; set it only when the user explicitly wants a fixed GPU id.
GPU_PIN_DESC=""
if [[ -n "${KDA_GPU_ID:-}" ]]; then
  if [[ ! "$KDA_GPU_ID" =~ ^[0-9]+$ ]]; then
    echo "error: KDA_GPU_ID must be a non-negative integer GPU id: $KDA_GPU_ID" >&2
    exit 2
  fi
  GPU_PIN_DESC=" id=$KDA_GPU_ID"
fi

bash_is_kda_safe() {
  local candidate="$1"
  [[ -n "$candidate" && -x "$candidate" ]] || return 1
  "$candidate" -c 'set -euo pipefail; a=(); : "${a[@]}"; [[ ${BASH_VERSINFO[0]} -gt 3 ]]' >/dev/null 2>&1
}

find_kda_bash() {
  local candidate
  if [[ -n "${KDA_BASH_BIN:-}" ]]; then
    bash_is_kda_safe "$KDA_BASH_BIN" && printf '%s\n' "$KDA_BASH_BIN"
    return
  fi

  for candidate in "$(command -v bash 2>/dev/null || true)" /opt/homebrew/bin/bash /usr/local/bin/bash; do
    if bash_is_kda_safe "$candidate"; then
      printf '%s\n' "$candidate"
      return
    fi
  done
}

KDA_SELECTED_BASH="$(find_kda_bash || true)"
if [[ -z "$KDA_SELECTED_BASH" ]]; then
  echo "error: KDA-Pilot requires a modern bash for Humanize hooks; /bin/bash 3.2 is not supported" >&2
  echo "hint: install Homebrew bash and/or set KDA_BASH_BIN=/opt/homebrew/bin/bash" >&2
  exit 127
fi
KDA_SELECTED_BASH_DIR="$(cd "$(dirname "$KDA_SELECTED_BASH")" && pwd)"
KDA_LAUNCH_PATH="$KDA_SELECTED_BASH_DIR:$PATH"

if ! bash_is_kda_safe "$BASH"; then
  if [[ "${KDA_BASH_REEXECED:-}" == "1" ]]; then
    echo "error: failed to re-exec KDA-Pilot with safe bash: $KDA_SELECTED_BASH" >&2
    exit 127
  fi
  export KDA_BASH_REEXECED=1
  export KDA_BASH_BIN="$KDA_SELECTED_BASH"
  export PATH="$KDA_LAUNCH_PATH"
  exec "$KDA_SELECTED_BASH" "$0" "$TASK_DIR" "$@"
fi

if [[ "$TASK_DIR" = /* || "$TASK_DIR" == *".."* ]]; then
  echo "error: task dir must be repo-relative and must not contain '..': $TASK_DIR" >&2
  exit 2
fi

if [[ ! -d "$REPO_ROOT/$TASK_DIR" ]]; then
  echo "error: task dir does not exist in repo: $REPO_ROOT/$TASK_DIR" >&2
  exit 2
fi

if [[ "${KDA_NO_CLAUDE:-}" != "1" ]] && ! command -v "$CLAUDE_BIN" >/dev/null 2>&1; then
  echo "error: Claude executable not found: $CLAUDE_BIN" >&2
  exit 127
fi

if ! git -C "$REPO_ROOT" rev-parse --verify --quiet "$BASE_BRANCH" >/dev/null; then
  echo "error: base branch/ref not found: $BASE_BRANCH" >&2
  exit 2
fi

if ! git -C "$REPO_ROOT" cat-file -e "$BASE_BRANCH:$TASK_DIR" 2>/dev/null; then
  echo "error: base branch/ref does not contain task dir: $BASE_BRANCH:$TASK_DIR" >&2
  echo "hint: commit the kernel task folder or set KDA_BASE_BRANCH to a ref that contains it" >&2
  exit 2
fi

if [[ -e "$WORKTREE_ROOT" ]]; then
  echo "error: worktree path already exists: $WORKTREE_ROOT" >&2
  echo "hint: set KDA_RUN_ID or KDA_WORKTREE_ROOT to choose a fresh path" >&2
  exit 2
fi

if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$REVIEW_BASE"; then
  echo "error: review base branch already exists: $REVIEW_BASE" >&2
  echo "hint: set KDA_RUN_ID or KDA_REVIEW_BASE to choose a fresh branch" >&2
  exit 2
fi

mkdir -p "$WORKTREE_BASE"

echo "== KDA-Pilot KDA task launcher =="
echo "repo:      $REPO_ROOT"
echo "launcher:  $LAUNCHER_NAME"
echo "label:     $TASK_LABEL"
echo "task:      $TASK_DIR"
echo "gpu:       $TARGET_GPU_LABEL$GPU_PIN_DESC ($REMOTE_HOST_HINT)"
echo "base:      $BASE_BRANCH"
echo "review:    $REVIEW_BASE"
echo "branch:    $BRANCH"
echo "worktree:  $WORKTREE_ROOT"
echo "bash:      $KDA_SELECTED_BASH ($("$KDA_SELECTED_BASH" --version | head -1))"
echo

git -C "$REPO_ROOT" branch "$REVIEW_BASE" "$BASE_BRANCH"
git -C "$REPO_ROOT" worktree add -b "$BRANCH" "$WORKTREE_ROOT" "$BASE_BRANCH"
# Linked worktrees do not auto-checkout submodules. The external/ skill
# submodules are required by the task draft; objects are cached in the main
# repo's .git/modules, so this is offline + fast. Non-fatal on failure.
git -C "$WORKTREE_ROOT" submodule update --init --recursive \
  || echo "warning: submodule init failed; run 'git submodule update --init --recursive' in the worktree" >&2

cd "$WORKTREE_ROOT/$TASK_DIR"

if [[ -n "${KDA_GPU_ID:-}" ]]; then
  GPU_SELECTION_POLICY="- This task is explicitly pinned to ${TARGET_GPU_LABEL} GPU id ${KDA_GPU_ID}. Export REMOTE_GPU_ID=${KDA_GPU_ID} and use exactly that GPU for baseline, candidate, benchmark, profiler, and ${PROFILER_LABEL} commands in this run.
- Before measuring, verify GPU ${KDA_GPU_ID} is completely idle: no active compute processes, utilization around 0-1%, and memory at the driver baseline / near empty. If it is busy, keep polling that exact GPU until it becomes completely idle. Do not ask the user, do not measure on another GPU, and do not run on a busy card unless the user explicitly changes KDA_GPU_ID."
else
  GPU_SELECTION_POLICY="- Before any GPU work, autonomously inspect the matching remote host and select a completely idle ${TARGET_GPU_LABEL} GPU: no active compute processes, utilization around 0-1%, and memory at the driver baseline / near empty. Export that id as REMOTE_GPU_ID and use it consistently for baseline, candidate, benchmark, profiler, and ${PROFILER_LABEL} commands in the current run.
- If no completely idle ${TARGET_GPU_LABEL} GPU is available, keep polling with short reconnecting ${SMI_TOOL} checks until one appears. Do not ask the user, do not switch hosts, and do not run measurements on a busy GPU.
- Re-check the selected GPU immediately before and after every correctness, benchmark, profiler, or ${PROFILER_LABEL} run. Discard performance data from any run whose before/after checks are not completely idle except for the current task process itself."
fi

if [[ "$IS_METAX" == "1" ]]; then
  GPU_SELECTION_POLICY="${GPU_SELECTION_POLICY}
- MetaX device identity: KDA_GPU_ID carries a PHYSICAL id from \`mx-smi -L\`. The runtime renumbers that card to logical cuda:0, so the runner uses cuda:0. Record the physical id, PCI bus id and UUID from mx-smi as provenance; never record the logical index as the device identity. Set MACA_VISIBLE_DEVICES to the same single id.
- Prepare the environment with \`python platforms/metax.py --env --device \$KDA_GPU_ID\` rather than hand-rolled exports. Note that /opt/conda/bin is NOT on this container's PATH; invoking /opt/conda/bin/python by absolute path leaves ninja unreachable and breaks every SGLang JIT kernel path."
fi

if [[ "${KDA_BOOTSTRAP_DRAFT:-1}" != "0" ]]; then
  mkdir -p .humanize/kernel-agent
  DRAFT_FILE=".humanize/kernel-agent/draft.md"
  if [[ ! -f "$DRAFT_FILE" ]]; then
    {
      cat <<EOF
# Humanize Gen-Plan Draft For ${TASK_SLUG}

Use this draft to generate a Humanize RLCR implementation plan for the kernel
optimization task in this directory. Preserve the source prompt's problem
definition, baseline requirements, benchmark requirements, correctness tests,
remote-GPU constraints, source-lineage requirements, and local folder contract.

## Source Prompt

The task source is the local \`prompt.md\` below.

\`\`\`markdown
EOF
      cat prompt.md
      cat <<EOF
\`\`\`

## Mandatory Humanize/KDA-Pilot Constraints

- Use this current kernel folder as the optimization workspace.
- Keep \`.humanize*\` untracked.
- Use official Humanize commands installed in the agent environment. Do not use
  any vendored or repository-local Humanize implementation from KDA-Pilot.
${RULES_BLOCK}
- Do not use macOS \`/bin/bash\` or any Bash 3.x runtime for local Humanize,
  hook, launcher, or helper scripts. The launcher exports \`KDA_BASH_BIN\` and
  prepends its directory to \`PATH\`; preserve that environment so
  \`#!/usr/bin/env bash\` resolves to the selected modern bash.
${PLATFORM_MID_BLOCK}
- Recover K/R/W from the source prompt before implementation:
  - K: kernel semantics and callsite contract
  - R: correctness oracle and baseline path
  - W: workload shape set and benchmark methodology
- Do not implement kernels, run long benchmarks, or collect ${PROFILER_LABEL} evidence before
  RLCR is active.
- Check GPU state before and after every benchmark/profile run, and treat
  performance data as valid only when the selected card is idle.
- Do not fabricate benchmark, ${PROFILER_LABEL}, correctness, topology, source-lineage, or
  GPU-id evidence.
- Keep all candidate code, benchmark logs, profile artifacts, NCU reports, and
  final notes inside this kernel folder unless the user explicitly asks for a
  wider integration patch.
- Keep raw profiler/NCU/build/scratch artifacts local for evidence, but do not
  stage them for the final PR. The PR should contain only kernel-related code,
  benchmark/correctness harnesses, small provenance notes, and per-shape
  baseline-vs-candidate performance results.
- Keep copied upstream baseline code under \`baseline/\`, candidate code under
  \`solution/\`, benchmark/correctness harnesses under \`bench/\`, and
  provenance/results under \`docs/\`.
${BASELINE_BLOCK}
- For diffusion kernels, do not import, patch, monkey-patch, or install into an
  SGLang checkout during correctness or benchmark runtime. Copy the SGLang
  implementation into \`baseline/\` and expose it through the same low-overhead
  local entry ABI used by the candidate.
- Always ask before destructive operations, global machine/container changes,
  deleting another task's artifacts, changing shared production checkouts in
  place, or relaxing correctness/baseline/promotion requirements.

## Default Decision Policy

The plan should minimize user-choice prompts during RLCR. Bake these defaults
into the plan unless the source prompt explicitly says otherwise:

- Remote ${TARGET_GPU_LABEL} validation is a normal part of the loop. After
  local scaffold, correctness, and implementation checks are committed, proceed
  to the remote GPU phase autonomously.
- Use the matching remote host (${REMOTE_HOST_HINT}) unless the source prompt
  provides a stricter host choice.
${GPU_SELECTION_POLICY}
- Treat minimal, reversible, task-owned setup work as approved: creating remote
  workspaces, checking out commits, building inside the task workspace,
  installing local editable packages there, collecting profiler traces, and
  writing benchmark/NCU artifacts.
- If the dependency stack cannot run the baseline, create a task-owned remote
  workspace and pin/rebuild dependencies there. Ask only if the matching commit
  cannot be inferred, the rebuild repeatedly fails, or a destructive change
  outside the task workspace would be required.
- Do not finalize an evidence-backed no-go just because the first candidate did
  not win. A no-go needs correctness, baseline numbers, candidate attempts,
  benchmark or ${PROFILER_LABEL} evidence, and a named active bound or blocker.

## Expected Plan Shape

- Recover the baseline source, exact callsite, and workload shape set.
${PLAN_BASELINE_BLOCK}
- Define matching baseline and candidate entry points using the same ABI,
  argument order, stream behavior, output allocation policy, and build path.
- Fill \`bench/correctness.py\` before optimization.
- Establish \`bench/benchmark.py\`, frozen workloads, and immutable baseline
  numbers.
- Rank candidate directions by expected benefit and risk.
- Implement bounded optimization attempts under RLCR.
${PLAN_REFRESH_BLOCK}
- Include a remote phase that records selected host/GPU id/model, before/after
  GPU idleness, exact commands, benchmark artifacts, and NCU artifacts.
- Use ${PROFILER_LABEL}/profile evidence for non-obvious bottlenecks.
- Update \`docs/results.md\` and keep raw benchmark/profiler artifacts in this
  kernel folder before final completion.
- Before committing or opening a PR, inspect the staged diff and exclude raw
  NCU reports, Nsight traces, profiler directories, temporary harness binaries,
  build outputs, scratch logs, failed experiment dumps, and large intermediate
  benchmark files.
EOF
    } > "$DRAFT_FILE"
  fi
fi

echo
echo "== Claude project root =="
echo "$PWD"
echo
echo "Draft: .humanize/kernel-agent/draft.md"
echo "Inside Claude Code, use:"
echo "/humanize:gen-plan --input .humanize/kernel-agent/draft.md --output .humanize/kernel-agent/refined-plan.md --direct"
echo "/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md --skip-quiz --claude-answer-codex --max 12 --codex-model gpt-5.5:xhigh --codex-timeout 5400 --base-branch $REVIEW_BASE"
echo

if [[ "${KDA_NO_CLAUDE:-}" == "1" ]]; then
  echo "KDA_NO_CLAUDE=1 set; worktree prepared without launching Claude."
  exit 0
fi

exec env \
  PATH="$KDA_LAUNCH_PATH" \
  SHELL="$KDA_SELECTED_BASH" \
  KDA_BASH_BIN="$KDA_SELECTED_BASH" \
  CLAUDE_PROJECT_DIR="$PWD" \
  IS_SANDBOX="${IS_SANDBOX:-1}" \
  HUMANIZE_CODEX_BYPASS_SANDBOX="${HUMANIZE_CODEX_BYPASS_SANDBOX:-true}" \
  "$CLAUDE_BIN" \
  --permission-mode bypassPermissions \
  --model "$CLAUDE_MODEL" \
  --effort "$CLAUDE_EFFORT" \
  "$@"
