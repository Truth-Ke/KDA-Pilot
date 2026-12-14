# Classifier and dispatch audit — independent Codex review

Date: 2026-12-14. CPU-only. Codex model `deepseek-v41-flash-1017:max`,
duration 785 s, exit 0. Raw log:
`.humanize/kernel-agent/codex_classifier_audit.log` sha256
`f36295db1359a0890b9ec46c94d9e6c0fff0d60eb9bc3ec1dfebe3fef7aafd7d`.

**Verdict: ISSUES found and integrated.** The audit attacked the six-axis
classifier and the Gate 2 dispatch/fallback matrix. It confirmed the current
deployment fixture is correctly `SURFACE_INCOMPLETE` with all five reasons,
and that the staging arithmetic and measurement discipline are exact. It also
found fail-open paths and dispatch gaps, fixed below.

## Attacks that succeeded before the fix

- all-false strings reached `GO_PENDING_REPRO` because the axes checked
  truthiness, not JSON types;
- scalar/empty/unknown `instantiated_arches` bypassed the arch check;
- a header symbol containing `combine` counted as a combine kernel;
- `standard_token_ids=true` + `ep_packed_recv=true` passed the routing axis;
- boolean `sglang_references=true` passed as a count;
- negative or string header line counts and nonsense ABI values passed;
- the stale-wheel check was self-attested by the same record;
- exit status 0 for `SURFACE_INCOMPLETE`/`INSUFFICIENT_EVIDENCE` could be
  misread as success.

## Fixes applied

- Strict typed schema: booleans are JSON booleans; counts are integers (not
  booleans); hashes are 64-hex; kernel/export collections are non-empty
  string lists. Null, wrong-typed, or empty required values are `UNKNOWN`.
- Independent wheel pin: `--expected-wheel-sha256` is required; the record's
  `expected_wheel_sha256` is advisory. Header, wrapper, and fatbin hashes can
  be pinned with optional flags.
- Arch: require a non-empty `instantiated_arches` list with
  `xcore1000`/`c550`; unknown arch tokens are `UNKNOWN`; kernels must match a
  strict `Mck_*combine*` pattern and must not be header symbols or
  `no_combine`; `fatbin_sha256`, `fatbin_source`, and `evidence_source` are
  required.
- Routing: contradictory `standard_token_ids`/`ep_packed_recv` is `UNKNOWN`;
  `topk=6`, `sorted_token_ids`, `expert_ids`, `num_tokens_post_padded`, and
  `sentinel_token_id=-1` are required.
- Reachability: a non-boolean non-negative count plus a commit and call path;
  zero references is `FAIL`.
- ABI/API: required header/wrapper hashes, pybind exports with a combine entry,
  and an `nm`/`pybind` symbol source; a signature note alone does not pass.
- Exit status is 0 only for `GO_PENDING_REPRO` and 2 for every other verdict;
  automation must parse `overall`.
- Tests now cover the adversarial records: all-false strings, scalar/empty/
  unknown arch, contradictory routing, boolean reachability, negative/string
  header counts, null fields, self-attested stale wheels, missing pins, and
  all five current-deployment reasons.

## Dispatch gaps fixed in the Gate 2 spec

- fast/contract B selection gate (contract B exact is rejected; model-QA
  approval is required for fast);
- `mul_routed_weight` pinned True for contract A and False for contract B,
  with unit/absent weights for contract A;
- `apply_router_weight_on_input` added as a fallback trigger;
- A-scale layout (`is_scale_a_1d`, `use_hier_scale`, `scale_t`);
- `topk_weights` dtype/layout, token/expert id dtype, and routed scaling;
- the verified shape set (`N=5120`, `K=288`, `E=384`, `topk=6`);
- workspace size/alignment/lifetime sufficiency;
- header/wrapper/fatbin hash skew.

## Residual limitations

The classifier is a recorded-fixture tool. It cannot prove that a binary
executes the recorded surface; a `GO_PENDING_REPRO` verdict still requires the
vendor's standalone repro and Gate 2 on a coordinator-assigned single GPU.
The current deployment remains `BLOCKED-VENDOR`.
