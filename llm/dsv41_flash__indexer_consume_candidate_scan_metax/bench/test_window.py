#!/usr/bin/env python3
"""Static checks for the two-dimensional K-window schedule.

The kernel module imports triton and cannot be imported on the CPU-only
workstation, so this test parses ``solution/candidate_scores.py`` and the
bench adapter with ``ast``/text checks:

  * the window builder sorts by bucket-aligned block keys, keeps padding
    last, and returns the rank inverse used by the permutation;
  * the compute kernel writes traversal-rank-contiguous output when
    ``OUT_SORTED`` and does not load/scatter the original slot index there;
  * the permutation kernel copies 8-value block segments to candidate order;
  * the launcher runs kernel + permutation inside the timed closure and does
    not prefill the sorted buffer;
  * the adapter exposes the window mode with BN/BM/warps/num_stages knobs.
"""
from __future__ import annotations

import ast
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
CANDIDATE = TASK_DIR / "solution" / "candidate_scores.py"
ADAPTER = TASK_DIR / "bench" / "adapter.py"
BENCHMARK = TASK_DIR / "bench" / "benchmark.py"


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def _segment(source: str, name: str, next_names: tuple[str, ...]) -> str:
    start = source.index(f"def {name}(")
    ends = [source.find(f"def {other}(", start) for other in next_names]
    ends = [end for end in ends if end >= 0]
    return source[start : min(ends) if ends else len(source)]


def main() -> int:
    checks = 0
    failures = 0

    def check(name: str, condition: bool) -> None:
        nonlocal checks, failures
        checks += 1
        if condition:
            print(f"PASS {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    source = CANDIDATE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    fns = _functions(tree)

    check("window_builder_defined", "build_window_schedule" in fns)
    check(
        "window_timed_builder_defined",
        "build_window_schedule_with_timing" in fns,
    )
    builder = _segment(
        source,
        "build_window_schedule",
        ("build_window_schedule_with_timing", "_validate_window_schedule"),
    )
    check(
        "builder_bucket_key",
        "torch.div(blocks, 1 << bucket_shift" in builder,
    )
    check(
        "builder_padding_sentinel",
        "torch.where(blocks >= 0" in builder and "sentinel" in builder,
    )
    check("builder_stable_sort", "torch.argsort(key, dim=1, stable=True)" in builder)
    check(
        "builder_rank_inverse",
        "rank_of_col = torch.argsort(order, dim=1)" in builder,
    )
    check(
        "public_window_validator",
        "validate_window_schedule" in fns,
    )
    check("builder_returns_schedule", '"schedule": (sorted_blocks, order)' in builder)

    row = _segment(source, "_candidate_row", ("_candidate_kernel",))
    check("row_sorted_store_branch", "if OUT_SORTED:" in row and "slot = rank" in row)
    check(
        "row_no_slot_load_when_sorted",
        row.index("if OUT_SORTED:") < row.index("SIDX + row * n_blocks"),
    )
    check("row_int64_output_address", "row.to(tl.int64) * width" in row)

    kernel = _segment(source, "_candidate_kernel", ("_block_major_kernel",))
    check(
        "kernel_pipelined_row_loop",
        "tl.range(0, BM, num_stages=NUM_STAGES)" in kernel,
    )
    check(
        "kernel_static_fallback",
        "tl.static_range(0, BM)" in kernel,
    )
    check("kernel_uses_row_helper", "_candidate_row(" in kernel)

    permute = _segment(source, "_permute_candidate", ("_prepare_candidate_call",))
    check("permute_defined", "_permute_candidate" in fns)
    check("permute_reads_rank", "tl.load(RANK + row * n_blocks + cols" in permute)
    check("permute_block_segments", "rank[:, None].to(tl.int64) * BLOCK" in permute)
    check("permute_int64_address", "row.to(tl.int64) * width" in permute)
    check("permute_stores_candidate_order", "tl.store(OUT + dst" in permute)

    launcher = _segment(source, "make_candidate_launcher", ())
    check(
        "launcher_window_mode",
        'if mode == "window" and not out_sorted:' in launcher,
    )
    check(
        "launcher_requires_sorted_buffer",
        'raise ValueError("sorted-output mode needs sorted_output")' in launcher,
    )
    sorted_start = launcher.index("if out_sorted:")
    sorted_launch = launcher[
        sorted_start : launcher.index("\n    def launch() -> None:", sorted_start)
    ]
    check("launcher_runs_permute", "_permute_candidate[perm_grid](" in sorted_launch)
    check(
        "launcher_runs_kernel_first",
        sorted_launch.index("_candidate_kernel[grid](")
        < sorted_launch.index("_permute_candidate[perm_grid]("),
    )
    check("launcher_no_fill", "fill_" not in sorted_launch)
    check(
        "launcher_sorted_kernel_flag",
        "OUT_SORTED=True" in sorted_launch and "NUM_STAGES=num_stages" in sorted_launch,
    )

    public = _segment(source, "candidate_scores_int8", ("make_candidate_launcher",))
    check("public_window_mode", 'mode not in ("per_row", "window")' in public)
    check(
        "public_window_needs_sorted",
        'raise ValueError("schedule_mode=\'window\' needs out_sorted=True")' in public,
    )
    check("public_permutes", "_permute_candidate[perm_grid](" in public)

    adapter = ADAPTER.read_text(encoding="utf-8")
    check(
        "adapter_window_branch",
        'elif schedule_mode == "window":' in adapter,
    )
    check(
        "adapter_window_timed_builder",
        "build_window_schedule_with_timing(" in adapter,
    )
    check(
        "adapter_window_launcher",
        'schedule_mode="window"' in adapter and "out_sorted=True" in adapter,
    )
    check(
        "adapter_validates_window",
        "validate_window_schedule(blocks, window)" in adapter,
    )
    check(
        "adapter_window_byte_fields",
        "candidate_bn_k_bytes" in adapter
        and "candidate_bucket_k_bytes" in adapter,
    )
    check(
        "adapter_tuning_knobs",
        "KDA_CANDIDATE_WARPS" in adapter
        and "KDA_CANDIDATE_STAGES" in adapter
        and "KDA_CANDIDATE_BUCKET_SHIFT" in adapter,
    )
    check(
        "adapter_window_metadata",
        "candidate_bucket_shift" in adapter
        and "candidate_n_tiles" in adapter
        and "candidate_k_window_bytes" in adapter,
    )

    benchmark = BENCHMARK.read_text(encoding="utf-8")
    check(
        "benchmark_window_metadata",
        "candidate_bucket_shift" in benchmark
        and "candidate_k_window_bytes" in benchmark
        and "candidate_bn_k_bytes" in benchmark
        and "candidate_bucket_k_bytes" in benchmark
        and "candidate_permute_bytes" in benchmark,
    )

    print(f"{checks - failures}/{checks} checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
