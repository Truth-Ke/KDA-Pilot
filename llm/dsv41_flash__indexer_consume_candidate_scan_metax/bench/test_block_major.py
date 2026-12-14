#!/usr/bin/env python3
"""Static checks for the row-tiled block-major CSR path.

The kernel cannot be imported on the CPU-only workstation, so this test parses
``solution/candidate_scores.py`` with ``ast`` and rejects a regression that
would break the design the C500 run measures:

  * the schedule is a compressed active-key CSR (KV block ids are not
    candidate column indices; a dense ``n_blocks * n_tiles`` offset table is
    wrong), with ``offsets``, ``seg_block``, ``seg_tile``, and int32 entries;
  * one program per active segment, one ``program_id(0)``, K loaded once
    outside the entry loop, exact resident fold, int64 output address;
  * the timed launcher prefills ``out`` with ``-inf`` inside the closure;
  * the per-row kernel clamps its W row for non-divisible BM tails.
"""
from __future__ import annotations

import ast
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
CANDIDATE = TASK_DIR / "solution" / "candidate_scores.py"


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def _source_segment(source: str, name: str, next_names: tuple[str, ...]) -> str:
    start = source.index(f"def {name}(")
    ends = [source.find(f"def {other}(", start) for other in next_names]
    ends = [end for end in ends if end >= 0]
    return source[start : min(ends) if ends else len(source)]


def _call_names(fn: ast.FunctionDef) -> list[str]:
    names = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Subscript)
                and isinstance(func.value, ast.Name)
            ):
                names.append(func.value.id)
            elif isinstance(func, ast.Name):
                names.append(func.id)
            elif isinstance(func, ast.Attribute):
                names.append(func.attr)
    return names


def _attr_chains(fn: ast.FunctionDef) -> list[str]:
    chains = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Attribute):
            parts = [node.attr]
            value = node.value
            while isinstance(value, ast.Attribute):
                parts.append(value.attr)
                value = value.value
            if isinstance(value, ast.Name):
                parts.append(value.id)
            chains.append(".".join(reversed(parts)))
    return chains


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

    check("builder_defined", "build_block_major_schedule" in fns)
    check("timed_builder_defined", "build_block_major_schedule_with_timing" in fns)
    check("validator_defined", "_validate_block_major_schedule" in fns)
    check("block_kernel_defined", "_block_major_kernel" in fns)

    builder = _source_segment(
        source,
        "build_block_major_schedule",
        ("build_block_major_schedule_with_timing",),
    )
    validator = _source_segment(
        source,
        "_validate_block_major_schedule",
        ("_tf32_trunc",),
    )
    kernel = _source_segment(
        source, "_block_major_kernel", ("_permute_candidate", "_prepare_candidate_call")
    )
    launcher = _source_segment(source, "make_candidate_launcher", ())
    per_row = _source_segment(
        source, "_candidate_row", ("_candidate_kernel", "_block_major_kernel")
    )

    for field in ("offsets", "seg_block", "seg_tile", "entry_row", "entry_col"):
        check(f"builder_emits_{field}", f'"{field}"' in builder)
    check(
        "builder_stable_sort",
        "torch.argsort(key, stable=True)" in builder,
    )
    check(
        "builder_key_is_tile_major",
        "key = tile_idx * key_bound + block_ids" in builder,
    )
    check(
        "builder_rejects_block_first_key",
        "block_ids * n_tiles" not in builder,
    )
    check(
        "builder_emits_key_bound",
        "key_bound" in builder and '"key_bound": int(key_bound)' in builder,
    )
    check(
        "builder_decodes_tile_then_block",
        "unique_keys, key_bound" in builder
        and "unique_keys, key_bound)" in builder,
    )
    check(
        "builder_segments_tile_major",
        "seg_tile = torch.div(" in builder
        and "seg_block = torch.remainder(" in builder,
    )
    check(
        "builder_compresses_active_keys",
        "unique_keys" in builder and "n_segments" in builder,
    )
    check(
        "builder_does_not_dense_allocate",
        "n_blocks * n_tiles + 1" not in builder,
    )
    check(
        "builder_segment_offsets_start_at_zero",
        "offsets[0] = 0" in builder,
    )
    check(
        "validator_requires_segments",
        all(
            f'"{field}"' in validator
            for field in ("seg_block", "seg_tile", "n_segments", "key_bound")
        ),
    )
    check(
        "validator_checks_n_segments_plus_one",
        "(n_segments + 1,)" in validator,
    )

    check(
        "kernel_one_program_dimension",
        "tl.program_id(0)" in kernel and "tl.program_id(1)" not in kernel,
    )
    check("kernel_reads_segment_block", "SB + p" in kernel)
    check("kernel_reads_offsets_by_segment", "OFF + p" in kernel)
    check("kernel_early_exit", "if start == end:" in kernel)
    k_load = kernel.find("k = tl.load(")
    entry_loop = kernel.find("for e in tl.range")
    check(
        "kernel_k_load_outside_entry_loop",
        0 <= k_load < entry_loop,
    )
    check(
        "kernel_no_ktile_reload_in_entry_loop",
        "KP +" not in kernel[entry_loop:],
    )
    check("kernel_uses_dot_m_16", "DOT_M: tl.constexpr" in kernel)
    check("kernel_block_padded_offsets", "pos0 = b * BLOCK + off" in kernel)
    check(
        "kernel_masks_k_load_by_kcols",
        "in_k = in_block & (pos0 < kcols)" in kernel
        and "mask=in_k[:, None]" in kernel,
    )
    check("kernel_exact_resident_fold", "_resident_fold(relu, W, wrow, H, DOT_M)" in kernel)
    check("kernel_negative_inf_mask", 'float("-inf")' in kernel)
    check(
        "kernel_int64_output_address",
        "addr = row.to(tl.int64) * width + slot" in kernel,
    )
    check(
        "kernel_writes_original_slots",
        "slot = col * BLOCK + off" in kernel,
    )
    check("kernel_has_no_n_tiles", "n_tiles" not in kernel)

    launch_fns = [
        node
        for node in ast.walk(fns["make_candidate_launcher"])
        if isinstance(node, ast.FunctionDef) and node.name == "launch"
    ]
    block_launch = None
    for fn in launch_fns:
        if "_block_major_kernel" in _call_names(fn):
            block_launch = fn
    check("block_launch_defined", block_launch is not None)
    if block_launch is not None:
        names = _call_names(block_launch)
        check("block_launch_prefills_out", "fill_" in names)
        check("block_launch_calls_block_kernel", "_block_major_kernel" in names)
        check(
            "block_launch_does_not_revalidate",
            not any(
                name in {"_prepare_candidate_call", "candidate_scores_int8"}
                for name in names
            ),
        )
        check(
            "block_launch_uses_n_segments_grid",
            "n_segments" in ast.unparse(block_launch),
        )
    check(
        "launcher_accepts_block_schedule",
        "block_schedule" in launcher and "schedule_mode" in launcher,
    )
    check(
        "launcher_block_returns_early_on_empty",
        "if n_segments == 0" in launcher,
    )

    check(
        "per_row_w_row_clamped",
        "wrow = tl.minimum(row, rows - 1)" in per_row,
    )
    check(
        "per_row_fold_uses_clamped_row",
        "_resident_fold(relu, W, wrow, H, BN)" in per_row,
    )
    check(
        "per_row_nonfold_w_uses_clamped_row",
        "w = tl.load(W + wrow * H + h)" in per_row,
    )
    check(
        "per_row_does_not_load_raw_w_row",
        "W + row * H" not in per_row,
    )

    check(
        "fold_helpers_are_jit",
        "@triton.jit\ndef _tf32_trunc(" in source
        and "@triton.jit\ndef _resident_fold(" in source,
    )

    roofline = (TASK_DIR / "scripts" / "perf_roofline.py").read_text(
        encoding="utf-8"
    )
    roofline_tokens = (
        ("device_identity", "metax_gate.assert_device_identity()"),
        ("identity", "metax_gate.run_identity(TASK_DIR)"),
        ("idle_before", 'metax_gate.assert_idle(physical_id, "before")'),
        ("idle_after", 'metax_gate.assert_idle(physical_id, "after")'),
        ("physical_gpu_id", '"physical_gpu_id": physical_id'),
        ("pci_bus_id", '"pci_bus_id": listing_pci'),
        ("gpu_uuid", '"gpu_uuid": listing_uuid'),
        ("run_id", '"run_id": run_identity_info.get("run_id")'),
        ("task_code_sha256", '"task_code_sha256": run_identity_info.get("task_code_sha256")'),
        ("command", '"command": f"{env_prefix} {command}".strip()'),
        ("idle_before_field", '"idle_before": idle_before'),
        ("idle_after_field", '"idle_after": idle_after'),
        ("block_major", '"block_major": {'),
        ("traffic_model", '"traffic_modeled_from_schedule"'),
        ("q_tile", '"q_tile_bytes"'),
        ("q_table", '"q_table_bytes"'),
        ("q_tile_fits_l2", '"q_tile_fits_l2"'),
        ("q_hbm_modeled", '"q_hbm_modeled_bytes"'),
        ("q_logical", '"q_logical_bytes_total"'),
        ("k_unique", '"k_unique_bytes"'),
        ("l2_working_set", '"l2_bytes": L2_BYTES'),
        ("target", '"target_speedup": 2.0'),
    )
    for name, token in roofline_tokens:
        check(f"roofline_has_{name}", token in roofline)
    check(
        "roofline_asserts_before_timing",
        roofline.index("metax_gate.assert_device_identity()")
        < roofline.index("baseline_us = _time_us"),
    )
    check(
        "roofline_records_versions_after_identity",
        '"versions": {' in roofline
        and '"task_code_sha256": run_identity_info.get("task_code_sha256")' in roofline,
    )

    print(f"{checks - failures}/{checks} block-major checks passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
