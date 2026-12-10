# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for ``platforms/metax.py``.

The backend is deliberately torch-free and must work on a machine with no
accelerator runtime, so these tests use only the standard library: tmpdir
fixture trees stand in for the MACA SDK, ``unittest.mock`` patches the ambient
environment and ``sys.executable``, and the ``mx-smi`` text fixtures are real
output captured from the target container (10.201.6.8, ``kezengxiang_sglang``).

Run from the repository root::

    python -m unittest discover -s platforms/tests -t . -v
    python -m unittest platforms.tests.test_metax_backend -v
    python platforms/tests/test_metax_backend.py -v

No GPU, no MACA SDK, no network and no pytest are required.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock

# Make the repository root importable when this file is run directly by path.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from platforms import metax  # noqa: E402  (path bootstrap must run first)


# --------------------------------------------------------------------------
# Real fixtures captured from the target container (mx-smi 3.100.0).
# --------------------------------------------------------------------------

REAL_MX_SMI_L = """\
mx-smi  version: 3.100.0
GPU#0    MXC500      0000:08:00.0   Available (UUID: GPU-f0e27b94-4b2e-7e7e-90b6-151cc582f2f2)
GPU#1    MXC500      0000:09:00.0   Available (UUID: GPU-9b13893a-3fb2-9c9f-35ed-131ef9c64419)
"""

# Full inventory of the target container, probed 2026-12-10.
REAL_MX_SMI_L_8 = """\
mx-smi  version: 3.100.0
GPU#0    MXC500      0000:08:00.0   Available (UUID: GPU-f0e27b94-4b2e-7e7e-90b6-151cc582f2f2)
GPU#1    MXC500      0000:09:00.0   Available (UUID: GPU-9b13893a-3fb2-9c9f-35ed-131ef9c64419)
GPU#2    MXC500      0000:0e:00.0   Available (UUID: GPU-b83fd396-e736-61bd-08f9-ad8a516a6bef)
GPU#3    MXC500      0000:11:00.0   Available (UUID: GPU-9d44201c-bb58-27b5-8fec-60c4552811b7)
GPU#4    MXC500      0000:32:00.0   Available (UUID: GPU-8bcb839d-6098-69f7-8545-dd8fa06833e1)
GPU#5    MXC500      0000:38:00.0   Available (UUID: GPU-70ba8e4c-4a89-6389-109e-62b40e13fd13)
GPU#6    MXC500      0000:3b:00.0   Available (UUID: GPU-e10795df-ae93-e389-eb71-d7d9026d7d13)
GPU#7    MXC500      0000:3c:00.0   Available (UUID: GPU-ac5d20bd-6443-f1fe-94cf-60ef8c9d5b72)
"""

# One GPU block of `mx-smi --show-version`, verbatim (trailing spaces kept).
REAL_SHOW_VERSION = """\
mx-smi  version: 3.100.0

=================== MetaX System Management Interface Log ===================
Timestamp                                         : Thu Dec 10 19:28:15 2026

Attached GPUs                                     : 8
GPU#0  MXC500  0000:08:00.0
    Version
        MACA                                      : 3.10.1.11
        BIOS                                      : 1.25.1.0
        KMD                                       : 2.15.9
        SMP0                                      : 1.25.1.0
        CCX0                                      : 1.25.0.0
        VR0                                       : 0.13.0.5
        MCU                                       : 1.2.6.0

End of Log
"""

UUID0 = "GPU-f0e27b94-4b2e-7e7e-90b6-151cc582f2f2"
UUID1 = "GPU-9b13893a-3fb2-9c9f-35ed-131ef9c64419"

# Every directory a fully populated SDK install offers to prepare_env().
FULL_SDK_DIRS = (
    "bin",
    "lib",
    "tools/cu-bridge/bin",
    "tools/cu-bridge/tools",
    "mxgpu_llvm/bin",
    "mxgpu_llvm/lib",
    "ompi/bin",
    "ompi/lib",
    "ucx/bin",
    "ucx/lib",
)


def make_tree(root: str, relpaths) -> str:
    """Create ``root/<relpath>`` directories; return root."""
    for rel in relpaths:
        os.makedirs(os.path.join(root, rel), exist_ok=True)
    return root


def path_parts(value: str) -> list[str]:
    return value.split(os.pathsep)


class OfflineTestCase(unittest.TestCase):
    """Isolates os.environ so no test can leak into another (or the host)."""

    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.dict(os.environ, {}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._tmp = tempfile.TemporaryDirectory(prefix="kda-metax-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name


# --------------------------------------------------------------------------
# 1. _prepend_unique
# --------------------------------------------------------------------------


class TestPrependUnique(unittest.TestCase):
    def test_entries_are_prepended_in_given_left_to_right_order(self):
        result = metax._prepend_unique("x:y", ["a", "b", "c"])
        self.assertEqual(path_parts(result), ["a", "b", "c", "x", "y"])

    def test_existing_entries_are_preserved_in_order(self):
        result = metax._prepend_unique("x:y:z", ["a"])
        self.assertEqual(path_parts(result), ["a", "x", "y", "z"])

    def test_already_present_entry_is_promoted_to_requested_position(self):
        # Deliberate difference from the upstream helper: upstream leaves an
        # existing entry where it was, KDA-Pilot promotes it to the front so a
        # stale login-shell entry cannot shadow the SDK.
        result = metax._prepend_unique("a:b:c", ["c"])
        self.assertEqual(path_parts(result), ["c", "a", "b"])

    def test_promotion_of_several_entries_keeps_requested_order(self):
        result = metax._prepend_unique("a:b:c:d", ["c", "b"])
        self.assertEqual(path_parts(result), ["c", "b", "a", "d"])

    def test_promotion_does_not_duplicate_the_entry(self):
        result = metax._prepend_unique("a:b:c", ["c"])
        self.assertEqual(path_parts(result).count("c"), 1)

    def test_new_entry_before_existing_one_wins(self):
        result = metax._prepend_unique("sdk/bin:old/bin", ["new/bin", "sdk/bin"])
        self.assertEqual(path_parts(result), ["new/bin", "sdk/bin", "old/bin"])

    def test_empty_entries_are_ignored(self):
        self.assertEqual(
            path_parts(metax._prepend_unique("x:y", ["", "a", ""])), ["a", "x", "y"]
        )
        self.assertEqual(metax._prepend_unique("x:y", ["", ""]), "x:y")
        self.assertEqual(metax._prepend_unique("x:y", []), "x:y")

    def test_empty_existing_entries_are_dropped(self):
        self.assertEqual(path_parts(metax._prepend_unique("", ["a", "b"])), ["a", "b"])
        self.assertEqual(
            path_parts(metax._prepend_unique("::x::", ["a"])), ["a", "x"]
        )

    def test_duplicate_requested_entries_collapse_to_one(self):
        result = metax._prepend_unique("x", ["a", "a"])
        self.assertEqual(path_parts(result), ["a", "x"])

    def test_input_string_and_entry_sequence_are_not_mutated(self):
        existing = "a:b:c"
        entries = ["c", "b"]
        snapshot = list(entries)
        metax._prepend_unique(existing, entries)
        self.assertEqual(existing, "a:b:c")
        self.assertEqual(entries, snapshot)

    def test_uses_os_pathsep(self):
        existing = os.pathsep.join(["x", "y"])
        result = metax._prepend_unique(existing, ["a"])
        self.assertEqual(result, os.pathsep.join(["a", "x", "y"]))


# --------------------------------------------------------------------------
# 2. prepare_env
# --------------------------------------------------------------------------


class TestPrepareEnv(OfflineTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.maca = make_tree(os.path.join(self.root, "maca"), FULL_SDK_DIRS)
        self.bridge = os.path.join(self.maca, "tools", "cu-bridge")
        # Deterministic stand-in for the running interpreter's bin dir.
        self.interp_bin = make_tree(os.path.join(self.root, "interp"), ["bin"])
        self.interp_bin = os.path.join(self.interp_bin, "bin")
        self._real_executable = sys.executable
        exe_patch = mock.patch.object(
            sys, "executable", os.path.join(self.interp_bin, "python")
        )
        exe_patch.start()
        self.addCleanup(exe_patch.stop)
        self.base_env = {
            "PATH": os.pathsep.join(["/usr/bin", "/bin"]),
            "LD_LIBRARY_PATH": "/usr/lib",
            "MACA_PATH": self.maca,
        }

    def expected_path_prefix(self) -> list[str]:
        return [
            self.interp_bin,
            os.path.join(self.bridge, "bin"),
            os.path.join(self.maca, "bin"),
            os.path.join(self.maca, "mxgpu_llvm", "bin"),
            os.path.join(self.bridge, "tools"),
            os.path.join(self.maca, "ompi", "bin"),
            os.path.join(self.maca, "ucx", "bin"),
        ]

    def test_explicit_maca_path_wins_over_opt_maca(self):
        default_root = make_tree(os.path.join(self.root, "opt_maca"), ["bin", "lib"])
        with mock.patch.object(metax, "DEFAULT_MACA_PATH", default_root):
            env = metax.prepare_env(dict(self.base_env))
        self.assertEqual(env["MACA_PATH"], self.maca)
        self.assertIn(os.path.join(self.maca, "bin"), path_parts(env["PATH"]))
        self.assertNotIn(os.path.join(default_root, "bin"), path_parts(env["PATH"]))

    def test_default_maca_path_used_when_unset(self):
        default_root = make_tree(os.path.join(self.root, "opt_maca"), FULL_SDK_DIRS)
        base = {k: v for k, v in self.base_env.items() if k != "MACA_PATH"}
        with mock.patch.object(metax, "DEFAULT_MACA_PATH", default_root):
            env = metax.prepare_env(base)
        self.assertEqual(env["MACA_PATH"], default_root)

    def test_unset_maca_path_and_missing_default_raises(self):
        missing = os.path.join(self.root, "no-such-maca")
        base = {k: v for k, v in self.base_env.items() if k != "MACA_PATH"}
        with mock.patch.object(metax, "DEFAULT_MACA_PATH", missing):
            with self.assertRaises(RuntimeError) as ctx:
                metax.prepare_env(base)
        self.assertIn("MACA_PATH", str(ctx.exception))

    def test_set_but_missing_maca_path_raises(self):
        base = dict(self.base_env, MACA_PATH=os.path.join(self.root, "absent"))
        with self.assertRaises(RuntimeError) as ctx:
            metax.prepare_env(base)
        self.assertIn("MACA_PATH does not exist", str(ctx.exception))

    def test_set_but_missing_cucc_path_raises(self):
        base = dict(self.base_env, CUCC_PATH=os.path.join(self.root, "absent"))
        with self.assertRaises(RuntimeError) as ctx:
            metax.prepare_env(base)
        self.assertIn("CUCC_PATH does not exist", str(ctx.exception))

    def test_set_but_missing_cuda_path_raises(self):
        base = dict(self.base_env, CUDA_PATH=os.path.join(self.root, "absent"))
        with self.assertRaises(RuntimeError) as ctx:
            metax.prepare_env(base)
        self.assertIn("CUDA_PATH does not exist", str(ctx.exception))

    def test_set_but_missing_maca_clang_path_raises(self):
        base = dict(self.base_env, MACA_CLANG_PATH=os.path.join(self.root, "absent"))
        with self.assertRaises(RuntimeError) as ctx:
            metax.prepare_env(base)
        self.assertIn("MACA_CLANG_PATH does not exist", str(ctx.exception))

    def test_unset_optionals_fall_back_silently(self):
        # Runtime-only install: SDK root and bin/lib exist, no cu-bridge, no
        # llvm toolchain. prepare_env must not raise.
        bare = make_tree(os.path.join(self.root, "bare"), ["bin", "lib"])
        env = metax.prepare_env({"MACA_PATH": bare, "PATH": "/usr/bin"})
        bridge = os.path.join(bare, "tools", "cu-bridge")
        self.assertEqual(env["CUCC_PATH"], bridge)
        self.assertEqual(env["CUDA_PATH"], bridge)  # cu-bridge compat dir
        self.assertNotIn("MACA_CLANG_PATH", env)
        self.assertFalse(os.path.isdir(bridge))

    def test_explicit_existing_sdk_vars_are_preserved(self):
        clang = os.path.join(self.maca, "mxgpu_llvm", "bin")
        base = dict(
            self.base_env,
            CUCC_PATH=self.bridge,
            CUDA_PATH=self.maca,
            MACA_CLANG_PATH=clang,
        )
        env = metax.prepare_env(base)
        self.assertEqual(env["MACA_PATH"], self.maca)
        self.assertEqual(env["CUCC_PATH"], self.bridge)
        self.assertEqual(env["CUDA_PATH"], self.maca)
        self.assertEqual(env["MACA_CLANG_PATH"], clang)

    def test_only_existing_directories_are_added(self):
        # bin/lib and cu-bridge/bin exist; llvm, ompi, ucx and cu-bridge/tools
        # do not. Nothing absent may reach PATH or LD_LIBRARY_PATH.
        partial = make_tree(
            os.path.join(self.root, "partial"),
            ["bin", "lib", "tools/cu-bridge/bin"],
        )
        env = metax.prepare_env(
            {"MACA_PATH": partial, "PATH": "/usr/bin", "LD_LIBRARY_PATH": "/usr/lib"}
        )
        bridge = os.path.join(partial, "tools", "cu-bridge")
        self.assertEqual(
            path_parts(env["PATH"]),
            [self.interp_bin, os.path.join(bridge, "bin"), os.path.join(partial, "bin"), "/usr/bin"],
        )
        for absent in (
            os.path.join(partial, "mxgpu_llvm", "bin"),
            os.path.join(bridge, "tools"),
            os.path.join(partial, "ompi", "bin"),
            os.path.join(partial, "ucx", "bin"),
            os.path.join(partial, "ompi", "lib"),
            os.path.join(partial, "mxgpu_llvm", "lib"),
            os.path.join(partial, "ucx", "lib"),
        ):
            self.assertNotIn(absent, path_parts(env["PATH"]))
            self.assertNotIn(absent, path_parts(env["LD_LIBRARY_PATH"]))
        added_libs = [
            p for p in path_parts(env["LD_LIBRARY_PATH"]) if p != "/usr/lib"
        ]
        self.assertEqual(added_libs, [os.path.join(partial, "lib")])
        self.assertTrue(all(os.path.isdir(p) for p in added_libs))

    def test_full_sdk_path_and_ld_library_path_order(self):
        env = metax.prepare_env(dict(self.base_env))
        self.assertEqual(
            path_parts(env["PATH"]),
            self.expected_path_prefix() + ["/usr/bin", "/bin"],
        )
        expected_libs = [
            d
            for d in (
                os.path.join(self.maca, "lib"),
                os.path.join(self.maca, "ompi", "lib"),
                os.path.join(self.maca, "mxgpu_llvm", "lib"),
                os.path.join(self.maca, "ucx", "lib"),
                "/opt/mxdriver/lib",
            )
            if os.path.isdir(d)
        ]
        self.assertEqual(
            path_parts(env["LD_LIBRARY_PATH"]), expected_libs + ["/usr/lib"]
        )

    def test_stale_sdk_entry_already_on_path_is_promoted_not_duplicated(self):
        stale = os.path.join(self.maca, "bin")
        base = dict(
            self.base_env, PATH=os.pathsep.join(["/usr/bin", stale, "/bin"])
        )
        env = metax.prepare_env(base)
        parts = path_parts(env["PATH"])
        self.assertEqual(parts.count(stale), 1)
        self.assertEqual(parts[:3], self.expected_path_prefix()[:3])
        self.assertEqual(parts[-2:], ["/usr/bin", "/bin"])

    def test_returned_dict_is_a_fresh_copy(self):
        base = dict(self.base_env)
        env = metax.prepare_env(base)
        self.assertIsNot(env, base)
        env["PATH"] = "mutated"
        env["NEW_KEY"] = "x"
        self.assertNotEqual(base["PATH"], "mutated")
        self.assertNotIn("NEW_KEY", base)

    def test_input_mapping_is_never_mutated(self):
        base = dict(self.base_env)
        snapshot = dict(base)
        metax.prepare_env(base)
        self.assertEqual(base, snapshot)

    def test_default_argument_reads_os_environ_without_mutating_it(self):
        os.environ["MACA_PATH"] = self.maca
        os.environ["PATH"] = "/usr/bin"
        snapshot = dict(os.environ)
        env = metax.prepare_env()
        self.assertEqual(env["MACA_PATH"], self.maca)
        self.assertEqual(dict(os.environ), snapshot)

    def test_cucc_cmake_entry_defaults_to_two(self):
        env = metax.prepare_env(dict(self.base_env))
        self.assertEqual(env["CUCC_CMAKE_ENTRY"], "2")

    def test_existing_cucc_cmake_entry_is_preserved(self):
        env = metax.prepare_env(dict(self.base_env, CUCC_CMAKE_ENTRY="0"))
        self.assertEqual(env["CUCC_CMAKE_ENTRY"], "0")

    def test_interpreter_bin_is_prepended_to_path(self):
        # Models the container trap: /opt/conda/bin is not on PATH, so ninja is
        # unreachable unless the interpreter's own bin dir is prepended.
        ninja_dir = make_tree(os.path.join(self.root, "conda"), ["bin"])
        ninja_dir = os.path.join(ninja_dir, "bin")
        with open(os.path.join(ninja_dir, "ninja"), "w") as handle:
            handle.write("#!/bin/sh\n")
        base = dict(self.base_env, PATH="/usr/bin:/bin")
        with mock.patch.object(sys, "executable", os.path.join(ninja_dir, "python")):
            env = metax.prepare_env(base)
        self.assertEqual(path_parts(env["PATH"])[0], ninja_dir)
        self.assertNotIn(ninja_dir, path_parts(base["PATH"]))

    def test_real_running_interpreter_bin_is_prepended(self):
        with mock.patch.object(sys, "executable", self._real_executable):
            env = metax.prepare_env(dict(self.base_env))
        expected = os.path.dirname(os.path.abspath(self._real_executable))
        if os.path.isdir(expected):
            self.assertEqual(path_parts(env["PATH"])[0], expected)
        else:  # pragma: no cover - exotic interpreter layout
            self.assertEqual(path_parts(env["PATH"])[0], self.interp_bin)

    def test_missing_path_keys_are_created(self):
        env = metax.prepare_env({"MACA_PATH": self.maca})
        self.assertIn("PATH", env)
        self.assertIn("LD_LIBRARY_PATH", env)
        self.assertEqual(path_parts(env["PATH"])[0], self.interp_bin)


# --------------------------------------------------------------------------
# 3. _parse_devices
# --------------------------------------------------------------------------


class TestParseDevices(unittest.TestCase):
    def test_real_two_gpu_listing(self):
        chip, devices = metax._parse_devices(REAL_MX_SMI_L)
        self.assertEqual(chip, "C500")  # MXC500 normalized
        self.assertEqual(len(devices), 2)  # version banner skipped
        self.assertEqual(
            devices[0],
            {
                "index": "0",
                "model": "MXC500",
                "pci_bus_id": "0000:08:00.0",
                "uuid": UUID0,
            },
        )
        self.assertEqual(
            devices[1],
            {
                "index": "1",
                "model": "MXC500",
                "pci_bus_id": "0000:09:00.0",
                "uuid": UUID1,
            },
        )

    def test_real_eight_gpu_container_inventory(self):
        chip, devices = metax._parse_devices(REAL_MX_SMI_L_8)
        self.assertEqual(chip, "C500")
        self.assertEqual([d["index"] for d in devices], [str(i) for i in range(8)])
        self.assertEqual(devices[2]["pci_bus_id"], "0000:0e:00.0")
        self.assertEqual(devices[7]["uuid"], "GPU-ac5d20bd-6443-f1fe-94cf-60ef8c9d5b72")
        self.assertEqual(len({d["uuid"] for d in devices}), 8)

    def test_devices_sorted_by_numeric_index(self):
        text = (
            "mx-smi  version: 3.100.0\n"
            "GPU#10    MXC550      0000:3c:00.0   Available (UUID: GPU-ten)\n"
            "GPU#2    MXC550      0000:0e:00.0   Available (UUID: GPU-two)\n"
        )
        chip, devices = metax._parse_devices(text)
        self.assertEqual(chip, "C550")
        self.assertEqual([d["index"] for d in devices], ["2", "10"])

    def test_not_available_device_is_skipped(self):
        text = (
            "GPU#0    MXC500      0000:08:00.0   Not available\n"
            f"GPU#1    MXC500      0000:09:00.0   Available (UUID: {UUID1})\n"
        )
        chip, devices = metax._parse_devices(text)
        self.assertEqual(chip, "C500")
        self.assertEqual([d["index"] for d in devices], ["1"])

    def test_unavailable_wording_is_also_skipped(self):
        text = (
            "GPU#0    MXC500      0000:08:00.0   Unavailable\n"
            f"GPU#1    MXC500      0000:09:00.0   Available (UUID: {UUID1})\n"
        )
        _, devices = metax._parse_devices(text)
        self.assertEqual([d["index"] for d in devices], ["1"])

    def test_device_without_uuid_raises(self):
        text = "GPU#0    MXC500      0000:08:00.0   Available\n"
        with self.assertRaises(ValueError) as ctx:
            metax._parse_devices(text)
        self.assertIn("no UUID", str(ctx.exception))

    def test_mixed_models_give_mixed_chip(self):
        text = (
            f"GPU#0    MXC500      0000:08:00.0   Available (UUID: {UUID0})\n"
            f"GPU#1    MXC550      0000:09:00.0   Available (UUID: {UUID1})\n"
        )
        chip, devices = metax._parse_devices(text)
        self.assertEqual(chip, "mixed")
        self.assertEqual(len(devices), 2)

    def test_all_devices_unavailable_raises(self):
        text = (
            "GPU#0    MXC500      0000:08:00.0   Not available\n"
            "GPU#1    MXC500      0000:09:00.0   Not available\n"
        )
        with self.assertRaises(ValueError) as ctx:
            metax._parse_devices(text)
        self.assertIn("no usable MetaX devices", str(ctx.exception))

    def test_unrecognized_gpu_line_raises(self):
        with self.assertRaises(ValueError) as ctx:
            metax._parse_devices("GPU#0 garbage\n")
        self.assertIn("unrecognized output", str(ctx.exception))

    def test_empty_or_banner_only_text_yields_no_devices(self):
        self.assertEqual(metax._parse_devices(""), (None, ()))
        self.assertEqual(
            metax._parse_devices("mx-smi  version: 3.100.0\n"), (None, ())
        )

    def test_missing_pci_bus_id_is_empty_string_not_fatal(self):
        text = f"GPU#0    MXC500      Available (UUID: {UUID0})\n"
        _, devices = metax._parse_devices(text)
        self.assertEqual(devices[0]["pci_bus_id"], "")
        self.assertEqual(devices[0]["uuid"], UUID0)


# --------------------------------------------------------------------------
# 4. _select_device
# --------------------------------------------------------------------------


class TestSelectDevice(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        _, self.devices = metax._parse_devices(REAL_MX_SMI_L)

    def test_no_visibility_vars_selects_index_zero_as_unset(self):
        selected = metax._select_device(self.devices, {})
        self.assertEqual(selected["index"], "0")
        self.assertEqual(selected["pci_bus_id"], "0000:08:00.0")
        self.assertEqual(selected["visibility"], "unset")
        self.assertEqual(selected["visibility_vars"], {})

    def test_single_numeric_id_resolves(self):
        selected = metax._select_device(
            self.devices, {"CUDA_VISIBLE_DEVICES": "1"}
        )
        self.assertEqual(selected["index"], "1")
        self.assertEqual(selected["uuid"], UUID1)
        self.assertEqual(selected["visibility"], "CUDA_VISIBLE_DEVICES=1")
        self.assertEqual(selected["visibility_vars"], {"CUDA_VISIBLE_DEVICES": "1"})

    def test_maca_visible_devices_alone_resolves(self):
        selected = metax._select_device(
            self.devices, {"MACA_VISIBLE_DEVICES": "1"}
        )
        self.assertEqual(selected["index"], "1")
        self.assertEqual(selected["visibility"], "MACA_VISIBLE_DEVICES=1")

    def test_full_uuid_resolves(self):
        selected = metax._select_device(
            self.devices, {"CUDA_VISIBLE_DEVICES": UUID1}
        )
        self.assertEqual(selected["index"], "1")
        self.assertEqual(selected["pci_bus_id"], "0000:09:00.0")
        self.assertEqual(selected["visibility"], f"CUDA_VISIBLE_DEVICES={UUID1}")

    def test_multi_token_value_is_ambiguous(self):
        self.assertIsNone(
            metax._select_device(self.devices, {"CUDA_VISIBLE_DEVICES": "0,1"})
        )

    def test_unknown_id_is_ambiguous(self):
        self.assertIsNone(
            metax._select_device(self.devices, {"CUDA_VISIBLE_DEVICES": "9"})
        )

    def test_empty_value_is_ambiguous(self):
        self.assertIsNone(
            metax._select_device(self.devices, {"CUDA_VISIBLE_DEVICES": ""})
        )

    def test_two_vars_agreeing_by_pci_bus_id_resolve(self):
        selected = metax._select_device(
            self.devices,
            {"CUDA_VISIBLE_DEVICES": "0", "MACA_VISIBLE_DEVICES": UUID0},
        )
        self.assertIsNotNone(selected)
        self.assertEqual(selected["index"], "0")
        self.assertEqual(selected["pci_bus_id"], "0000:08:00.0")
        # First key in DEVICE_ENV_KEYS supplies the visibility string.
        self.assertEqual(selected["visibility"], "CUDA_VISIBLE_DEVICES=0")
        self.assertEqual(
            selected["visibility_vars"],
            {"CUDA_VISIBLE_DEVICES": "0", "MACA_VISIBLE_DEVICES": UUID0},
        )

    def test_two_vars_agreeing_by_index_resolve(self):
        selected = metax._select_device(
            self.devices,
            {"CUDA_VISIBLE_DEVICES": "1", "MACA_VISIBLE_DEVICES": "1"},
        )
        self.assertEqual(selected["index"], "1")

    def test_two_vars_disagreeing_are_ambiguous(self):
        self.assertIsNone(
            metax._select_device(
                self.devices,
                {"CUDA_VISIBLE_DEVICES": "0", "MACA_VISIBLE_DEVICES": "1"},
            )
        )

    def test_no_devices_and_no_visibility_returns_none(self):
        self.assertIsNone(metax._select_device([], {}))

    def test_selection_does_not_mutate_the_device_entries(self):
        before = [dict(d) for d in self.devices]
        metax._select_device(self.devices, {"CUDA_VISIBLE_DEVICES": "1"})
        self.assertEqual([dict(d) for d in self.devices], before)


# --------------------------------------------------------------------------
# 5. apply_device / device_env
# --------------------------------------------------------------------------


class TestApplyDevice(OfflineTestCase):
    def test_both_visibility_vars_set_to_same_id(self):
        base = {"PATH": "/usr/bin"}
        env = metax.apply_device(base, 2)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(env["MACA_VISIBLE_DEVICES"], "2")
        self.assertEqual(env["PATH"], "/usr/bin")

    def test_string_device_and_uuid_are_passed_through(self):
        env = metax.apply_device({}, "3")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(env["MACA_VISIBLE_DEVICES"], "3")
        env = metax.apply_device({}, UUID0)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], UUID0)
        self.assertEqual(env["MACA_VISIBLE_DEVICES"], UUID0)

    def test_existing_visibility_values_are_overwritten(self):
        env = metax.apply_device(
            {"CUDA_VISIBLE_DEVICES": "0", "MACA_VISIBLE_DEVICES": "1"}, 2
        )
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(env["MACA_VISIBLE_DEVICES"], "2")

    def test_none_is_a_noop_returning_a_copy(self):
        base = {"PATH": "/usr/bin"}
        env = metax.apply_device(base, None)
        self.assertEqual(env, base)
        self.assertIsNot(env, base)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertNotIn("MACA_VISIBLE_DEVICES", env)

    def test_input_mapping_is_not_mutated(self):
        base = {"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "5"}
        snapshot = dict(base)
        metax.apply_device(base, 2)
        self.assertEqual(base, snapshot)


class TestDeviceEnv(OfflineTestCase):
    def test_sets_both_vars_and_unsets_them_afterwards_when_absent(self):
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
        self.assertNotIn("MACA_VISIBLE_DEVICES", os.environ)
        with metax.device_env(2):
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")
            self.assertEqual(os.environ["MACA_VISIBLE_DEVICES"], "2")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)
        self.assertNotIn("MACA_VISIBLE_DEVICES", os.environ)

    def test_restores_prior_values(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        os.environ["MACA_VISIBLE_DEVICES"] = "4"
        with metax.device_env(2):
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")
            self.assertEqual(os.environ["MACA_VISIBLE_DEVICES"], "2")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(os.environ["MACA_VISIBLE_DEVICES"], "4")

    def test_restores_mixed_present_and_absent_vars(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        with metax.device_env("1"):
            self.assertEqual(os.environ["MACA_VISIBLE_DEVICES"], "1")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
        self.assertNotIn("MACA_VISIBLE_DEVICES", os.environ)

    def test_none_is_a_noop(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        snapshot = dict(os.environ)
        with metax.device_env(None):
            self.assertEqual(dict(os.environ), snapshot)
        self.assertEqual(dict(os.environ), snapshot)

    def test_restores_on_exception(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        with self.assertRaises(RuntimeError):
            with metax.device_env(2):
                self.assertEqual(os.environ["MACA_VISIBLE_DEVICES"], "2")
                raise RuntimeError("boom")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
        self.assertNotIn("MACA_VISIBLE_DEVICES", os.environ)

    def test_uuid_device_string(self):
        with metax.device_env(UUID1):
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], UUID1)
            self.assertEqual(os.environ["MACA_VISIBLE_DEVICES"], UUID1)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)


# --------------------------------------------------------------------------
# 6. _parse_versions
# --------------------------------------------------------------------------


class TestParseVersions(unittest.TestCase):
    def test_real_show_version_text(self):
        versions = metax._parse_versions(REAL_SHOW_VERSION)
        self.assertEqual(
            versions, {"maca": "3.10.1.11", "kmd": "2.15.9", "bios": "1.25.1.0"}
        )

    def test_missing_keys_are_none(self):
        self.assertEqual(
            metax._parse_versions(""), {"maca": None, "kmd": None, "bios": None}
        )
        self.assertEqual(
            metax._parse_versions("mx-smi  version: 3.100.0\n"),
            {"maca": None, "kmd": None, "bios": None},
        )

    def test_partial_text_fills_only_present_keys(self):
        versions = metax._parse_versions("MACA : 3.10.1.11\nKMD : 2.15.9\n")
        self.assertEqual(versions["maca"], "3.10.1.11")
        self.assertEqual(versions["kmd"], "2.15.9")
        self.assertIsNone(versions["bios"])

    def test_values_stop_at_whitespace(self):
        versions = metax._parse_versions(
            "        MACA                                      : 3.10.1.11 \n"
        )
        self.assertEqual(versions["maca"], "3.10.1.11")


if __name__ == "__main__":
    unittest.main(verbosity=2)
