"""Task-local adapter for the DEPLOYED MetaX fused-add RMSNorm baseline.

Baseline kind: **binary / API baseline**.

The deployed call chain, verified in the installed packages (see
docs/baseline_source.md for versions and the loaded .so):

    RMSNorm.forward_cuda (residual is not None, no quant, no HF cast)
      -> sglang.srt.layers.layernorm.fused_add_rmsnorm
         (module-level name imported at layernorm.py:164:
          ``from sgl_kernel import fused_add_rmsnorm``)
      -> sgl_kernel.elementwise.fused_add_rmsnorm(input, residual, weight, eps,
         enable_pdl=None)   [plain Python wrapper: dtype/dynamo check]
      -> flashinfer.norm.fused_add_rmsnorm  (registered custom op
         "flashinfer::fused_add_rmsnorm", mutates_args=("input", "residual");
         enable_pdl forced to False on MetaX)
      -> get_module_attr("fused_add_rmsnorm") -> AOT flashinfer/data/aot/norm/norm.so

This adapter calls ``sgl_kernel.fused_add_rmsnorm`` -- the EXACT symbol the
capture hooked (sglang.srt.layers.layernorm.fused_add_rmsnorm is that same
function object). SGLang itself is never imported (task-local isolation);
sgl_kernel does not import sglang.

IN-PLACE semantics (from the shipped norm.cuh, FusedAddRMSNormKernel*):
    s        = float(input) + float(residual)          # fp32 add
    residual = bf16(s)                                 # rounded store
    input    = bf16(s * rsqrt(mean(s^2) + eps) * weight)  # fp32 s, pre-rounding
Both buffers are mutated; the return value is None.

No tensor is allocated here. The caller passes the two buffers to mutate.

Identity is ASSERTED, not just recorded: the loaded .so must be the pinned
flashinfer AOT module with the pinned sha256, and the baseline package
versions must match. Drift raises instead of silently measuring a different
baseline.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import os

import torch
from sgl_kernel import fused_add_rmsnorm as _deployed_fused_add_rmsnorm

EXPECTED_BINARY_SUFFIX = "flashinfer/data/aot/norm/norm.so"
EXPECTED_BINARY_SHA256 = (
    "5b59e5aff217449ce2cf970f5c7ecc23d7fad60ed4c74a41057650ef5f2cc24a"
)
EXPECTED_VERSIONS = {
    "sgl_kernel": "0.4.6.post1",
    "flashinfer": "0.2.6+metax3.10.1.3torch2.10",
}

_SHA_CACHE: dict[str, tuple[int, int, str]] = {}


def fused_add_rmsnorm_baseline(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    # enable_pdl left at its default None: the deployed wrapper passes None to
    # flashinfer, which forces False on MetaX. Same as the captured call.
    _deployed_fused_add_rmsnorm(x, residual, weight, eps)


def loaded_binary_path(expected_suffix: str | None = None) -> str:
    """The exact AOT module backing this call, read from the live process map.

    Call AFTER the first baseline invocation: the AOT module is loaded lazily.
    Raises if the pinned module is not present, so a drifted package cannot be
    silently measured."""
    suffix = expected_suffix or EXPECTED_BINARY_SUFFIX
    try:
        with open("/proc/self/maps", encoding="utf-8") as handle:
            for line in handle:
                path = line.split()[-1]
                if path.endswith(suffix):
                    return path
    except OSError as exc:
        raise RuntimeError(f"cannot read /proc/self/maps: {exc}") from exc
    raise RuntimeError(
        f"deployed baseline module ending with {suffix!r} is not loaded; "
        "the baseline package may have drifted"
    )


def _sha256_file(path: str, force: bool = False) -> str:
    try:
        stat = os.stat(path)
        key = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        key = None
    cached = _SHA_CACHE.get(path)
    if not force and cached is not None and key is not None and cached[:2] == key:
        return cached[2]
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    if key is not None:
        _SHA_CACHE[path] = (key[0], key[1], sha)
    return sha


def assert_loaded_binary(expected_suffix: str | None = None,
                         expected_sha256: str | None = None,
                         force: bool = False) -> str:
    """Pin the executing baseline binary: path suffix AND sha256."""
    suffix = expected_suffix or EXPECTED_BINARY_SUFFIX
    expected = expected_sha256 or EXPECTED_BINARY_SHA256
    path = loaded_binary_path(expected_suffix=suffix)
    actual = _sha256_file(path, force=force)
    if actual != expected:
        raise RuntimeError(
            f"baseline binary drift: {path} sha256 {actual} != expected {expected}"
        )
    return path


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        pass
    try:
        module = importlib.import_module(name)
        return getattr(module, "__version__", None)
    except Exception:
        return None


def assert_baseline_callable() -> None:
    """The bound baseline symbol must still be `sgl_kernel.fused_add_rmsnorm`.

    Monkey-patching the module attribute (or installing a different callable
    into shared framework runtime state) would make every measured baseline
    call a different function; refuse it instead of measuring a patched path.
    """
    import sgl_kernel

    current = getattr(sgl_kernel, "fused_add_rmsnorm", None)
    if current is not _deployed_fused_add_rmsnorm:
        raise RuntimeError(
            "baseline callable drift: sgl_kernel.fused_add_rmsnorm is no longer "
            "the symbol this adapter bound (monkey-patched runtime state)"
        )


def assert_versions(expected: dict[str, str] | None = None) -> None:
    """Pin the baseline package versions; drift raises."""
    wanted = expected or EXPECTED_VERSIONS
    problems = []
    for name, want in wanted.items():
        got = _package_version(name)
        if got != want:
            problems.append(f"{name}: expected {want!r}, got {got!r}")
    if problems:
        raise RuntimeError("baseline package version drift: " + "; ".join(problems))
