#!/usr/bin/env python3
"""Audit task candidate sources for forbidden implementation routes.

The MetaX rules route this operator to mcTriton (reduction) or MCTlassEx/Base
(GEMM) only. This audit scans Python sources under a candidate directory for:

  * imports of TileLang-MACA / TileOPs-Metax / CuTe-DSL / CUDA frameworks;
  * ``torch.compile`` usage;
  * hand-written CUDA tokens in Python source;
  * ``.cu`` / ``.cuh`` files.

Comments and strings are ignored for the token scan, so documentation that
names a forbidden framework is not flagged; an import or call is.

``--self-test`` builds a temporary tree with one forbidden sample per rule and
requires every sample to be flagged while a clean mcTriton sample passes.
"""
from __future__ import annotations

import argparse
import ast
import io
import sys
import tempfile
import tokenize
from pathlib import Path

FORBIDDEN_IMPORT_ROOTS = {
    "tilelang",
    "tileops",
    "tileops_metax",
    "cutlass",
    "cute",
    "cuda",
    "cupy",
}
FORBIDDEN_NAME_TOKENS = {
    "__global__",
    "__device__",
    "cudaMalloc",
    "cudaMemcpy",
    "cuda_runtime",
}
FORBIDDEN_EXTENSIONS = {".cu", ".cuh"}


def _import_violations(tree: ast.AST, path: Path) -> list[tuple]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    found.append(
                        (path, node.lineno, "import", alias.name)
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    found.append(
                        (path, node.lineno, "import", node.module)
                    )
        elif isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "torch"
                and node.attr == "compile"
            ):
                found.append((path, node.lineno, "call", "torch.compile"))
    return found


def _token_violations(source: str, path: Path) -> list[tuple]:
    found = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            if token.type == tokenize.NAME and token.string in FORBIDDEN_NAME_TOKENS:
                found.append(
                    (path, token.start[0], "token", token.string)
                )
    except tokenize.TokenError:
        pass
    return found


def audit_file(path: Path) -> list[tuple]:
    if path.suffix in FORBIDDEN_EXTENSIONS:
        return [(path, 0, "file-extension", path.suffix)]
    if path.suffix != ".py":
        return []
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return [(path, 0, "unreadable", "cannot read source")]
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [(path, exc.lineno or 0, "syntax-error", str(exc))]
    return _import_violations(tree, path) + _token_violations(source, path)


def audit_tree(root: Path) -> list[tuple]:
    if not root.exists():
        return [(root, 0, "missing", "candidate directory not found")]
    violations = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            violations.extend(audit_file(path))
    return violations


def _self_test() -> int:
    failures = 0
    checks = 0
    with tempfile.TemporaryDirectory(prefix="route-audit-") as tmp:
        root = Path(tmp)
        samples = {
            # One sample per forbidden import root.
            "import_tilelang.py": "import tilelang\n",
            "import_tileops.py": "from tileops import kernel\n",
            "import_tileops_metax.py": "import tileops_metax\n",
            "import_cutlass.py": "from cutlass import gemm\n",
            "import_cute.py": "import cute\n",
            "import_cuda.py": "import cuda\n",
            "import_cupy.py": "import cupy\n",
            # torch.compile attribute call.
            "torch_compile.py": "import torch\nf = torch.compile(lambda x: x)\n",
            # One valid-Python sample per forbidden CUDA name token.
            "cuda_global_name.py": "__global__ = 1\n",
            "cuda_device_name.py": "__device__ = 1\n",
            "cuda_malloc_name.py": "cudaMalloc = lambda size: size\n",
            "cuda_memcpy_name.py": "cudaMemcpy = lambda dst, src, n: n\n",
            "cuda_runtime_name.py": "cuda_runtime = 'forbidden'\n",
            # Hand-written CUDA source by extension.
            "cuda_source.cu": "__global__ void k() {}\n",
            "cuda_header.cuh": "__device__ int f();\n",
            # Allowed: forbidden words in comments or strings are not usage.
            "comment_only.py": "# tilelang and torch.compile are not used here\nimport triton\n",
            "string_only.py": "NOTE = 'tilelang, cute and torch.compile are forbidden'\n",
            "clean.py": (
                "import torch\n"
                "import triton\n"
                "import triton.language as tl\n"
            ),
        }
        for name, content in samples.items():
            (root / name).write_text(content, encoding="utf-8")
        violations = audit_tree(root)
        flagged_files = {path.name for path, _, _, _ in violations}
        expected_flagged = {
            "import_tilelang.py",
            "import_tileops.py",
            "import_tileops_metax.py",
            "import_cutlass.py",
            "import_cute.py",
            "import_cuda.py",
            "import_cupy.py",
            "torch_compile.py",
            "cuda_global_name.py",
            "cuda_device_name.py",
            "cuda_malloc_name.py",
            "cuda_memcpy_name.py",
            "cuda_runtime_name.py",
            "cuda_source.cu",
            "cuda_header.cuh",
        }
        for name in sorted(expected_flagged):
            checks += 1
            if name in flagged_files:
                print(f"PASS flag {name}")
            else:
                failures += 1
                print(f"FAIL {name} was not flagged")
        for name in ("comment_only.py", "string_only.py", "clean.py"):
            checks += 1
            if name not in flagged_files:
                print(f"PASS allow {name}")
            else:
                failures += 1
                print(f"FAIL {name} was falsely flagged")
    print(f"{checks - failures}/{checks} audit checks passed")
    return 0 if failures == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path", default="solution", type=Path,
        help="candidate source directory to audit",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="audit a synthetic tree and require every rule to fire",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()

    violations = audit_tree(args.path)
    if violations:
        for path, line, kind, detail in violations:
            print(f"FAIL {path}:{line}: {kind}: {detail}", file=sys.stderr)
        print(f"{len(violations)} forbidden-route violation(s)", file=sys.stderr)
        return 1
    print(f"PASS no forbidden routes under {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
