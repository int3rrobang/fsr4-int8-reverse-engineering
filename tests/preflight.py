#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One-command CPU preflight for contributors before opening a PR.

Runs:
  1. `py_compile` across all Python scripts in `provider/scripts/`, `eval/`, `tools/report/`, `autoresearch/`, and `tests/`.
  2. Full stdlib `unittest` suite under `tests/` (tier gates, eval gates, DXIL audit,
     DXBC cache, target.json contracts, kernel_pins, mutant anchors, privacy/binary audit).

Exit code: 0 = ready to push; non-zero = fix reported failures first.
"""
from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def check_py_compile() -> list[str]:
    errors: list[str] = []
    globs = (
        "provider/scripts/*.py",
        "eval/*.py",
        "tools/report/*.py",
        "autoresearch/*.py",
        "autoresearch/tests/*.py",
        "tests/*.py",
    )
    count = 0
    for pattern in globs:
        for path in sorted(REPO_ROOT.glob(pattern)):
            count += 1
            try:
                py_compile.compile(str(path), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(str(exc))
    print(f"[py_compile] checked {count} Python files ({len(errors)} errors)")
    return errors


def main() -> int:
    compile_errors = check_py_compile()
    if compile_errors:
        for err in compile_errors:
            print(err, file=sys.stderr)
        return 1

    loader = unittest.TestLoader()
    suite = loader.discover(str(REPO_ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
