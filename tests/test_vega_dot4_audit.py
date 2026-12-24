#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for provider/scripts/vega_dot4_dyn_dxil.py DXIL auditor & rewriter."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "provider" / "scripts"))

import vega_dot4_dyn_dxil as vd  # noqa: E402

SAFE_IR = """\
define void @main() {
entry:
  %raw = call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle %h, i32 0, i32 0, i8 15, i32 4)
  %a = extractvalue %dx.types.ResRet.i32 %raw, 0
  %b = extractvalue %dx.types.ResRet.i32 %raw, 1
  %acc = call i32 @dx.op.dot4AddPacked.i32(i32 163, i32 0, i32 %a, i32 %b)
  ret void
}
"""

UNSAFE_LITERAL_IR = """\
define void @main() {
entry:
  %raw = call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle %h, i32 0, i32 0, i8 15, i32 4)
  %a = extractvalue %dx.types.ResRet.i32 %raw, 0
  %acc = call i32 @dx.op.dot4AddPacked.i32(i32 163, i32 0, i32 %a, i32 -2139062144)
  ret void
}
attributes #0 = { nounwind }
"""

UNSAFE_STATIC_SSA_IR = """\
define void @main() {
entry:
  %raw = call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle %h, i32 0, i32 0, i8 15, i32 4)
  %a = extractvalue %dx.types.ResRet.i32 %raw, 0
  %w = phi i32 [ 12345, %entry ]
  %acc = call i32 @dx.op.dot4AddPacked.i32(i32 163, i32 0, i32 %a, i32 %w)
  ret void
}
"""


class TestVegaDot4Audit(unittest.TestCase):
    def test_safe_dynamic_loads_pass(self):
        res = vd.audit_ir(SAFE_IR)
        self.assertTrue(res["vega_safe"])
        self.assertEqual(res["total_dot4_calls"], 1)
        self.assertEqual(res["unsafe_dot4_calls"], 0)
        self.assertEqual(res["literal_operands"], 0)

    def test_unsafe_literal_fails_and_rewrite_fixes_it(self):
        before = vd.audit_ir(UNSAFE_LITERAL_IR)
        self.assertFalse(before["vega_safe"])
        self.assertEqual(before["unsafe_dot4_calls"], 1)
        self.assertEqual(before["literal_operands"], 1)

        rewritten, n_calls, n_ops = vd.rewrite_ir(UNSAFE_LITERAL_IR)
        self.assertEqual(n_calls, 1)
        self.assertEqual(n_ops, 1)
        self.assertIn("@dx.op.groupId.i32", rewritten)
        self.assertIn("%__vega_zero = lshr i32 %__vega_gid, 31", rewritten)

        after = vd.audit_ir(rewritten)
        self.assertTrue(after["vega_safe"])
        self.assertEqual(after["unsafe_dot4_calls"], 0)

        # Idempotency: rewriting already-safe IR does 0 changes.
        again, c2, o2 = vd.rewrite_ir(rewritten)
        self.assertEqual((c2, o2), (0, 0))
        self.assertEqual(again, rewritten)

    def test_unsafe_static_ssa_fails_and_rewrite_fixes_it(self):
        before = vd.audit_ir(UNSAFE_STATIC_SSA_IR)
        self.assertFalse(before["vega_safe"])
        self.assertEqual(before["unsafe_operands"], 1)
        self.assertEqual(before["literal_operands"], 0)

        rewritten, n_calls, n_ops = vd.rewrite_ir(UNSAFE_STATIC_SSA_IR)
        self.assertEqual((n_calls, n_ops), (1, 1))
        self.assertTrue(vd.audit_ir(rewritten)["vega_safe"])


if __name__ == "__main__":
    unittest.main()
