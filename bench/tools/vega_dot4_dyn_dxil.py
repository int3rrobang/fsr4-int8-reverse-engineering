#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""DXIL IR pass and auditor for the Vega / RDNA 1 amdxc64.dll dot4AddPacked bug.

On GPUs without native v_dot4_i32_i8 (Vega gfx900/gfx902/gfx904/gfx90c and
RDNA 1 gfx1010), Windows amdxc64.dll miscompiles dx.op.dot4AddPacked.i32
(opcode 163) when either packed int8 operand is a compile-time constant (or
constant-folded from alloca/phi weight tables), zero-extending extracted bytes
(0x80 -> +128) instead of sign-extending (-128).

Modes:
  1. Rewrite mode (stdin -> stdout):
       dxc -dumpbin shader.dxil | python vega_dot4_dyn_dxil.py > fixed.ll
     Wraps every non-memory-loaded operand of dx.op.dot4AddPacked.i32 with
     `xor i32 <op>, %__vega_zero`, where `%__vega_zero = lshr i32 groupId.x, 31`
     (always 0 at runtime since D3D12 max dispatch per dimension is 65535).

  2. Verify / Audit mode (--verify <shader.dxbc|shader.ll> [--dxc path]):
     Audits one or more compiled DXBC/DXIL shaders or LLVM IR dumps and exits
     non-zero if any dx.op.dot4AddPacked.i32 call has a bare literal or
     constant-foldable operand unprotected by a dynamic XOR/load.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

DOT4_RE = re.compile(
    r"^(\s*)(%[\w.]+ = (?:tail )?call i32 @dx\.op\.dot4AddPacked\.i32\("
    r"i32 163, i32 [^,]+, )i32 ([^,]+), i32 ([^)]+)(\).*)$"
)
LITERAL_RE = re.compile(r"^-?\d+$")
DEF_RE = re.compile(r"^\s*(%[\w.]+)\s*=\s*(.+)$")

DYNAMIC_SOURCES = (
    "@dx.op.rawBufferLoad.",
    "@dx.op.bufferLoad.",
    "@dx.op.cbufferLoadLegacy.",
    "@dx.op.cbufferLoad.",
    "@dx.op.textureLoad.",
    "@dx.op.groupId.",
    "@dx.op.threadId.",
    "@dx.op.flattenedThreadIdInGroup.",
)


def trace_dynamic_ssa(lines):
    """Find SSA values guaranteed to be runtime-dynamic (hardware loads,
    pack4x8, or bitwise/arithmetic ops depending on a dynamic value such as
    groupId.x >> 31 XOR)."""
    res_handles = set()
    dyn = set()
    # Two-pass propagation handles straight-line defs and XOR barriers.
    for _ in range(3):
        for line in lines:
            m = DEF_RE.match(line)
            if not m:
                continue
            name, rhs = m.group(1), m.group(2)
            if any(op in rhs for op in DYNAMIC_SOURCES):
                res_handles.add(name)
                dyn.add(name)
            elif rhs.startswith("extractvalue "):
                em = re.search(r"(%[\w.]+),", rhs)
                if em and em.group(1) in res_handles:
                    dyn.add(name)
            elif "@dx.op.pack4x8." in rhs:
                dyn.add(name)
            elif any(rhs.startswith(op) for op in ("xor ", "lshr ", "ashr ", "and ", "or ", "add ")):
                refs = re.findall(r"%[\w.]+", rhs)
                if any(r in dyn for r in refs):
                    dyn.add(name)
    return dyn


def audit_ir(text: str):
    """Return dict summarizing dot4AddPacked safety for Vega/RDNA1."""
    lines = text.splitlines()
    dyn = trace_dynamic_ssa(lines)
    total_calls = 0
    unsafe_calls = 0
    unsafe_operands = 0
    literal_operands = 0
    for line in lines:
        m = DOT4_RE.match(line)
        if not m:
            continue
        total_calls += 1
        a_s, b_s = m.group(3).strip(), m.group(4).strip()
        a_lit = LITERAL_RE.match(a_s) is not None
        b_lit = LITERAL_RE.match(b_s) is not None
        a_unsafe = a_lit or (a_s not in dyn)
        b_unsafe = b_lit or (b_s not in dyn)
        if a_lit:
            literal_operands += 1
        if b_lit:
            literal_operands += 1
        if a_unsafe or b_unsafe:
            unsafe_calls += 1
            unsafe_operands += int(a_unsafe) + int(b_unsafe)
    return {
        "total_dot4_calls": total_calls,
        "unsafe_dot4_calls": unsafe_calls,
        "unsafe_operands": unsafe_operands,
        "literal_operands": literal_operands,
        "vega_safe": unsafe_calls == 0,
    }


def rewrite_ir(text: str, literals_only: bool = False):
    """Wrap unsafe dot4AddPacked operands with `xor i32 <op>, %__vega_zero`."""
    lines = text.split("\n")
    dyn = set() if literals_only else trace_dynamic_ssa(lines)
    out = []
    n_calls = 0
    n_ops = 0

    for line in lines:
        m = DOT4_RE.match(line)
        if m:
            indent, prefix, a_op, b_op, suffix = m.groups()
            a_s, b_s = a_op.strip(), b_op.strip()
            if literals_only:
                wrap_a = LITERAL_RE.match(a_s) is not None
                wrap_b = LITERAL_RE.match(b_s) is not None
            else:
                wrap_a = (LITERAL_RE.match(a_s) is not None) or (a_s not in dyn)
                wrap_b = (LITERAL_RE.match(b_s) is not None) or (b_s not in dyn)
            if wrap_a or wrap_b:
                n_calls += 1
                if wrap_a:
                    n_ops += 1
                    a_new = f"%__vega_d.{n_ops}"
                    out.append(f"{indent}{a_new} = xor i32 {a_s}, %__vega_zero")
                    a_s = a_new
                if wrap_b:
                    n_ops += 1
                    b_new = f"%__vega_d.{n_ops}"
                    out.append(f"{indent}{b_new} = xor i32 {b_s}, %__vega_zero")
                    b_s = b_new
                out.append(f"{indent}{prefix}i32 {a_s}, i32 {b_s}{suffix}")
                continue
        out.append(line)

    if n_ops == 0:
        return text, 0, 0

    def_idx = next(
        (i for i, l in enumerate(out) if re.match(r"^define\s+void\s+@", l) and l.rstrip().endswith("{")),
        None,
    )
    if def_idx is None:
        raise RuntimeError("Could not locate compute shader entry function definition")

    ins = def_idx + 1
    while ins < len(out):
        st = out[ins].strip()
        if not st or st.startswith(";") or st.endswith(":"):
            ins += 1
            continue
        break
    while ins < len(out) and "= alloca " in out[ins]:
        ins += 1

    out[ins:ins] = [
        "  %__vega_gid = call i32 @dx.op.groupId.i32(i32 94, i32 0)",
        "  %__vega_zero = lshr i32 %__vega_gid, 31",
    ]

    if not any(l.startswith("declare i32 @dx.op.groupId.i32(") for l in out):
        rn_attr = None
        max_attr = -1
        last_attr_idx = None
        last_decl_idx = None
        for i, l in enumerate(out):
            am = re.match(r"^attributes #(\d+) = \{(.+)\}", l)
            if am:
                num = int(am.group(1))
                max_attr = max(max_attr, num)
                last_attr_idx = i
                if set(am.group(2).split()) == {"nounwind", "readnone"}:
                    rn_attr = num
            if l.startswith("declare "):
                last_decl_idx = i
        need_attr = rn_attr is None
        if need_attr:
            rn_attr = max_attr + 1
        decl_lines = [
            "; Function Attrs: nounwind readnone",
            f"declare i32 @dx.op.groupId.i32(i32, i32) #{rn_attr}",
        ]
        if last_decl_idx is not None:
            out[last_decl_idx + 1 : last_decl_idx + 1] = decl_lines
            if last_attr_idx is not None and last_attr_idx > last_decl_idx:
                last_attr_idx += len(decl_lines)
        else:
            close_idx = next(i for i in range(ins, len(out)) if out[i].strip() == "}")
            out[close_idx + 1 : close_idx + 1] = [""] + decl_lines
            if last_attr_idx is not None and last_attr_idx > close_idx:
                last_attr_idx += len(decl_lines) + 1
        if need_attr:
            attr_line = f"attributes #{rn_attr} = {{ nounwind readnone }}"
            if last_attr_idx is not None:
                out.insert(last_attr_idx + 1, attr_line)
            else:
                out.append(attr_line)

    return "\n".join(out), n_calls, n_ops


def main():
    ap = argparse.ArgumentParser(description="Vega/RDNA1 dot4AddPacked DXIL rewriter and auditor.")
    ap.add_argument("--verify", nargs="+", help="Audit compiled .dxbc/.dxil or .ll files for Vega dot4 safety")
    ap.add_argument("--dxc", default="dxc", help="Path to dxc binary (used with --verify on binary shaders)")
    ap.add_argument("--literals-only", action="store_true", help="Only wrap bare integer literals in rewrite mode")
    args = ap.parse_args()

    if args.verify:
        all_ok = True
        env = os.environ.copy()
        dxc_path = Path(args.dxc)
        if dxc_path.exists():
            lib_dir = dxc_path.parent.parent / "lib"
            if lib_dir.exists():
                env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        for target in args.verify:
            p = Path(target)
            if p.suffix.lower() in (".ll", ".txt"):
                ir = p.read_text(encoding="utf-8", errors="ignore")
            else:
                r = subprocess.run([args.dxc, "-dumpbin", str(p)], capture_output=True, text=True, env=env)
                if r.returncode != 0:
                    print(f"FAIL {p}: dxc -dumpbin returned {r.returncode}: {r.stderr.strip()}", file=sys.stderr)
                    all_ok = False
                    continue
                ir = r.stdout
            res = audit_ir(ir)
            status = "SAFE" if res["vega_safe"] else "UNSAFE"
            print(
                f"[{status}] {p.name}: dot4_calls={res['total_dot4_calls']} "
                f"unsafe_calls={res['unsafe_dot4_calls']} literal_ops={res['literal_operands']}"
            )
            if not res["vega_safe"]:
                all_ok = False
        sys.exit(0 if all_ok else 2)

    src = sys.stdin.read()
    dst, n_calls, n_ops = rewrite_ir(src, literals_only=args.literals_only)
    sys.stdout.write(dst)
    print(f"vega_dot4_dyn_dxil: wrapped {n_ops} operand(s) across {n_calls} dot4AddPacked call(s)", file=sys.stderr)


if __name__ == "__main__":
    main()
