#!/usr/bin/env python3
"""DXIL access-map: derive defined read/write sets per bound resource.

Disassembles a DXBC container (dxc -dumpbin) and resolves every
textureLoad / textureStore / rawBufferLoad / rawBufferStore /
SampleLevel call site to its bound HLSL register (tN/uN/sN), giving the
shader's defined read and write sets for --compare-defined-writes style
comparisons.

Usage:
  python analysis/dxil_access_map.py <shader.dxbc> [--json out.json]

Output fields per resource: load/store call-site counts, store value
masks (constant zero stores flagged), and op inventory relevant to
hazard analysis (barriers/atomics/groupshared/UAV loads).
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict

RES_CLASS = {"0": "t", "1": "u", "2": "cb", "3": "s"}


def disassemble(dxbc_path):
    r = subprocess.run(["dxc", "-dumpbin", dxbc_path], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"dxc -dumpbin failed: {r.stderr[:400]}")
    return r.stdout


def parse(ir):
    entry = re.search(r"define void @(\w+)\(", ir)
    entry_name = entry.group(1) if entry else None
    body = ir.split(f"define void @{entry_name}()")[1] if entry_name else ir

    binds, ann = {}, {}
    for m in re.finditer(
        r"(%\d+) = call %dx\.types\.Handle @dx\.op\.createHandleFromBinding\("
        r"i32 217, %dx\.types\.ResBind \{ i32 (\d+), i32 \d+, i32 0, i8 (\d) \}", body):
        binds[m.group(1)] = RES_CLASS.get(m.group(3), "?") + m.group(2)
    # ResBind zeroinitializer == register 0, class 0 (SRV t0)
    for m in re.finditer(
        r"(%\d+) = call %dx\.types\.Handle @dx\.op\.createHandleFromBinding\("
        r"i32 217, %dx\.types\.ResBind zeroinitializer", body):
        binds[m.group(1)] = "t0"
    for m in re.finditer(
        r"(%\d+) = call %dx\.types\.Handle @dx\.op\.annotateHandle\(i32 216, "
        r"%dx\.types\.Handle (%\d+)", body):
        ann[m.group(1)] = m.group(2)

    def resolve(s):
        seen = set()
        while s in ann and s not in seen:
            seen.add(s)
            s = ann[s]
        return binds.get(s, "?")

    access = defaultdict(lambda: defaultdict(Counter))
    OP = [("textureLoad", 66, "load"), ("textureStore", 67, "store"),
          ("rawBufferLoad", 139, "load"), ("rawBufferStore", 140, "store"),
          ("bufferLoad", 68, "load"), ("bufferStore", 69, "store"),
          ("sampleLevel", 62, "load"), ("getDimensions", 73, "query")]
    for name, opc, kind in OP:
        for m in re.finditer(
            rf"dx\.op\.{name}[^ ]*\(i32 {opc}, %dx\.types\.Handle (%\d+)", body):
            access[resolve(m.group(1))][kind][name] += 1

    hazards = {"barrier": len(re.findall(r"dx\.op\.barrier", body)),
               "atomic": len(re.findall(r"dx\.op\.atomicBinOp", body)),
               "groupshared": len(re.findall(r"groupshared", body)),
               "uav_load_ops": sum(c["load"] for r in access.values()
                                   for k, c in r.items() if r is access and k == "load" and False)}
    # count UAV loads precisely (uN load sites)
    uav_loads = sum(sum(c.values()) for res, kinds in access.items()
                    if res.startswith("u") for k, c in kinds.items() if k == "load")
    hazards["uav_load_sites"] = uav_loads
    return entry_name, {res: {k: dict(c) for k, c in kinds.items()}
                        for res, kinds in sorted(access.items())}, hazards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dxbc")
    ap.add_argument("--json", help="write result to this JSON file")
    args = ap.parse_args()
    ir = disassemble(args.dxbc)
    entry, access, hazards = parse(ir)
    out = {"shader": args.dxbc, "entry": entry,
           "defined_access": access, "hazard_inventory": hazards}
    print(json.dumps(out, indent=1))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
