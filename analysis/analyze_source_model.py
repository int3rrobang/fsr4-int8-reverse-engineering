#!/usr/bin/env python3
"""Extract pass/topology clues from the published FSR4 HLSL without compiling it."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze_hlsl(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    passes = []
    starts = list(re.finditer(r"(?m)^#ifdef\s+MLSR_PASS_(\d+)(?:_(POST))?\s*$", text))
    for i, match in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        body = text[match.start():end]
        function = re.search(
            r"\[numthreads\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\]\s*"
            r"void\s+([A-Za-z_][A-Za-z0-9_]*)", body, re.S)
        operators = []
        for line in body.splitlines():
            s = line.strip()
            if s.startswith("//") and " -> " in s and "(" in s:
                operators.append(s[2:].strip())
        includes = re.findall(r'#include\s+"([^"]+)"', body)
        dword_arrays = [(name, int(count)) for name, count in re.findall(
            r"static\s+const\s+uint\s+([A-Za-z0-9_]+)_dwords\[(\d+)\]", body)]
        tensor_shapes = []
        for dims, comment in re.findall(r"uint[34]\(([^)]+)\),\s*//\s*(logicalSize|storageSize)", body):
            try:
                shape = [int(x.strip()) for x in dims.split(",")]
            except ValueError:
                continue
            tensor_shapes.append({"kind": comment, "shape": shape})
        scales = [float(x) for x in re.findall(r"(?:quantizationScale[^=]*=|// threadGroupStorageByteOffset\s*\n\s*)([-+0-9.eE]+)", body)]
        passes.append({
            "pass": int(match.group(1)), "post": bool(match.group(2)),
            "entry_point": function.group(4) if function else None,
            "numthreads": [int(function.group(j)) for j in range(1, 4)] if function else None,
            "group_shared_size_define": int(re.search(r"ML2C_GROUPSHARED_SIZE\s+(\d+)", body).group(1))
                if re.search(r"ML2C_GROUPSHARED_SIZE\s+(\d+)", body) else None,
            "includes": includes, "operator_summaries": operators,
            "embedded_dword_arrays": [{"name": n, "dwords": c, "bytes": c * 4} for n, c in dword_arrays],
            "embedded_dword_bytes": sum(c * 4 for _, c in dword_arrays),
            "tensor_shapes": tensor_shapes, "quantization_scales": scales,
            "dot4_source_mentions": len(re.findall(r"dot4|Dot4", body)),
        })
    return {"path": str(path), "size": path.stat().st_size, "sha256": digest(path), "passes": passes}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shader-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("analysis/source_model_inventory.json"))
    args = ap.parse_args()
    hlsl_files = sorted(args.shader_root.rglob("*.hlsl"))
    initializers = sorted(args.shader_root.rglob("initializers.bin"))
    record = {
        "shader_root": str(args.shader_root),
        "hlsl": [analyze_hlsl(p) for p in hlsl_files],
        "initializers": [{"path": str(p), "size": p.stat().st_size, "sha256": digest(p)} for p in initializers],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"hlsl_files": len(hlsl_files), "pass_blocks": sum(len(x["passes"]) for x in record["hlsl"]),
                      "initializer_files": len(initializers)}, indent=2))


if __name__ == "__main__":
    main()
