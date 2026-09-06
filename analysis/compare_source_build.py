#!/usr/bin/env python3
"""Compile a deterministic INT8 source sample and match containers in a target DLL.

This invokes FidelityFX_SC and DXC, but never loads or executes the target DLL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from analyze_dlls import scan_shaders

QUALITIES = ("native", "quality", "balanced", "performance", "drs", "ultraperf")


def extract_generated_blob(header: Path) -> bytes:
    text = header.read_text(encoding="utf-8", errors="replace")
    try:
        array = text.split("_data[] = {", 1)[1].split("};", 1)[0]
    except IndexError as exc:
        raise ValueError(f"cannot find generated data array in {header}") from exc
    return bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", array))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffx-sc", type=Path, required=True)
    ap.add_argument("--sdk", type=Path, required=True, help="Kits/FidelityFX directory")
    ap.add_argument("--dll", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("analysis/recompiled"))
    ap.add_argument("--result", type=Path, default=Path("analysis/source_build_matches.json"))
    ap.add_argument("--all", action="store_true", help="compile all 216 quality/resolution/pass combinations")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.all:
        samples = [(q, r, p) for q in QUALITIES for r in (1080, 2160, 4320) for p in range(1, 13)]
    else:
        # Every neural pass for one preset, every preset at one pass, and every resolution.
        samples = [("quality", 1080, p) for p in range(1, 13)]
        samples += [(q, 1080, 1) for q in QUALITIES if q != "quality"]
        samples += [("quality", r, 1) for r in (2160, 4320)]

    dll_data = args.dll.read_bytes()
    dll_hashes = {}
    for container in scan_shaders(dll_data):
        blob = dll_data[container["offset"]:container["offset"] + container["size"]]
        dll_hashes.setdefault(hashlib.sha256(blob).hexdigest(), []).append(container["offset"])

    records = []
    for quality, resolution, pass_id in samples:
        name = f"fsr4_model_v07_i8_{quality}_{resolution}_{pass_id}"
        source = args.sdk / "upscalers" / "fsr4" / "internal" / "shaders" / f"fsr4_model_v07_i8_{quality}" / f"passes_{resolution}.hlsl"
        command = [
            str(args.ffx_sc), "-deps=gcc", "-enable-16bit-types", "-HV", "2021", "-O3",
            "-T", "cs_6_6", "-no-warnings", "-embed-arguments", "-reflection",
            f"-DMLSR_PASS_{pass_id}=1", "-E", f"fsr4_model_v07_i8_pass{pass_id}", f"-name={name}",
            "-I", str(args.sdk / "upscalers" / "fsr4" / "dx12"),
            "-I", str(args.sdk / "api" / "internal" / "dx12"),
            f"-output={args.out_dir}", str(source),
        ]
        before = {p for p in args.out_dir.glob(f"{name}_*.h") if "_permutations" not in p.name}
        proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        candidates = sorted({p for p in args.out_dir.glob(f"{name}_*.h") if "_permutations" not in p.name} - before)
        if not candidates:
            candidates = sorted((p for p in args.out_dir.glob(f"{name}_*.h") if "_permutations" not in p.name),
                                key=lambda p: p.stat().st_mtime, reverse=True)
        record = {"quality": quality, "resolution": resolution, "pass": pass_id, "name": name,
                  "command": command, "compiler_exit_code": proc.returncode,
                  "compiler_stdout": proc.stdout, "compiler_stderr": proc.stderr,
                  "generated_header": str(candidates[0]) if candidates else None,
                  "blob_size": None, "sha256": None, "compiled_blob": None, "dll_offsets": []}
        if proc.returncode == 0 and candidates:
            blob = extract_generated_blob(candidates[0])
            digest = hashlib.sha256(blob).hexdigest()
            blob_path = args.out_dir / f"{name}.dxbc"
            blob_path.write_bytes(blob)
            record.update({"blob_size": len(blob), "sha256": digest, "compiled_blob": str(blob_path),
                           "dll_offsets": dll_hashes.get(digest, [])})
        records.append(record)
        print(f"{name}: exit={proc.returncode} matches={len(record['dll_offsets'])}")

    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(records, indent=2), encoding="utf-8")
    matched = sum(bool(r["dll_offsets"]) for r in records)
    print(json.dumps({"compiled": len(records), "matched_exactly": matched, "failed": sum(r["compiler_exit_code"] != 0 for r in records)}, indent=2))


if __name__ == "__main__":
    main()
