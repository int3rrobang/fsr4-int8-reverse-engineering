#!/usr/bin/env python3
"""Compile all deduplicated INT8 pass-13/output variants and match a target DLL.

Invokes FidelityFX_SC as a data-producing compiler but never loads or executes the DLL.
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
    array = text.split("_data[] = {", 1)[1].split("};", 1)[0]
    return bytes(int(value, 16) for value in re.findall(r"0x([0-9a-fA-F]{2})", array))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffx-sc", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, required=True, help="Kits/FidelityFX directory")
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/recompiled"))
    parser.add_argument("--result", type=Path, default=Path("analysis/source_build_matches_post_original.json"))
    args = parser.parse_args()

    dll_data = args.dll.read_bytes()
    dll_hashes = {}
    for container in scan_shaders(dll_data):
        blob = dll_data[container["offset"]:container["offset"] + container["size"]]
        dll_hashes.setdefault(hashlib.sha256(blob).hexdigest(), []).append(container["offset"])

    records = []
    for quality in QUALITIES:
        output = args.out_dir / f"post13_{quality}"
        output.mkdir(parents=True, exist_ok=True)
        name = f"fsr4_model_v07_i8_{quality}_13"
        source = args.sdk / "upscalers" / "fsr4" / "internal" / "shaders" / f"fsr4_model_v07_i8_{quality}" / "post.hlsl"
        command = [
            str(args.ffx_sc), "-deps=gcc", "-enable-16bit-types", "-HV", "2021", "-O3",
            "-T", "cs_6_6", "-no-warnings", "-embed-arguments", "-reflection",
            "-DFFX_MLSR_COLORSPACE={0,1,2,3}",
            "-DFFX_MLSR_AUTOEXPOSURE_ENABLED={0,1}",
            "-DFFX_MLSR_RESOLUTION={0,1,2}",
            "-DFFX_DEBUG_VISUALIZE={0,1}",
            "-E", "main", f"-name={name}",
            "-I", str(args.sdk / "upscalers" / "fsr4" / "dx12"),
            "-I", str(args.sdk / "upscalers" / "fsr4" / "include" / "gpu" / "fsr4"),
            "-I", str(args.sdk / "api" / "internal" / "dx12"),
            f"-output={output}", str(source),
        ]
        process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        if process.returncode != 0:
            raise SystemExit(f"{quality} compile failed ({process.returncode}):\n{process.stdout}\n{process.stderr}")
        headers = sorted(path for path in output.glob(f"{name}_*.h") if "_permutations" not in path.name)
        if len(headers) != 30:
            raise SystemExit(f"{quality}: expected 30 deduplicated headers, found {len(headers)}")
        for header in headers:
            blob = extract_generated_blob(header)
            digest = hashlib.sha256(blob).hexdigest()
            records.append({
                "quality": quality,
                "name": name,
                "command": command,
                "compiler_exit_code": process.returncode,
                "compiler_stdout": process.stdout,
                "compiler_stderr": process.stderr,
                "generated_header": str(header),
                "blob_size": len(blob),
                "sha256": digest,
                "dll_offsets": dll_hashes.get(digest, []),
            })
        print(f"{quality}: generated={len(headers)} matches={sum(bool(record['dll_offsets']) for record in records if record['quality'] == quality)}")

    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps({
        "compiled": len(records),
        "matched_exactly": sum(bool(record["dll_offsets"]) for record in records),
        "failed": sum(record["compiler_exit_code"] != 0 for record in records),
    }, indent=2))


if __name__ == "__main__":
    main()
