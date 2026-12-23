#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate Vega 8 / RDNA 1 instrumented HLSL variants for all 6 FSR 4.1.1
dot4 shader directories:
  reimpl411, reimpl2160, reimpl4320,
  reimpl411_up, reimpl2160_up, reimpl4320_up.

Writes mirrored subdirectories under provider/shaders/vega8_candidates/<dir>/
using `FSR4_VEGA_ZERO_INIT(...)` and `FSR4_DOT4_I8_BOTH(...)` from
`provider/shaders/vega_dot4_fix.hlsli`.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parents[2]
SHADERS = PUBLIC_ROOT / "provider/shaders"
OUT_ROOT = SHADERS / "vega8_candidates"

TARGET_DIRS = (
    "reimpl411",
    "reimpl2160",
    "reimpl4320",
    "reimpl411_up",
    "reimpl2160_up",
    "reimpl4320_up",
)

ENTRY_RE = re.compile(
    r"(\[numthreads\([^\]]+\)\]\s*void\s+[A-Za-z0-9_]+\s*\()([^)]*)(\)\s*\{)",
    re.MULTILINE,
)


def instrument_hlsl(text: str, rel_name: str) -> tuple[str, int]:
    """Inject vega_dot4_fix.hlsli, SV_GroupID zero init, and FSR4_DOT4_I8_BOTH."""
    # Prepend include (resolved via -I bench/shaders or relative ../../vega_dot4_fix.hlsli)
    inc = '#include "../../vega_dot4_fix.hlsli"\n'
    if "vega_dot4_fix.hlsli" not in text:
        text = inc + text

    m = ENTRY_RE.search(text)
    if not m:
        raise ValueError(f"{rel_name}: could not locate [numthreads] entry point")

    prefix, params, suffix = m.group(1), m.group(2), m.group(3)
    gid_match = re.search(r"\buint3\s+([A-Za-z0-9_]+)\s*:\s*SV_GroupID\b", params)
    if gid_match:
        gid_var = gid_match.group(1)
        new_params = params
    else:
        gid_var = "_fsr4_gid"
        sep = ", " if params.strip() else ""
        new_params = f"{params}{sep}uint3 {gid_var} : SV_GroupID"

    replacement = f"{prefix}{new_params}{suffix}\n    FSR4_VEGA_ZERO_INIT({gid_var});"
    text = text[:m.start()] + replacement + text[m.end():]

    text, count = re.subn(r"\bdot4add_i8packed\(", "FSR4_DOT4_I8_BOTH(", text)
    if count == 0:
        raise ValueError(f"{rel_name}: expected dot4add_i8packed calls, found 0")
    return text, count


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Vega-safe HLSL candidates for all 6 shader lanes.")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    # Remove any legacy flat files at out_root/*.hlsl
    if args.out_root.is_dir():
        for old in args.out_root.glob("*.hlsl"):
            old.unlink()

    total_files = 0
    total_sites = 0
    for d in TARGET_DIRS:
        src_dir = SHADERS / d
        if not src_dir.is_dir():
            print(f"WARN: missing {src_dir}")
            continue
        dst_dir = args.out_root / d
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(src_dir.glob("*.hlsl")):
            raw = src.read_text(encoding="utf8")
            if "dot4add_i8packed" not in raw:
                continue
            out_txt, n = instrument_hlsl(raw, f"{d}/{src.name}")
            (dst_dir / src.name).write_text(out_txt, encoding="utf8")
            total_files += 1
            total_sites += n
        print(f"  {d}: done")

    print(f"Generated {total_files} Vega-instrumented HLSL files ({total_sites} dot4 sites) under {args.out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
