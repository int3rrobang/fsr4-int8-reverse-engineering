#!/usr/bin/env python3
"""Carve the t18 initializer out of an official AMD provider DLL you supply
yourself. (All 28 passes are reimplemented from MIT-distributed sources, so
no AMD shader containers are needed — only the runtime weight blob.)

What it extracts (nothing AMD is vendored in this repo):
  - the 131072-byte t18 initializer blob (SHA-256 pinned below), which lives
    verbatim in the official DLL

The DLL itself is only read, never executed. Provenance note: the reference
source is the AMD-signed 4.1.1 provider (28,761,864 bytes) that AMD
distributed under MIT (see NOTICE.md); any official 4.1.1 variant carrying
the same weights works, since the extracted bytes are hash-verified.

Usage:
    python provider/scripts/extract_411_official.py --dll <path/to/amd_fidelityfx_upscaler_dx12.dll> --out-dir <dir>

Exit 2 (fail-closed) unless t18 is found and verified.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parents[2]
DEFAULT_MANIFEST = PUBLIC_ROOT / "provider/shaders/reimpl411/manifest_411_quality_p4.json"

T18_SIZE = 131072
T18_SHA256 = "a54e552ff69a3f7199861417f7ae461d1f67f636ab532c6ec9d8ea5d2963735a"
# Ultra Performance initializer (preset 5). Present in the official 4.1.1 DLL
# 131072 bytes after the quality t18 (sha-verified scan hit at 0xc24a00).
T18_UP_SHA256 = "3c42fc6eabfa9b5b1e489df0e9b2f58e3f9fa22048c584f6839bb27d32a0640e"


def find_blob(mv, want_sha: str):
    """Locate a T18_SIZE blob by SHA-256. Cascade strides: 4096 -> 512 -> 16."""
    for stride in (4096, 512, 16):
        for cand in range(0, len(mv) - T18_SIZE + 1, stride):
            if hashlib.sha256(mv[cand:cand + T18_SIZE]).hexdigest() == want_sha:
                return cand
    return None


def parse_dxbc(data: bytes, off: int):
    """Return the total DXBC container length at off, or None if invalid."""
    if off + 32 > len(data) or data[off:off + 4] != b"DXBC":
        return None
    try:
        version, total, count = struct.unpack_from("<III", data, off + 20)
    except struct.error:
        return None
    if version != 1 or total < 32 + 4 * count or off + total > len(data) or count > 128:
        return None
    try:
        offsets = struct.unpack_from(f"<{count}I", data, off + 32) if count else ()
        for rel in offsets:
            if rel + 8 > total:
                return None
            tag = data[off + rel:off + rel + 4]
            (size,) = struct.unpack_from("<I", data, off + rel + 4)
            if rel + 8 + size > total or not all(32 <= b < 127 for b in tag):
                return None
    except struct.error:
        return None
    return total


def main():
    ap = argparse.ArgumentParser(description="Extract the 4.1.1 t18 initializer from an official AMD DLL.")
    ap.add_argument("--dll", required=True, help="path to your official amd_fidelityfx_upscaler_dx12.dll")
    ap.add_argument("--out-dir", required=True, help="writes t18.bin + extraction_receipt.json")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = ap.parse_args()

    dll = Path(args.dll).read_bytes()
    print(f"dll: {args.dll} ({len(dll)} bytes, sha256 {hashlib.sha256(dll).hexdigest()})")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Offsets vary by DLL revision and are not page-aligned (observed
    # 0xc04a00 ends in 0xA00). memoryview avoids slice copies.
    mv = memoryview(dll)
    receipt = {
        "dll_sha256": hashlib.sha256(dll).hexdigest(),
        "dll_size": len(dll),
        "containers": {},
    }
    for name, sha, fname in (("t18", T18_SHA256, "t18.bin"),
                             ("t18_up", T18_UP_SHA256, "t18_up.bin")):
        off = find_blob(mv, sha)
        if off is None:
            print(f"{name} blob not found (fail-closed, nothing written)")
            return 2
        (out / fname).write_bytes(dll[off:off + T18_SIZE])
        print(f"  {name}: offset {hex(off)} ({T18_SIZE} B, sha verified)")
        receipt[name] = {"offset": off, "size": T18_SIZE, "sha256": sha}
    (out / "extraction_receipt.json").write_text(json.dumps(receipt, indent=1))
    print(f"receipt: {out / 'extraction_receipt.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
