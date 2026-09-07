#!/usr/bin/env python3
"""Carve the non-reimplemented bits of the 4.1.1 provider out of an official
AMD provider DLL you supply yourself.

What it extracts (nothing AMD is vendored in this repo):
  - the 16 wanted shader containers (PRE, POST, unvalidated epilogues 13-25
    and unvalidated neural passes 12-24), matched by SHA-256 against the pins
    in bench/shaders/reimpl411/manifest_411_quality_p4.json
  - the 131072-byte t18 initializer blob (SHA-256 pinned below), which lives
    verbatim in the official DLL

The DLL itself is only read, never executed. Provenance note: the reference
source is the AMD-signed 4.1.1 provider (28,761,864 bytes) that AMD
distributed under MIT (see NOTICE.md); any official 4.1.1 variant carrying
the same containers works, since every extracted byte is hash-verified.

Usage:
    python bench/tools/extract_411_official.py --dll <path/to/amd_fidelityfx_upscaler_dx12.dll> --out-dir <dir>

Exit 2 (fail-closed) unless all 16 containers and t18 are found and verified.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parents[2]
DEFAULT_MANIFEST = PUBLIC_ROOT / "bench/shaders/reimpl411/manifest_411_quality_p4.json"

T18_SIZE = 131072
T18_SHA256 = "a54e552ff69a3f7199861417f7ae461d1f67f636ab532c6ec9d8ea5d2963735a"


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
    ap = argparse.ArgumentParser(description="Extract 4.1.1 containers + t18 from an official AMD DLL.")
    ap.add_argument("--dll", required=True, help="path to your official amd_fidelityfx_upscaler_dx12.dll")
    ap.add_argument("--out-dir", required=True, help="writes <sha256>.dxbc, t18.bin, extraction_receipt.json")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    wanted = {}  # sha -> (pix_pass, container_file)
    for p in manifest["passes"]:
        if p["classification"] != "EXACT_411" and p.get("container"):
            wanted[p["container"]] = (p["pix_pass"], p.get("container_file"))

    dll = Path(args.dll).read_bytes()
    print(f"dll: {args.dll} ({len(dll)} bytes, sha256 {hashlib.sha256(dll).hexdigest()})")

    found = {}  # sha -> offset
    pos = 0
    while True:
        pos = dll.find(b"DXBC", pos)
        if pos < 0:
            break
        total = parse_dxbc(dll, pos)
        if total is not None:
            h = hashlib.sha256(dll[pos:pos + total]).hexdigest()
            found.setdefault(h, pos)
        pos += 1
    print(f"carved {len(found)} unique DXBC containers")

    missing = [(pix, cf, h[:12]) for h, (pix, cf) in wanted.items() if h not in found]
    if missing:
        print("MISSING containers (fail-closed, nothing written):")
        for pix, cf, h in missing:
            print(f"  {pix} {cf} sha {h}...")
        return 2

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for h, (pix, cf) in wanted.items():
        off = found[h]
        total = parse_dxbc(dll, off)
        (out / f"{h}.dxbc").write_bytes(dll[off:off + total])
        print(f"  {pix}: {cf} ({total} B)")

    # t18: locate by content hash (offsets vary by DLL revision and are not
    # even page-aligned: observed 0xc04a00 ends in 0xA00). Cascade strides:
    # 4096 (sub-second common case) -> 512 (PE file alignment) -> 16
    # (worst case ~2 min one-time cost). memoryview avoids slice copies.
    mv = memoryview(dll)
    t18_off = None
    for stride in (4096, 512, 16):
        for cand in range(0, len(dll) - T18_SIZE + 1, stride):
            if hashlib.sha256(mv[cand:cand + T18_SIZE]).hexdigest() == T18_SHA256:
                t18_off = cand
                break
        if t18_off is not None:
            print(f"  t18 stride-{stride} scan hit")
            break
    if t18_off is None:
        print("t18 blob not found (fail-closed, containers kept, t18 missing)")
        return 2
    (out / "t18.bin").write_bytes(dll[t18_off:t18_off + T18_SIZE])
    print(f"  t18: offset {hex(t18_off)} ({T18_SIZE} B, sha verified)")
    receipt = {
        "dll_sha256": hashlib.sha256(dll).hexdigest(),
        "dll_size": len(dll),
        "t18": {"offset": t18_off, "size": T18_SIZE, "sha256": T18_SHA256},
        "containers": {h: {"pix_pass": pix, "file": cf,
                           "offset": found[h],
                           "size": parse_dxbc(dll, found[h])}
                       for h, (pix, cf) in wanted.items()},
    }
    (out / "extraction_receipt.json").write_text(json.dumps(receipt, indent=1))
    print(f"receipt: {out / 'extraction_receipt.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
