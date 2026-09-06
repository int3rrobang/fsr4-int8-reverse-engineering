#!/usr/bin/env python3
"""Extract a PRE DXBC payload from a PIX Export-to-C++ XPRESS resource stream."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path

ERROR_INSUFFICIENT_BUFFER = 122
COMPRESS_ALGORITHM_XPRESS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resources-bin", type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def decompress_xpress(compressed: bytes) -> bytes:
    if sys.platform != "win32":
        raise RuntimeError("Windows Compression API is required")

    cabinet = ctypes.WinDLL("cabinet", use_last_error=True)
    compressor = ctypes.c_void_p()
    cabinet.CreateDecompressor.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    cabinet.CreateDecompressor.restype = ctypes.c_bool
    cabinet.Decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_size_t)]
    cabinet.Decompress.restype = ctypes.c_bool
    cabinet.CloseDecompressor.argtypes = [ctypes.c_void_p]
    cabinet.CloseDecompressor.restype = ctypes.c_bool

    if not cabinet.CreateDecompressor(COMPRESS_ALGORITHM_XPRESS, None, ctypes.byref(compressor)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        source = ctypes.create_string_buffer(compressed)
        decoded_size = ctypes.c_size_t()
        if cabinet.Decompress(compressor, source, len(compressed), None, 0, ctypes.byref(decoded_size)):
            raise RuntimeError("XPRESS size probe unexpectedly succeeded")
        if ctypes.get_last_error() != ERROR_INSUFFICIENT_BUFFER:
            raise ctypes.WinError(ctypes.get_last_error())
        output = ctypes.create_string_buffer(decoded_size.value)
        decoded = ctypes.c_size_t()
        if not cabinet.Decompress(compressor, source, len(compressed), output, decoded_size.value, ctypes.byref(decoded)):
            raise ctypes.WinError(ctypes.get_last_error())
        if decoded.value != decoded_size.value:
            raise RuntimeError(f"XPRESS decoded {decoded.value} bytes, expected {decoded_size.value}")
        return output.raw[:decoded.value]
    finally:
        cabinet.CloseDecompressor(compressor)


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shader = manifest["pre_pass"]["pso"]["shader"]
    offset = int(shader["compressed_offset"])
    compressed_size = int(shader["compressed_size"])
    expected_size = int(shader["decoded_size"])

    resource_path = args.resources_bin
    if resource_path is None:
        root = manifest_path.parents[3]
        resource_path = root / manifest["capture"]["resources_bin_relative_path"]
    resource_path = resource_path.resolve()
    output_path = args.output.resolve()
    if output_path.exists() and not args.force:
        raise RuntimeError(f"refusing to overwrite {output_path}; pass --force")

    with resource_path.open("rb") as stream:
        stream.seek(offset)
        compressed = stream.read(compressed_size)
    if len(compressed) != compressed_size:
        raise RuntimeError(f"resource stream ended at {len(compressed)} of {compressed_size} bytes")
    decoded = decompress_xpress(compressed)
    if len(decoded) != expected_size:
        raise RuntimeError(f"decoded {len(decoded)} bytes, manifest says {expected_size}")
    if not decoded.startswith(b"DXBC"):
        raise RuntimeError("decoded PSO payload is not DXBC")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(decoded)
    print(json.dumps({
        "manifest": str(manifest_path),
        "resources_bin": str(resource_path),
        "output": str(output_path),
        "bytes": len(decoded),
        "sha256": hashlib.sha256(decoded).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
