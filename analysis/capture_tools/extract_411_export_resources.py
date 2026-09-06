#!/usr/bin/env python3
"""Extract resource blobs from the bench/frame_render_411 PIX Export-to-C++ stream.

Replays the C++ resource-reader call order textually (the export consumes
resources.bin strictly sequentially through every g_resourceReader->Read call),
then extracts selected buffers, verifies the stream length, and reports hashes.

Usage:
  python analysis/extract_411_export_resources.py --export-dir bench/frame_render_411 \
      --targets 26194 26195 26168 --out-dir bench/inputs/411_quality_p4/export_extract
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import re
import sys
from pathlib import Path

ERROR_INSUFFICIENT_BUFFER = 122
COMPRESS_ALGORITHM_XPRESS_HUFF = 3

FUNC_DEF_RE = re.compile(r"^(?:static\s+)?void\s+(\w+)\s*\(\s*\)", re.M)
CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(\s*\)")
READ_RE = re.compile(r"g_resourceReader->Read\s*\(\s*[^,]+,\s*([A-Za-z_]\w*|\d+)\s*\)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-dir", type=Path, default=Path("bench/frame_render_411"))
    p.add_argument("--targets", type=int, nargs="*", default=[])
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--resources-bin", type=Path)
    return p.parse_args()


def decompress_xpress(compressed: bytes) -> bytes:
    cabinet = ctypes.WinDLL("cabinet", use_last_error=True)
    compressor = ctypes.c_void_p()
    cabinet.CreateDecompressor.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    cabinet.CreateDecompressor.restype = ctypes.c_bool
    cabinet.Decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                   ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    cabinet.Decompress.restype = ctypes.c_bool
    cabinet.CloseDecompressor.argtypes = [ctypes.c_void_p]
    cabinet.CloseDecompressor.restype = ctypes.c_bool
    if not cabinet.CreateDecompressor(COMPRESS_ALGORITHM_XPRESS_HUFF, None, ctypes.byref(compressor)):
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
        return output.raw[:decoded.value]
    finally:
        cabinet.CloseDecompressor(compressor)


def function_bodies(export_dir: Path) -> dict[str, tuple[str, str]]:
    """name -> (file, body text) for all void f() definitions in the export."""
    bodies: dict[str, tuple[str, str]] = {}
    for path in sorted(export_dir.glob("*.cpp")):
        text = path.read_text(errors="ignore")
        matches = list(FUNC_DEF_RE.finditer(text))
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            name = m.group(1)
            if name not in bodies:
                bodies[name] = (path.name, text[start:end])
    return bodies


def resolve_constants(export_dir: Path) -> dict[str, int]:
    consts: dict[str, int] = {}
    for path in sorted(export_dir.glob("*.cpp")) + sorted(export_dir.glob("*.h")):
        for m in re.finditer(r"(?:const\s+size_t|size_t|DWORD|#define)\s+(ResourceModificationSize_\w+|\w*Size\w*)\s*=\s*(\d+)", path.read_text(errors="ignore")):
            consts.setdefault(m.group(1), int(m.group(2)))
    return consts


def read_sequence(bodies: dict[str, tuple[str, str]], consts: dict[str, int], entry: str) -> tuple[list[dict], list[str]]:
    """Walk entry's body, expanding calls that contain Reads, in textual order."""
    has_reads: dict[str, bool] = {}
    visiting: set[str] = set()

    def compute(name: str) -> bool:
        if name in has_reads:
            return has_reads[name]
        if name in visiting:
            return has_reads.get(name, False)
        visiting.add(name)
        _, body = bodies[name]
        has_reads[name] = READ_RE.search(body) is not None
        visiting.discard(name)
        for m in CALL_RE.finditer(body):
            callee = m.group(1)
            if callee in bodies and compute(callee):
                has_reads[name] = True
        return has_reads[name]

    compute(entry)
    seq: list[dict] = []
    problems: list[str] = []

    def walk(name: str) -> None:
        if name in visiting:
            problems.append(f"recursion at {name}")
            return
        visiting.add(name)
        src, body = bodies[name]
        events = []
        for m in READ_RE.finditer(body):
            arg = m.group(1)
            if arg.isdigit():
                size = int(arg)
            elif arg in consts:
                size = consts[arg]
            else:
                problems.append(f"unresolved Read size {arg} at {src}:{name}")
                size = None
            events.append((m.start(), "read", arg, size))
        for m in CALL_RE.finditer(body):
            callee = m.group(1)
            if callee in bodies and callee != name and has_reads.get(callee):
                events.append((m.start(), "call", callee, None))
        for _, kind, a, b in sorted(events, key=lambda e: e[0]):
            if kind == "read":
                seq.append({"function": name, "source": src, "arg": a, "compressed": b})
            else:
                walk(a)
        visiting.discard(name)

    walk(entry)
    return seq, problems


def main() -> None:
    args = parse_args()
    export_dir = args.export_dir
    bodies = function_bodies(export_dir)
    consts = resolve_constants(export_dir)

    targets = {f"CreateAndInitResource_{t}" for t in args.targets}
    ordered: list[dict] = []
    problems: list[str] = []
    for entry in ["CreateAppResources_000"] + [f"RenderFrame_{i:03d}" for i in range(20)]:
        if entry not in bodies:
            problems.append(f"entry {entry} not found")
            continue
        seq, probs = read_sequence(bodies, consts, entry)
        problems.extend(probs)
        for item in seq:
            item = dict(item)
            item["index"] = len(ordered)
            ordered.append(item)

    def func_name(item: dict) -> str:
        return item["function"]

    total = sum(item["compressed"] or 0 for item in ordered)
    rb = args.resources_bin or (export_dir / "resources.bin")
    actual = rb.stat().st_size
    print(f"stream reads: {len(ordered)} total compressed {total} resources.bin {actual} "
          f"{'MATCH' if total == actual else 'MISMATCH'}")

    by_func = {}
    for item in ordered:
        by_func.setdefault(item["function"], []).append(item)

    out: dict = {
        "export_dir": str(export_dir),
        "resources_bin": str(rb),
        "resources_bin_size": actual,
        "computed_stream_size": total,
        "stream_match": total == actual,
        "read_count": len(ordered),
        "problems": problems,
        "targets": {},
        "target_blocks": {},
    }

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (rb).open("rb") as f:
            pos = 0
            skips = []
            for item in ordered:
                if item["compressed"] is None:
                    continue
                size = item["compressed"]
                f.seek(pos)
                comp = f.read(size)
                ok = False
                try:
                    data = decompress_xpress(comp)
                    ok = True
                except OSError:
                    # self-correct: scan forward for the next block boundary
                    f.seek(pos)
                    window = f.read(8 * 1024 * 1024 + size)
                    for d in range(1, len(window) - size + 1):
                        try:
                            data = decompress_xpress(window[d:d + size])
                            ok = True
                            break
                        except OSError:
                            continue
                    if ok:
                        skips.append({"before_stream_index": item["index"], "before_function": item["function"],
                                      "skip_bytes": d, "file_offset": pos})
                        pos += d
                if not ok:
                    raise RuntimeError(f"block {item['index']} ({item['function']}, {size} B) failed at pos {pos}; aborting")
                if func_name(item) in targets:
                    sha = hashlib.sha256(data).hexdigest()
                    out["targets"][func_name(item)] = {
                        "stream_index": item["index"],
                        "file_offset": pos,
                        "compressed_size": size,
                        "decompressed_size": len(data),
                        "sha256": sha,
                    }
                    out_path = args.out_dir / f"{func_name(item)}.bin"
                    out_path.write_bytes(data)
                    print(f"{func_name(item)}: idx {item['index']} file@{pos} comp {size} -> {len(data)} B sha {sha[:16]} -> {out_path}")
                pos += size
            out["stream_skips"] = skips
            out["final_stream_pos"] = pos
            print(f"final stream pos {pos} vs file {actual} (trailing {actual - pos} B)")

    print(json.dumps(out, indent=2)[:4000])
    if args.out_dir:
        (args.out_dir / "extract_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
