#!/usr/bin/env python3
"""Static b/c DLL comparison; never loads either provider."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

from analyze_dlls import parse_pe, scan_shaders

U16 = struct.Struct("<H")
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pe_layout(data: bytes) -> tuple[int, dict, list[dict], int, tuple[int, int]]:
    pe = U32.unpack_from(data, 0x3C)[0]
    optional = pe + 24
    image_base = U64.unpack_from(data, optional + 24)[0]
    directories = optional + 112
    reloc_rva, reloc_size = struct.unpack_from("<II", data, directories + 5 * 8)
    parsed = parse_pe(data)
    return image_base, parsed, parsed["sections"], pe, (reloc_rva, reloc_size)


def rva_to_offset(rva: int, sections: list[dict], size: int) -> int | None:
    for section in sections:
        span = max(section["virtual_size"], section["raw_size"])
        if section["rva"] <= rva < section["rva"] + span:
            offset = section["raw_offset"] + rva - section["rva"]
            return offset if offset < size else None
    return rva if rva < size else None


def section_for_rva(rva: int, sections: list[dict]) -> dict | None:
    return next((section for section in sections if section["rva"] <= rva < section["rva"] + max(section["virtual_size"], section["raw_size"])), None)


def shader_spans(data: bytes) -> list[tuple[int, int, str]]:
    spans = []
    for shader in scan_shaders(data):
        offset, size = shader["offset"], shader["size"]
        spans.append((offset, offset + size, sha256(data[offset:offset + size])))
    return sorted(spans)


def canonical_target(target_rva: int, data: bytes, sections: list[dict], spans: list[tuple[int, int, str]]) -> tuple[str, str, int]:
    offset = rva_to_offset(target_rva, sections, len(data))
    if offset is None:
        return ("invalid", "", target_rva)
    for start, end, digest in spans:
        if start <= offset < end:
            return ("dxbc", digest, offset - start)
    section = section_for_rva(target_rva, sections)
    if section is None:
        return ("image", "", target_rva)
    return ("section", section["name"], target_rva - section["rva"])


def relocation_map(data: bytes) -> dict[int, tuple[str, str, int]]:
    image_base, _, sections, _, (reloc_rva, reloc_size) = pe_layout(data)
    start = rva_to_offset(reloc_rva, sections, len(data))
    if start is None:
        raise ValueError("relocation directory is unavailable")
    end = start + reloc_size
    spans = shader_spans(data)
    records: dict[int, tuple[str, str, int]] = {}
    cursor = start
    while cursor + 8 <= end:
        page_rva, block_size = struct.unpack_from("<II", data, cursor)
        if block_size < 8 or cursor + block_size > end:
            raise ValueError("invalid relocation block")
        for entry_offset in range(cursor + 8, cursor + block_size, 2):
            entry = U16.unpack_from(data, entry_offset)[0]
            if entry >> 12 != 10:
                continue
            location_rva = page_rva + (entry & 0x0FFF)
            location = rva_to_offset(location_rva, sections, len(data))
            if location is None or location + 8 > len(data):
                raise ValueError("invalid DIR64 location")
            value = U64.unpack_from(data, location)[0]
            records[location_rva] = canonical_target(value - image_base, data, sections, spans)
        cursor += block_size
    return records


def contiguous_ranges(values: list[int]) -> list[dict]:
    if not values:
        return []
    ranges = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 8:
            previous = value
            continue
        ranges.append({"rva_start": start, "rva_end": previous + 8, "entries": (previous - start) // 8 + 1})
        start = previous = value
    ranges.append({"rva_start": start, "rva_end": previous + 8, "entries": (previous - start) // 8 + 1})
    return ranges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--c", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    b, c = args.b.read_bytes(), args.c.read_bytes()
    b_shaders, c_shaders = shader_spans(b), shader_spans(c)
    b_hashes, c_hashes = [entry[2] for entry in b_shaders], [entry[2] for entry in c_shaders]
    b_relocs, c_relocs = relocation_map(b), relocation_map(c)
    shared_locations = sorted(set(b_relocs) & set(c_relocs))
    changed_locations = [location for location in shared_locations if b_relocs[location] != c_relocs[location]]
    b_shader_relocs = {location: target for location, target in b_relocs.items() if target[0] == "dxbc"}
    c_shader_relocs = {location: target for location, target in c_relocs.items() if target[0] == "dxbc"}
    changed_ranges = contiguous_ranges(changed_locations)
    result = {
        "schema_version": "1.0.0",
        "method": "static PE/DXBC/relocation comparison; no LoadLibrary or GPU execution",
        "b": {"path": str(args.b), "size": len(b), "sha256": sha256(b)},
        "c": {"path": str(args.c), "size": len(c), "sha256": sha256(c)},
        "shaders": {
            "containers": {"b": len(b_hashes), "c": len(c_hashes)},
            "unique_hashes": {"b": len(set(b_hashes)), "c": len(set(c_hashes))},
            "multisets_equal": Counter(b_hashes) == Counter(c_hashes),
            "fixed_sequence_positions": sum(left == right for left, right in zip(b_hashes, c_hashes)),
            "moved_sequence_positions": sum(left != right for left, right in zip(b_hashes, c_hashes)),
        },
        "dir64_relocations": {
            "count": {"b": len(b_relocs), "c": len(c_relocs)},
            "location_sets_equal": set(b_relocs) == set(c_relocs),
            "all_target_multisets_equal": Counter(b_relocs.values()) == Counter(c_relocs.values()),
            "same_location_same_canonical_target": len(shared_locations) - len(changed_locations),
            "same_location_changed_canonical_target": len(changed_locations),
            "changed_location_range_count": len(changed_ranges),
            "largest_changed_location_ranges": sorted(changed_ranges, key=lambda item: item["entries"], reverse=True)[:16],
        },
        "shader_target_relocations": {
            "count": {"b": len(b_shader_relocs), "c": len(c_shader_relocs)},
            "canonical_target_multisets_equal": Counter(b_shader_relocs.values()) == Counter(c_shader_relocs.values()),
        },
        "conclusion": "A shader multiset match and equal canonical shader-target relocation multiset rule out a shader payload/model change. Non-shader relocation targets move with the relinked data layout; table ordering or index-to-pointer association remains the un-decoded semantic difference.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"shader_multisets_equal": result["shaders"]["multisets_equal"], "canonical_shader_target_relocations_equal": result["shader_target_relocations"]["canonical_target_multisets_equal"], "changed_relocation_locations": len(changed_locations)}, indent=2))


if __name__ == "__main__":
    main()
