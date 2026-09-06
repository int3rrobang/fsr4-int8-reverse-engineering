#!/usr/bin/env python3
"""Static PE/DXBC inventory for FSR DLLs. Never loads or executes a DLL."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import struct
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

U16 = struct.Struct("<H")
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")


def u16(data: bytes, off: int) -> int:
    return U16.unpack_from(data, off)[0]


def u32(data: bytes, off: int) -> int:
    return U32.unpack_from(data, off)[0]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def c_string(data: bytes, off: int, limit: int = 4096) -> str:
    end = data.find(b"\0", off, min(len(data), off + limit))
    if end < 0:
        end = min(len(data), off + limit)
    return data[off:end].decode("utf-8", "replace")


def parse_pe(data: bytes) -> dict:
    if data[:2] != b"MZ":
        raise ValueError("not an MZ executable")
    pe = u32(data, 0x3C)
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("invalid PE signature")
    coff = pe + 4
    machine, section_count, timestamp = struct.unpack_from("<HHI", data, coff)
    optional_size = u16(data, coff + 16)
    characteristics = u16(data, coff + 18)
    opt = coff + 20
    magic = u16(data, opt)
    if magic not in (0x10B, 0x20B):
        raise ValueError(f"unsupported optional-header magic 0x{magic:x}")
    pe32plus = magic == 0x20B
    linker = f"{data[opt + 2]}.{data[opt + 3]}"
    image_version = f"{u16(data, opt + 44)}.{u16(data, opt + 46)}"
    subsystem_version = f"{u16(data, opt + 48)}.{u16(data, opt + 50)}"
    checksum = u32(data, opt + 64)
    subsystem = u16(data, opt + 68)
    dir_count_off = opt + (108 if pe32plus else 92)
    dir_base = opt + (112 if pe32plus else 96)
    dir_count = min(u32(data, dir_count_off), 16)
    dirs = []
    for i in range(dir_count):
        dirs.append({"rva": u32(data, dir_base + i * 8), "size": u32(data, dir_base + i * 8 + 4)})
    section_off = opt + optional_size
    sections = []
    for i in range(section_count):
        s = section_off + i * 40
        name = data[s:s + 8].split(b"\0", 1)[0].decode("ascii", "replace")
        virtual_size, virtual_address, raw_size, raw_offset = struct.unpack_from("<IIII", data, s + 8)
        sections.append({
            "name": name, "virtual_size": virtual_size, "rva": virtual_address,
            "raw_size": raw_size, "raw_offset": raw_offset,
            "characteristics": f"0x{u32(data, s + 36):08x}",
        })

    def rva_to_off(rva: int) -> int | None:
        for sec in sections:
            span = max(sec["virtual_size"], sec["raw_size"])
            if sec["rva"] <= rva < sec["rva"] + span:
                out = sec["raw_offset"] + rva - sec["rva"]
                return out if out < len(data) else None
        return rva if 0 <= rva < len(data) else None

    exports = []
    if len(dirs) > 0 and dirs[0]["rva"]:
        eo = rva_to_off(dirs[0]["rva"])
        if eo is not None and eo + 40 <= len(data):
            ordinal_base = u32(data, eo + 16)
            nfunc, nname = u32(data, eo + 20), u32(data, eo + 24)
            funcs, names, ords = u32(data, eo + 28), u32(data, eo + 32), u32(data, eo + 36)
            fo, no, oo = rva_to_off(funcs), rva_to_off(names), rva_to_off(ords)
            named = {}
            if no is not None and oo is not None and nname < 100000:
                for i in range(nname):
                    nrva = u32(data, no + 4 * i)
                    ni = u16(data, oo + 2 * i)
                    nso = rva_to_off(nrva)
                    if nso is not None:
                        named[ni] = c_string(data, nso)
            if fo is not None and nfunc < 100000:
                for i in range(nfunc):
                    frva = u32(data, fo + 4 * i)
                    if frva:
                        exports.append({"ordinal": ordinal_base + i, "name": named.get(i), "rva": frva})

    imports = []
    if len(dirs) > 1 and dirs[1]["rva"]:
        io = rva_to_off(dirs[1]["rva"])
        ptr_size = 8 if pe32plus else 4
        ordinal_mask = 1 << (ptr_size * 8 - 1)
        if io is not None:
            for di in range(4096):
                d = io + di * 20
                if d + 20 > len(data):
                    break
                original, _, _, name_rva, first = struct.unpack_from("<IIIII", data, d)
                if not any((original, name_rva, first)):
                    break
                no = rva_to_off(name_rva)
                dll = c_string(data, no) if no is not None else f"rva:{name_rva:x}"
                thunk = rva_to_off(original or first)
                funcs = []
                if thunk is not None:
                    for ti in range(100000):
                        to = thunk + ti * ptr_size
                        if to + ptr_size > len(data):
                            break
                        val = U64.unpack_from(data, to)[0] if ptr_size == 8 else u32(data, to)
                        if val == 0:
                            break
                        if val & ordinal_mask:
                            funcs.append({"ordinal": val & 0xFFFF})
                        else:
                            hn = rva_to_off(val)
                            funcs.append({"name": c_string(data, hn + 2) if hn is not None else f"rva:{val:x}"})
                imports.append({"dll": dll, "symbols": funcs})

    pdbs = []
    start = 0
    while True:
        pos = data.find(b"RSDS", start)
        if pos < 0:
            break
        end = data.find(b"\0", pos + 24, min(len(data), pos + 24 + 2048))
        if end > 0:
            raw_path = data[pos + 24:end]
            if raw_path and all(b == 9 or 32 <= b < 127 for b in raw_path):
                guid = data[pos + 4:pos + 20].hex()
                age = u32(data, pos + 20)
                pdbs.append({"offset": pos, "guid_raw": guid, "age": age, "path": raw_path.decode("ascii", "replace")})
        start = pos + 4

    fixed_versions = []
    sig = b"\xbd\x04\xef\xfe"
    start = 0
    while True:
        pos = data.find(sig, start)
        if pos < 0:
            break
        if pos + 52 <= len(data):
            vals = struct.unpack_from("<13I", data, pos)
            if vals[1] in (0x00010000, 0x00000001):
                fm, fl, pm, pl = vals[2:6]
                fmt = lambda hi, lo: f"{hi >> 16}.{hi & 0xffff}.{lo >> 16}.{lo & 0xffff}"
                fixed_versions.append({"offset": pos, "file_version": fmt(fm, fl), "product_version": fmt(pm, pl)})
        start = pos + 4

    security = dirs[4] if len(dirs) > 4 else {"rva": 0, "size": 0}
    return {
        "machine": f"0x{machine:04x}", "pe32_plus": pe32plus,
        "coff_timestamp_raw": timestamp,
        "coff_timestamp_utc": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
        "linker_version": linker, "image_version": image_version,
        "subsystem_version": subsystem_version, "subsystem": subsystem,
        "checksum": f"0x{checksum:08x}", "characteristics": f"0x{characteristics:04x}",
        "sections": sections, "exports": exports, "imports": imports,
        "pdb_codeview": pdbs, "fixed_file_versions": fixed_versions,
        "authenticode": {"present": bool(security["rva"] and security["size"]),
                         "file_offset": security["rva"], "size": security["size"]},
        "rich_header_present": b"Rich" in data[:pe],
    }


def relevant_strings(data: bytes) -> list[dict]:
    ascii_re = re.compile(rb"[\x20-\x7e]{6,}")
    utf16_re = re.compile(rb"(?:[\x20-\x7e]\x00){6,}")
    keys = re.compile(
        r"pdb|\\source\\|/source/|\\src\\|/src/|build|agent|jenkins|gitlab|amd|fidelity|fsr|mlsr|model|"
        r"dxc|dxil|shader|clang|compiler|version|v0[0-9]|\.hlsl|\.cpp|\.cxx|\.pdb|\\kits\\|/kits/",
        re.I,
    )
    found = []
    for enc, regex in (("ascii", ascii_re), ("utf16le", utf16_re)):
        for match in regex.finditer(data):
            raw = match.group()
            text = raw.decode("ascii" if enc == "ascii" else "utf-16le", "replace")
            if keys.search(text):
                found.append({"offset": match.start(), "encoding": enc, "text": text[:4096]})
    return found


def parse_dxbc(data: bytes, off: int) -> dict | None:
    if off + 32 > len(data) or data[off:off + 4] != b"DXBC":
        return None
    version, total, count = struct.unpack_from("<III", data, off + 20)
    if version != 1 or total < 32 + 4 * count or off + total > len(data) or count > 128:
        return None
    parts = []
    try:
        offsets = struct.unpack_from(f"<{count}I", data, off + 32) if count else ()
        for rel in offsets:
            if rel + 8 > total:
                return None
            po = off + rel
            tag = data[po:po + 4]
            size = u32(data, po + 4)
            if rel + 8 + size > total or not all(32 <= b < 127 for b in tag):
                return None
            parts.append({"fourcc": tag.decode("ascii"), "offset": rel, "size": size})
    except struct.error:
        return None
    return {"offset": off, "size": total, "part_count": count, "parts": parts}


def dxil_program_info(blob: bytes, parts: list[dict]) -> dict:
    for part in parts:
        if part["fourcc"] != "DXIL" or part["size"] < 24:
            continue
        p = part["offset"] + 8
        program_version, program_type = struct.unpack_from("<HH", blob, p)
        major, minor = (program_version >> 4) & 0xF, program_version & 0xF
        kinds = {0: "pixel", 1: "vertex", 2: "geometry", 3: "hull", 4: "domain", 5: "compute",
                 6: "library", 7: "ray-generation", 8: "intersection", 9: "any-hit", 10: "closest-hit",
                 11: "miss", 12: "callable", 13: "mesh", 14: "amplification", 15: "node"}
        return {"shader_model": f"{kinds.get(program_type, 'kind' + str(program_type))}_{major}_{minor}",
                "shader_kind": kinds.get(program_type, str(program_type))}
    return {"shader_model": None, "shader_kind": None}


def run_dxc(dxc: Path, blob_path: Path) -> str:
    proc = subprocess.run([str(dxc), "-dumpbin", str(blob_path)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=120)
    return proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr else "")


def parse_dump(text: str) -> dict:
    def first(pattern: str):
        m = re.search(pattern, text, re.I | re.M)
        return m.group(1).strip() if m else None
    nt = re.search(r"NumThreads\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", text, re.I)
    if not nt:
        nt = re.search(r"!{!\"numthreads\",\s*i32\s+(\d+),\s*i32\s+(\d+),\s*i32\s+(\d+)", text)
    resources = Counter()
    resource_bindings = []
    table = re.search(r"Resource Bindings:(.*?)(?:\ntarget datalayout|\ntarget triple)", text, re.I | re.S)
    if table:
        for line in table.group(1).splitlines():
            low = line.lower()
            if not line.lstrip().startswith(";") or "-----" in line or "name" in low and "type" in low:
                continue
            for kind, patterns in {
                "CBV": ("cbuffer",), "Sampler": ("sampler",),
                "UAV": ("uav", "rwtexture", "rwstructuredbuffer", "rwbyteaddressbuffer"),
                "SRV": ("srv", "texture", "structuredbuffer", "byteaddressbuffer"),
            }.items():
                if any(p in low for p in patterns):
                    resources[kind] += 1
                    resource_bindings.append({"class": kind, "description": line.lstrip(";").strip()})
                    break
    ir_instructions = 0
    operations = Counter({
        "dot4add_i8packed": 0, "dot4add_u8packed": 0, "texture_load": 0, "texture_store": 0,
        "buffer_load": 0, "buffer_store": 0, "wave_ops": 0, "barriers": 0,
        "groupshared_mentions": 0,
    })
    instruction = re.compile(
        r"(?:%[\w.]+\s*=\s*)?(?:call|load|store|atomicrmw|cmpxchg|br|switch|ret|fence|[a-z]+\s)"
    )
    for line in text.splitlines():
        s = line.strip()
        low = s.lower()
        if not s.startswith(";") and s and instruction.match(s):
            ir_instructions += 1
        if "call" in low and "@dx.op." in low:
            if "dot4addpacked" in low and "dot4addi8packed" in low:
                operations["dot4add_i8packed"] += 1
            elif "dot4addpacked" in low and "dot4addu8packed" in low:
                operations["dot4add_u8packed"] += 1
            if "@dx.op.textureload" in low:
                operations["texture_load"] += 1
            if "@dx.op.texturestore" in low:
                operations["texture_store"] += 1
            if "@dx.op.rawbufferload" in low or "@dx.op.bufferload" in low:
                operations["buffer_load"] += 1
            if "@dx.op.rawbufferstore" in low or "@dx.op.bufferstore" in low:
                operations["buffer_store"] += 1
            if "@dx.op.wave" in low:
                operations["wave_ops"] += 1
            if "@dx.op.barrier" in low:
                operations["barriers"] += 1
        operations["groupshared_mentions"] += low.count("addrspace(3)") + low.count("groupshared")
    return {
        "entry_point": first(r"EntryFunctionName:\s*(\S+)") or first(r"^;\s*Entry point:\s*(.+)$")
                       or first(r"define\s+void\s+@([^ (]+)\("),
        "shader_stage_dump": first(r"^;\s*Shader Stage:\s*(.+)$"),
        "numthreads": [int(x) for x in nt.groups()] if nt else None,
        "resource_counts": dict(resources), "resource_bindings": resource_bindings, "operations": dict(operations),
        "rough_ir_instruction_count": ir_instructions,
        "shader_hash": first(r"^;\s*shader hash:\s*(\S+)"),
        "compiler_ident": first(r'!\{!"([^"]*(?:dxc|dxcoob)[^"]*)"\}'),
        "dxc_dump_ok": "error:" not in text.lower() and bool(text.strip()),
    }


def scan_shaders(data: bytes) -> list[dict]:
    out, pos = [], 0
    while True:
        pos = data.find(b"DXBC", pos)
        if pos < 0:
            break
        parsed = parse_dxbc(data, pos)
        if parsed:
            out.append(parsed)
            pos += parsed["size"]
        else:
            pos += 4
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--out", type=Path, default=Path("analysis"))
    ap.add_argument("--dxc", type=Path)
    ap.add_argument("--no-extract", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    extracted_root = args.out / "extracted"
    dumps_root = args.out / "dxc_dumps"
    metadata, inventory = [], []
    dxc_cache: dict[str, tuple[dict, Path]] = {}
    by_sha_dump_dir = dumps_root / "by_sha"
    if args.dxc:
        by_sha_dump_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.dll:
        label, sep, raw_path = spec.partition("=")
        if not sep:
            ap.error(f"bad --dll value {spec!r}; expected LABEL=PATH")
        path = Path(raw_path)
        data = path.read_bytes()
        pe = parse_pe(data)
        shaders = scan_shaders(data)
        clues = relevant_strings(data)
        record = {"label": label, "path": str(path), "size": len(data), "sha256": sha256(data),
                  "pe": pe, "relevant_strings": clues, "dxbc_container_count": len(shaders)}
        metadata.append(record)
        label_dir = extracted_root / label
        if not args.no_extract:
            label_dir.mkdir(parents=True, exist_ok=True)
        for index, sh in enumerate(shaders):
            blob = data[sh["offset"]:sh["offset"] + sh["size"]]
            digest = sha256(blob)
            blob_name = f"{index:04d}_{sh['offset']:08x}_{digest[:16]}.dxbc"
            blob_path = label_dir / blob_name
            if not args.no_extract:
                blob_path.write_bytes(blob)
            row = {"source": label, "source_path": str(path), "index": index, "blob_offset": sh["offset"],
                   "blob_size": sh["size"], "sha256": digest,
                   "parts": sh["parts"], **dxil_program_info(blob, sh["parts"]),
                   "entry_point": None, "numthreads": None, "resource_counts": {}, "operations": {},
                   "rough_ir_instruction_count": None, "associated_constants": None,
                   "extracted_path": str(blob_path) if not args.no_extract else None}
            if args.dxc:
                if args.no_extract:
                    raise SystemExit("--dxc requires extraction")
                if digest not in dxc_cache:
                    dump_path = by_sha_dump_dir / f"{digest}.txt"
                    if dump_path.exists():
                        dump = dump_path.read_text(encoding="utf-8", errors="replace")
                    else:
                        dump = run_dxc(args.dxc, blob_path)
                        dump_path.write_text(dump, encoding="utf-8")
                    dxc_cache[digest] = (parse_dump(dump), dump_path)
                parsed_dump, dump_path = dxc_cache[digest]
                row.update(parsed_dump)
                row["dxc_dump_path"] = str(dump_path)
            inventory.append(row)
    (args.out / "dll_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (args.out / "shader_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    csv_fields = ["source", "index", "blob_offset", "blob_size", "sha256", "shader_model", "shader_kind",
                  "entry_point", "numthreads", "srv_count", "uav_count", "cbv_count", "sampler_count",
                  "dot4add_i8packed", "dot4add_u8packed", "texture_load", "texture_store", "buffer_load", "buffer_store",
                  "wave_ops", "barriers", "groupshared_mentions", "rough_ir_instruction_count", "parts"]
    with (args.out / "shader_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in inventory:
            rc, op = row.get("resource_counts", {}), row.get("operations", {})
            writer.writerow({
                "source": row["source"], "index": row["index"], "blob_offset": row["blob_offset"],
                "blob_size": row["blob_size"], "sha256": row["sha256"], "shader_model": row["shader_model"],
                "shader_kind": row["shader_kind"], "entry_point": row.get("entry_point"),
                "numthreads": "x".join(map(str, row["numthreads"])) if row.get("numthreads") else "",
                "srv_count": rc.get("SRV", 0), "uav_count": rc.get("UAV", 0), "cbv_count": rc.get("CBV", 0),
                "sampler_count": rc.get("Sampler", 0),
                **{k: op.get(k, 0) for k in ("dot4add_i8packed", "dot4add_u8packed", "texture_load", "texture_store",
                                             "buffer_load", "buffer_store", "wave_ops", "barriers", "groupshared_mentions")},
            })
    by_hash = {}
    for row in inventory:
        by_hash.setdefault(row["sha256"], []).append({"source": row["source"], "index": row["index"],
                                                       "offset": row["blob_offset"], "size": row["blob_size"]})
    matches = [{"sha256": h, "occurrences": occ} for h, occ in by_hash.items() if len({x["source"] for x in occ}) > 1]
    (args.out / "cross_dll_shader_matches.json").write_text(json.dumps(matches, indent=2), encoding="utf-8")
    print(json.dumps({"dlls": len(metadata), "containers": len(inventory), "cross_dll_matching_hashes": len(matches)}, indent=2))


if __name__ == "__main__":
    main()
