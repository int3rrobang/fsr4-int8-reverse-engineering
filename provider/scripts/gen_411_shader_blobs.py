#!/usr/bin/env python3
"""Generate shader_blobs.cpp for the 4.1.1 provider skeleton (P2).

Embeds only homegrown compiled DXBC:
  - EXACT_411 passes: our compiled kernel (<kernel path>.hlsl -> .dxbc sibling)
  - every other classification: a 1-byte placeholder
    (fail-closed gate refuses it; official AMD shader bytes never ship)
Blob symbols match pass_table.h (gen_411_pass_table.py).
"""
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "bench/inputs/411_quality_p4/provider_manifest.json"
MANIFEST_2160 = REPO / "bench/inputs/411_2160/provider_manifest_2160.json"
MANIFEST_4320 = REPO / "bench/inputs/411_4320/provider_manifest_4320.json"
OUT_DIR = REPO / "bench/provider411"
# DRS extension (append-only): AMD DRS neural containers live in the PIX-replay
# headers bench/frame_render_411 (single variant per logical pass 1-12 and
# class). PRE/POST stay placeholders: their 90/30 permutation variants cannot
# be paired to our fixed-geometry classes statically (see drs_wiring.json).
# (No DRS container sources: selection-only, nothing is embedded.)
# DRS SELECTION-ONLY RULE (bench/results/drs_capture.json, 2026-09-09): the live
# DRS runtime executes the Quality-identical container set, against which OUR
# OWN kernels are already proven 0-mismatch. No AMD DXBC bytes ship in this
# DLL: DRS-1080 table rows alias the Quality blob symbols verbatim (no _drs
# symbols emitted), and DRS-2160/4320 rows are UNVALIDATED 1-byte placeholders
# (no capture at those classes; fail-closed). The only DRS data embedded is
# the t18 weight buffer (bench/provider411/t18_drs_blob.inc).


def sym_for(pix_pass, suffix=""):
    return "shaders_" + re.sub(r"[^a-z0-9]", "_", pix_pass.lower()) + suffix


def emit_blobs(passes, suffix, out, hdr):
    """Append blob definitions/externs for one manifest. Returns entry count."""
    for p in passes:
        sym = sym_for(p["pix_pass"], suffix)
        src = None
        note = ""
        if p["classification"] == "EXACT_411" and p.get("kernel"):
            src = Path(str(p["kernel"]).replace(".hlsl", ".dxbc"))
            if not src.is_file():
                raise SystemExit(f"missing compiled kernel {src}")
            if not src.is_absolute():
                src = REPO / src
        if src and src.is_file():
            data = src.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            pinned = p.get("container")
            mismatch = "" if (not pinned or pinned == sha) else "  // WARNING: hash differs from manifest pin!"
            if suffix in ("_2160", "_4320") and mismatch:
                # 2160/4320 pins are OUR dxbc SHAs from the proof records: a
                # drift here means an unproven kernel would ship -> fail closed.
                raise SystemExit(f"{suffix[1:]} blob {p['pix_pass']} hash differs from proof pin!")
        else:
            data = b"\x00"
            sha = hashlib.sha256(data).hexdigest()
            note += " (PLACEHOLDER blob - fail-closed gate blocks this pass)"
            mismatch = ""
        arr = ", ".join(f"0x{b:02x}" for b in data)
        out.append(f"// {p['pix_pass']}{suffix or ''}: {p['role']}{note}{mismatch}")
        out.append(f'extern "C" const unsigned char {sym}[] = {{ {arr} }};')
        out.append(f'extern "C" const unsigned int fsr411_size_{sym} = {len(data)};')
        out.append(f'extern "C" const char* kernel_{sym} = {json.dumps(str(p["kernel"])) if p.get("kernel") else "0"};')
        out.append("")
        hdr.append(f'extern "C" extern const unsigned char {sym}[];')
        hdr.append(f'extern "C" extern const unsigned int fsr411_size_{sym};')
        hdr.append(f'extern "C" extern const char* kernel_{sym};')
    return len(passes)


def emit_drs_blobs(qpasses, cls, dsuffix, out, hdr):
    """Append DRS blob definitions for one class. Selection-only: no AMD bytes.

    Class 1080 emits nothing: every DRS-1080 table row aliases a Quality blob
    symbol (the capture verdict is that DRS executes the Quality set, and our
    kernels are proven 0-mismatch against it). Other classes emit a 1-byte
    placeholder per pass: UNVALIDATED, fail-closed, no executable blob.
    Epi passes never need DRS symbols (preset-agnostic Quality reuse).
    """
    if cls == "1080":
        return 0
    n = 0
    for p in qpasses:
        sym = sym_for(p["pix_pass"], dsuffix)
        out.append(f"// {p['pix_pass']}{dsuffix}: {p['role']} (NO blob: DRS-{cls} unproven at this class, fail-closed)")
        out.append(f'extern "C" const unsigned char {sym}[] = {{ 0x00 }};')
        out.append(f'extern "C" const unsigned int fsr411_size_{sym} = 1;')
        out.append(f'extern "C" const char* kernel_{sym} = 0;')
        out.append("")
        hdr.append(f'extern "C" extern const unsigned char {sym}[];')
        hdr.append(f'extern "C" extern const unsigned int fsr411_size_{sym};')
        hdr.append(f'extern "C" extern const char* kernel_{sym};')
        n += 1
    return n


def main():
    m = json.loads(MANIFEST.read_text())
    m2160 = json.loads(MANIFEST_2160.read_text())
    m4320 = json.loads(MANIFEST_4320.read_text())
    out = [
        "// GENERATED by bench/tools/gen_411_shader_blobs.py - do not edit.",
        "// DXBC blobs for the 4.1.1 provider pass table. EXACT_411 entries embed our",
        "// compiled kernels; every other entry is a fail-closed 1-byte placeholder.",
        "// Official AMD shader container bytes are never embedded.",
        '#include "shader_blobs.h"',
        "",
    ]
    hdr = [
        "// GENERATED by bench/tools/gen_411_shader_blobs.py - do not edit.",
        "#pragma once",
        "#include <stdint.h>",
        "",
    ]
    n1080 = emit_blobs(m["passes"], "", out, hdr)
    out.append("const unsigned int fsr411_blob_count = %d;" % n1080)
    hdr.append("extern const unsigned int fsr411_blob_count;")
    n2160 = emit_blobs(m2160["passes"], "_2160", out, hdr)
    out.append("const unsigned int fsr411_blob_count_2160 = %d;" % n2160)
    hdr.append("extern const unsigned int fsr411_blob_count_2160;")
    n4320 = emit_blobs(m4320["passes"], "_4320", out, hdr)
    out.append("const unsigned int fsr411_blob_count_4320 = %d;" % n4320)
    hdr.append("extern const unsigned int fsr411_blob_count_4320;")
    # ---- DRS blobs (append-only): selection-only, no AMD bytes. 1080 emits
    # nothing (table aliases Quality); 2160/4320 emit 1-byte placeholders.
    # Quality sections above untouched. ----
    ndrs = emit_drs_blobs(m["passes"], "1080", "_drs", out, hdr)
    out.append("const unsigned int fsr411_blob_count_drs = %d;" % ndrs)
    hdr.append("extern const unsigned int fsr411_blob_count_drs;")
    ndrs2160 = emit_drs_blobs(m2160["passes"], "2160", "_drs_2160", out, hdr)
    out.append("const unsigned int fsr411_blob_count_drs_2160 = %d;" % ndrs2160)
    hdr.append("extern const unsigned int fsr411_blob_count_drs_2160;")
    ndrs4320 = emit_drs_blobs(m4320["passes"], "4320", "_drs_4320", out, hdr)
    out.append("const unsigned int fsr411_blob_count_drs_4320 = %d;" % ndrs4320)
    hdr.append("extern const unsigned int fsr411_blob_count_drs_4320;")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "shader_blobs.cpp").write_text("\n".join(out) + "\n", encoding="utf8")
    (OUT_DIR / "shader_blobs.h").write_text("\n".join(hdr) + "\n", encoding="utf8")
    print(f"wrote shader_blobs.cpp/.h for {n1080} 1080 + {n2160} 2160 + {n4320} 4320 passes + DRS {ndrs}/{ndrs2160}/{ndrs4320}")


if __name__ == "__main__":
    main()
