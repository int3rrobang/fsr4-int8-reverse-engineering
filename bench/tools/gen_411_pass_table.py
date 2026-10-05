#!/usr/bin/env python3
"""Generate the provider pass table (C header) from provider_manifest.json.

P1/P2 of analysis/PROVIDER_411_INTEGRATION.md: one struct entry per FFX_FSR4_PASS_N
dispatch in the measured 4.1.1 Quality pass4 transaction, with the root
signature id, dispatch, and the shader source (our kernel blob or AMD container
blob, linked from shader_blobs.h). Classification is carried into the table so
the host can fail-closed on anything not EXACT_411 / EXACT_411_REPLAY.
"""
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "bench/inputs/411_quality_p4/provider_manifest.json"
MANIFEST_2160 = REPO / "bench/inputs/411_2160/provider_manifest_2160.json"
MANIFEST_4320 = REPO / "bench/inputs/411_4320/provider_manifest_4320.json"
MANIFEST_UP = REPO / "bench/inputs/411_ultraperformance/provider_manifest_up.json"
OUT = REPO / "bench/provider411/pass_table.h"
# DRS extension (append-only): AMD DRS neural-container SHAs are read from the
# PIX-replay headers bench/frame_render_411 (same files gen_411_shader_blobs.py
# embeds, so the pinned SHAs always match the embedded bytes by construction).
# (No DRS container sources: selection-only, nothing is embedded.)
# DRS SELECTION-ONLY RULE (bench/results/drs_capture.json, 2026-09-09): the live
# DRS runtime executes the Quality-identical container set, against which OUR
# OWN kernels are already proven 0-mismatch. DRS-1080 rows alias the Quality
# blob symbols verbatim (same pointers the Quality path uses, AE placeholder
# included); the generator fail-closes on neural SHA drift (pins below).
# DRS-2160 rows alias the 2160-class blob symbols verbatim (same proven 2160
# payloads the non-DRS path uses; bench/results/
# 411_sample_preset_resolution_matrix_20260909.json: the official 2160-class
# chain is selected at both 2560x1440 and 3840x2160 output with common
# a54e552f weights). Dispatch geometry is NOT taken from the table: the
# provider computes every middle dispatch per-output via
# Provider::Drs2160Dispatch (the fixed 4K values below are reference only;
# P14/P16 already differ from the DRS-measured grids). DRS-4320 rows stay
# UNVALIDATED 1-byte placeholders (no capture above 3840x2160; fail-closed,
# no executable blob). No AMD DXBC bytes ship.
ROOT_ENUM = {
    "pre (26176)": "FSR411_ROOT_PRE",
    "epi (26033)": "FSR411_ROOT_EPI",
    "compute (26039)": "FSR411_ROOT_COMPUTE",
    "nocbv (26044)": "FSR411_ROOT_NOCBV",
    "post (26065)": "FSR411_ROOT_POST",
}
CLASS_ENUM = {
    "UNVALIDATED_411": "FSR411_CLASS_UNVALIDATED",
    "EXACT_411_REPLAY": "FSR411_CLASS_EXACT_REPLAY",
    "EXACT_411": "FSR411_CLASS_EXACT_411",
}
DRS1080_NEURAL_SHA = {
    "FFX_FSR4_PASS_2": "38eaa0412dcd046b533c6740dfa8a4265336c2079edfc73f4fbf712d5da7dcd0",
    "FFX_FSR4_PASS_4": "38bcb476648879395f1829a8b1adfc9474832bffc5f699b30132dc6351e8a05c",
    "FFX_FSR4_PASS_6": "f790b1105a76694849f031061e5eab7388ad492b1a34e71223a0f37554ab7ecd",
    "FFX_FSR4_PASS_8": "dafa1819bbf9c84d806948c1979836314ed2f109052d1e4142ed8c32269fa934",
    "FFX_FSR4_PASS_10": "d071612eb9273498d7f5a0b7f5599fa1ad8e83699a81b7795a14d783722e8350",
    "FFX_FSR4_PASS_12": "3b6977a46a8cc9b21bc2b4ba735f350f820f59623b169e9ce8d53904deb0a7c5",
    "FFX_FSR4_PASS_14": "9c56e2d6eeb7457dd88b8f1e19dfb46725cd1e65f32602ed93ef0515a138cd5b",
    "FFX_FSR4_PASS_16": "fccef09cae8bbee870b99d06e9de58d5e6d51f9a031ec65235c4d27680f91639",
    "FFX_FSR4_PASS_18": "8c27af0446e1a7be0779f3be4fb49984d5692680c90f72a5bedc7a2d96f1ed17",
    "FFX_FSR4_PASS_20": "2af2aa7db70216c7bad4c959d804bcd49c9b4c71c198dd97a972b31901732788",
    "FFX_FSR4_PASS_22": "0c3304e8e2d28893e33d6bb7d98216c05ac62925d53df6fdad2b6eebf50d681a",
    "FFX_FSR4_PASS_24": "e40a640c3e127f495ab88105084f866aaaf7aee90c204d5645bd01306318da76",
}
UP1080_DISPATCH = {
    0: (120, 66, 1),
    1: (94, 1, 1), 2: (15, 528, 1), 3: (94, 1, 1), 4: (15, 528, 1),
    5: (94, 1, 1), 6: (8, 264, 1), 7: (47, 1, 1), 8: (8, 264, 1),
    9: (47, 1, 1), 10: (8, 264, 1), 11: (47, 1, 1), 12: (4, 132, 1),
    13: (24, 1, 1), 14: (4, 132, 1), 15: (24, 1, 1), 16: (4, 132, 1),
    17: (24, 1, 1), 18: (4, 132, 1), 19: (47, 1, 1), 20: (8, 264, 1),
    21: (47, 1, 1), 22: (8, 264, 1), 23: (94, 1, 1), 24: (15, 528, 1),
    25: (94, 1, 1), 26: (60, 33, 1),
}


def drs_neural_logical(pix_pass):
    """FFX_FSR4_PASS_{2,4,...,24} -> logical neural pass 1..12; else None."""
    m = re.fullmatch(r"FFX_FSR4_PASS_(\d+)", pix_pass or "")
    if not m:
        return None
    n = int(m.group(1))
    if n % 2 == 0 and 2 <= n <= 24:
        return n // 2
    return None


def drs_row(p, cls, qsuffix, dsuffix):
    """Mirror one Quality manifest entry as a DRS table row (selection-only).

    Class 1080: the Quality row verbatim (same blob pointer the Quality path
    uses; the capture verdict is that DRS executes the Quality set). Neural
    rows fail closed on SHA drift against the capture pins above. AE mirrors
    the Quality AE row (EXACT_411_REPLAY, COMPUTE-shaped root, 20x12; the
    frame path serves AE through its own 26063-exact root, never
    table-dispatched).
    Class 2160: the 2160-class row verbatim (same blob pointer the non-DRS
    2160 path uses; the resolution-matrix verdict is that DRS at 1440p and 4K
    output executes the common 2160-class chain with common a54e552f
    weights). No SHA re-pin: identity with the proven 2160 row holds by
    construction (same symbol). Per-output dispatch geometry is computed by
    Provider::Drs2160Dispatch, never read from these rows.
    Other classes: UNVALIDATED 1-byte placeholder rows (geometry retained for
    readability); no capture exists there, so nothing may dispatch.
    """
    qsym = "shaders_" + re.sub(r"[^a-z0-9]", "_", p["pix_pass"].lower()) + qsuffix
    dsym = "shaders_" + re.sub(r"[^a-z0-9]", "_", p["pix_pass"].lower()) + dsuffix
    disp = p["dispatch"] or [0, 0, 0]
    root = ROOT_ENUM.get(p["root"], "FSR411_ROOT_EPI") if p["root"] else "FSR411_ROOT_EPI"
    if cls in ("1080", "2160"):
        if cls == "1080":
            logical = drs_neural_logical(p["pix_pass"])
            if logical is not None:
                want = DRS1080_NEURAL_SHA.get(p["pix_pass"])
                got = (p["container"] or "0" * 64)[:64]
                if want is None or got != want:
                    raise SystemExit(f"DRS-1080 neural drift at {p['pix_pass']}: manifest {got} != capture {want}")
        cls_q = CLASS_ENUM[p["classification"]]
        sha = (p["container"] or "0" * 64)[:64]
        kpath = f'kernel_{qsym}' if p["kernel"] else "0"
        return (f'    {{ "{p["pix_pass"]}", "{p["role"]}", {cls_q}, {root}, '
                f'{{{disp[0]}u, {disp[1]}u, {disp[2]}u}}, {qsym}, '
                f'fsr411_size_{qsym}, "{sha}", {kpath} }},')
    sha0 = hashlib.sha256(b"\x00").hexdigest()
    return (f'    {{ "{p["pix_pass"]}", "{p["role"]}", FSR411_CLASS_UNVALIDATED, {root}, '
            f'{{{disp[0]}u, {disp[1]}u, {disp[2]}u}}, {dsym}, '
            f'fsr411_size_{dsym}, "{sha0}", 0 }},')


def main():
    m = json.loads(MANIFEST.read_text())
    mup = json.loads(MANIFEST_UP.read_text())
    up_by_pass = {p["pix_pass"]: p for p in mup["passes"]}
    for p in up_by_pass.values():
        if p["classification"] != "EXACT_411":
            raise SystemExit(f"UP integration refuses non-exact {p['pix_pass']}: {p['classification']}")
    lines = [
        "// GENERATED by bench/tools/gen_411_pass_table.py - do not edit by hand.",
        "// Pass table for the 4.1.1 FFX-compatible provider (Quality 960x540 transaction).",
        "// Classification gate: only EXACT_411 / EXACT_REPLAY may activate (fail-closed).",
        "// DRS-2160 rows alias the 2160-class payloads; their dispatch fields are 4K reference values only (see Provider::Drs2160Dispatch).",
        "#pragma once",
        "#include <stdint.h>",
        '#include "shader_blobs.h"',
        '#include "up_shader_blobs.h"',
        "",
        "enum fsr411_pass_class {",
        "    FSR411_CLASS_UNVALIDATED = 0, // refuses activation unless research opt-in",
        "    FSR411_CLASS_EXACT_REPLAY = 1, // AMD container, 0-mismatch replayed vs PIX capture",
        "    FSR411_CLASS_EXACT_411 = 2,    // our kernel, byte-identical to AMD on same prestate",
        "};",
        "",
        "enum fsr411_root_sig {",
        "    FSR411_ROOT_PRE = 0,      // 26176: UAV12 + SRV19 + root CBV b1/b0 + static samplers",
        "    FSR411_ROOT_EPI,          // 26033: UAV12 + root CBV b0",
        "    FSR411_ROOT_COMPUTE,      // 26039: UAV12 + SRV19 + root CBV b0",
        "    FSR411_ROOT_NOCBV,        // 26044: UAV12 + SRV19",
        "    FSR411_ROOT_POST,         // 26065: UAV12 + SRV18 + root CBV b1",
        "};",
        "",
        "struct fsr411_pass_entry {",
        "    const char* pix_pass;      // PIX/AMD label (authoritative identity)",
        "    const char* role;",
        "    enum fsr411_pass_class classification;",
        "    enum fsr411_root_sig root;",
        "    uint32_t dispatch[3];",
        "    const unsigned char* dxbc; // container/kernel DXBC blob (shader_blobs.h)",
        "    uint32_t dxbc_size;",
        "    const char* dxbc_sha256;   // pinned hash of the blob",
        "    const char* kernel_path;   // our EXACT_411 HLSL source (or NULL)",
        "};",
        "",
        "#ifdef __cplusplus",
        "extern \"C\" {",
        "#endif",
        "extern const struct fsr411_pass_entry fsr411_pass_table[];",
        "extern const int fsr411_pass_count;",
        "extern const struct fsr411_pass_entry fsr411_pass_table_2160[];",
        "extern const int fsr411_pass_count_2160;",
        "extern const struct fsr411_pass_entry fsr411_pass_table_4320[];",
        "extern const int fsr411_pass_count_4320;",
        "extern const struct fsr411_pass_entry fsr411_pass_table_drs[];",
        "extern const int fsr411_pass_count_drs;",
        "extern const struct fsr411_pass_entry fsr411_pass_table_drs_2160[];",
        "extern const int fsr411_pass_count_drs_2160;",
        "extern const struct fsr411_pass_entry fsr411_pass_table_drs_4320[];",
        "extern const int fsr411_pass_count_drs_4320;",
        "extern const struct fsr411_pass_entry fsr411_pass_table_up[];",
        "extern const int fsr411_pass_count_up;",
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
    ]
    body = ["#ifdef FSR411_PASS_TABLE_IMPLEMENTATION",
            "#include <stddef.h>",
            "const struct fsr411_pass_entry fsr411_pass_table[] = {"]
    for p in m["passes"]:
        sym = "shaders_" + re.sub(r"[^a-z0-9]", "_", p["pix_pass"].lower())
        cls = CLASS_ENUM[p["classification"]]
        root = ROOT_ENUM.get(p["root"], "FSR411_ROOT_EPI") if p["root"] else "FSR411_ROOT_EPI"
        disp = p["dispatch"] or [0, 0, 0]
        sha = (p["container"] or "0" * 64)[:64]
        kpath = f'kernel_{sym}' if p["kernel"] else "0"
        body.append(f'    {{ "{p["pix_pass"]}", "{p["role"]}", {cls}, {root}, '
                    f'{{{disp[0]}u, {disp[1]}u, {disp[2]}u}}, {sym}, '
                    f'fsr411_size_{sym}, "{sha}", {kpath} }},')
    body.append("};")
    body.append(f"const int fsr411_pass_count = {len(m['passes'])};")
    # ---- Ultra Performance preset 5: captured 1920x1055 transaction. The
    # nine specialized passes use homegrown EXACT_411 UP blobs; the remaining
    # rows reuse common payloads. Every dispatch is pinned to the capture.
    body.append("const struct fsr411_pass_entry fsr411_pass_table_up[] = {")
    for p in m["passes"]:
        match = re.fullmatch(r"FFX_FSR4_PASS_(\d+)", p["pix_pass"] or "")
        pass_num = int(match.group(1)) if match else None
        if p["pix_pass"] == "FFX_FSR4_SPD_AUTOEXPOSURE_PASS":
            disp = (10, 6, 1)
        elif pass_num in UP1080_DISPATCH:
            disp = UP1080_DISPATCH[pass_num]
        else:
            raise SystemExit(f"UP dispatch missing for {p['pix_pass']}")
        root = ROOT_ENUM.get(p["root"], "FSR411_ROOT_EPI") if p["root"] else "FSR411_ROOT_EPI"
        up = up_by_pass.get(p["pix_pass"])
        if up:
            sym = "shaders_up_" + re.sub(r"[^a-z0-9]", "_", p["pix_pass"].lower())
            sha = up["dxbc_sha256"]
            kpath = f"kernel_{sym}"
            cls = "FSR411_CLASS_EXACT_411"
        else:
            sym = "shaders_" + re.sub(r"[^a-z0-9]", "_", p["pix_pass"].lower())
            sha = (p["container"] or "0" * 64)[:64]
            kpath = f'kernel_{sym}' if p["kernel"] else "0"
            cls = CLASS_ENUM[p["classification"]]
        body.append(f'    {{ "{p["pix_pass"]}", "{p["role"]}", {cls}, {root}, '
                    f'{{{disp[0]}u, {disp[1]}u, {disp[2]}u}}, {sym}, '
                    f'fsr411_size_{sym}, "{sha}", {kpath} }},')
    if len(up_by_pass) != 9:
        raise SystemExit(f"UP integration expects 9 specialized passes, got {len(up_by_pass)}")
    body.append("};")
    body.append(f"const int fsr411_pass_count_up = {len(m['passes'])};")
    # ---- 2160 class table: same struct, _2160 blob symbols, guards-derived
    # dispatches from provider_manifest_2160.json (all EXACT_411, else the
    # manifest builder above refuses to emit the entry at all). ----
    m2160 = json.loads(MANIFEST_2160.read_text())
    body.append("const struct fsr411_pass_entry fsr411_pass_table_2160[] = {")
    for p in m2160["passes"]:
        sym = "shaders_" + re.sub(r"[^a-z0-9]", "_", p["pix_pass"].lower()) + "_2160"
        cls = CLASS_ENUM[p["classification"]]
        root = ROOT_ENUM.get(p["root"], "FSR411_ROOT_EPI") if p["root"] else "FSR411_ROOT_EPI"
        disp = p["dispatch"] or [0, 0, 0]
        sha = (p["container"] or "0" * 64)[:64]
        kpath = f'kernel_{sym}' if p["kernel"] else "0"
        body.append(f'    {{ "{p["pix_pass"]}", "{p["role"]}", {cls}, {root}, '
                    f'{{{disp[0]}u, {disp[1]}u, {disp[2]}u}}, {sym}, '
                    f'fsr411_size_{sym}, "{sha}", {kpath} }},')
    body.append("};")
    body.append(f"const int fsr411_pass_count_2160 = {len(m2160['passes'])};")
    # ---- 4320 class table: same struct, _4320 blob symbols, guards-derived
    # dispatches from provider_manifest_4320.json (all EXACT_411, else the
    # manifest builder refuses to emit the entry at all). ----
    m4320 = json.loads(MANIFEST_4320.read_text())
    body.append("const struct fsr411_pass_entry fsr411_pass_table_4320[] = {")
    for p in m4320["passes"]:
        sym = "shaders_" + re.sub(r"[^a-z0-9]", "_", p["pix_pass"].lower()) + "_4320"
        cls = CLASS_ENUM[p["classification"]]
        root = ROOT_ENUM.get(p["root"], "FSR411_ROOT_EPI") if p["root"] else "FSR411_ROOT_EPI"
        disp = p["dispatch"] or [0, 0, 0]
        sha = (p["container"] or "0" * 64)[:64]
        kpath = f'kernel_{sym}' if p["kernel"] else "0"
        body.append(f'    {{ "{p["pix_pass"]}", "{p["role"]}", {cls}, {root}, '
                    f'{{{disp[0]}u, {disp[1]}u, {disp[2]}u}}, {sym}, '
                    f'fsr411_size_{sym}, "{sha}", {kpath} }},')
    body.append("};")
    body.append(f"const int fsr411_pass_count_4320 = {len(m4320['passes'])};")
    # ---- DRS tables (append-only): selection-only, no AMD bytes. 1080 rows
    # alias the Quality rows verbatim; 2160/4320 rows are all UNVALIDATED
    # placeholders (fail-closed, no capture at those classes). ----
    for mfest, cls, qsuf, dsuf, tname, cname in (
            (m, "1080", "", "_drs", "fsr411_pass_table_drs", "fsr411_pass_count_drs"),
            (m2160, "2160", "_2160", "_drs_2160", "fsr411_pass_table_drs_2160", "fsr411_pass_count_drs_2160"),
            (m4320, "4320", "_4320", "_drs_4320", "fsr411_pass_table_drs_4320", "fsr411_pass_count_drs_4320")):
        body.append(f"const struct fsr411_pass_entry {tname}[] = {{")
        for p in mfest["passes"]:
            body.append(drs_row(p, cls, qsuf, dsuf))
        body.append("};")
        body.append(f"const int {cname} = {len(mfest['passes'])};")
    body.append("#endif  // FSR411_PASS_TABLE_IMPLEMENTATION")
    body.append("")
    OUT.write_text("\n".join(lines + body) + "\n", encoding="utf8")
    print("wrote", OUT, len(m["passes"]), "1080 +", len(m2160["passes"]), "2160 +", len(m4320["passes"]), "4320 pass entries + DRS tables")


if __name__ == "__main__":
    main()
