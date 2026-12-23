#!/usr/bin/env python3
"""Build the FFX-compatible FSR 4.1.2 Lite (1080p Standard) INT8 provider DLL
from clean-room HLSL sources plus a user-supplied official AMD 4.1.2 Lite DLL.

Zero AMD shader/weight bytes are vendored in this repo:
  1. Carves the 27,392 B Lite Standard initializer (t21_lite_std, SHA-256
     4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e) from
     --dll and zero-pads it to 131,072 B for t18 upload.
  2. Compiles the 9 Lite 1080p clean-room kernels, their cs1/2/3 PRE/POST
     colour variants, AE (ae_ours.hlsl), and the 5 RCAS variants via dxc.
     With --vega-fix (bit-exact) or --vega-fp16 (experimental), compiles the
     Vega-safe dot4 paths and audits every dot4 DXBC (unsafe_calls=0).
  3. Generates the provider411 codegen headers/sources into --gen-dir.
  4. Invokes CMake with -DFSR411_LITE_1080=ON to build
     amd_fidelityfx_upscaler_dx12.dll (and optionally runs ffx411_smoke).

Usage:
    python bench/tools/build_412_lite_dll.py --dll <4.1.2 Lite DLL> --ffx-sdk-root <SDK checkout> [--vega-fix] [--build-dir ...] [--smoke]
"""
import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parents[2]
PROVIDER_DIR = PUBLIC_ROOT / "bench/provider411"
SHADERS = PUBLIC_ROOT / "bench/shaders"
LITE_MANIFEST = SHADERS / "reimpl412_lite/manifest_412_lite_1080.json"
CAS_HLSL = PROVIDER_DIR / "cas_sharpen.hlsl"

AE_SYM = "shaders_ffx_fsr4_spd_autoexposure_pass"
CAS_VARIANTS = [("ae0", 0, 0), ("ae1", 0, 1), ("cs1", 1, 0), ("cs2", 2, 0), ("cs3", 3, 0)]
COLOR_CS = (1, 2, 3)
COLOR_CS_NAMES = {1: "NON_LINEAR", 2: "SRGB", 3: "PQ"}
EXPOSURE_NAMES = ("r_auto_exposure_texture", "r_input_exposure")
PREPOST_NO_SRV = 0xFFFFFFFF
SDK_EXPOSURE_SRV = 17
NO_AE_EXPOSURE_SRV = 6

PRE_CBV_SIZE = 35584
POST_CBV_SIZE = 24576
TENSOR_SLOTS = 17
INIT_BUF_SIZE = 131072
WORK_W, WORK_H = 960, 540
UP_W, UP_H = 1920, 1080
_SLOT_LEVELS = ["W", "U", "W", "W", "H", "H", "H", "Q", "Q", "Q",
                "H", "H", "W", "W", "U", "U", "U"]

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


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"FAILED: {' '.join(str(c) for c in cmd)}\n{r.stderr[-3000:]}")
        sys.exit(2)
    return r


def tensor_slice_bytes(k=1):
    dims = {"W": (WORK_W * k, WORK_H * k), "U": (UP_W * k, UP_H * k),
            "H": (WORK_W * k // 2, WORK_H * k // 2), "Q": (WORK_W * k // 4, WORK_H * k // 4)}
    out = bytearray()
    for lv in _SLOT_LEVELS:
        w, h = dims[lv]
        out += struct.pack("<4I", w, h, 0, 0)
    assert len(out) == TENSOR_SLOTS * 16 == 272
    return bytes(out)


def sym_for(pix_pass):
    return "shaders_" + re.sub(r"[^a-z0-9]", "_", pix_pass.lower())


def emit_c_array(name, data, declare, out_lines, per_line=16):
    out_lines.append(f"{declare} {name}[] = {{")
    for i in range(0, len(data), per_line):
        chunk = data[i:i + per_line]
        out_lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    out_lines.append("};")


def carve_lite_t18(dll_path: Path, expected_size: int, expected_sha: str) -> bytes:
    data = dll_path.read_bytes()
    # Fast path: known 4.1.2l-exact offset 0xc04a00
    for off in (0xc04a00,):
        if off + expected_size <= len(data):
            cand = data[off:off + expected_size]
            if hashlib.sha256(cand).hexdigest() == expected_sha:
                print(f"  carved t21_lite_std ({expected_size} B) @ 0x{off:x}, sha256={expected_sha[:16]}... OK")
                return cand
    # Fallback: scan 16-byte aligned blocks for matching SHA-256 on first 16 B prefix
    # (prepass weights are non-zero; check 256-byte aligned first, then 16-byte)
    for step in (256, 16):
        for off in range(0, len(data) - expected_size + 1, step):
            if data[off:off + 4] == b"\x00\x00\x00\x00":
                continue
            cand = data[off:off + expected_size]
            if hashlib.sha256(cand).hexdigest() == expected_sha:
                print(f"  carved t21_lite_std ({expected_size} B) @ 0x{off:x}, sha256={expected_sha[:16]}... OK")
                return cand
    print(f"ERROR: could not find 4.1.2 Lite Standard t18 ({expected_size} B, sha256 {expected_sha}) in {dll_path}")
    sys.exit(2)


def probe_exposure_srv(dxc, dxbc_path):
    ll = run([dxc, "-dumpbin", str(dxbc_path)]).stdout
    for line in ll.splitlines():
        if "r_auto_exposure_texture" in line or "r_input_exposure" in line:
            m = re.search(r"\bt(\d+)\s+\d+\s*$", line)
            if m:
                return int(m.group(1))
    return None


def verify_vega_dxil(dxc, dxbc_path):
    ll_txt = run([dxc, "-dumpbin", str(dxbc_path)]).stdout
    ll_path = Path(dxbc_path).with_suffix(".ll")
    ll_path.write_text(ll_txt, encoding="utf8")
    r = subprocess.run(
        [sys.executable, str(HERE.parent / "vega_dot4_dyn_dxil.py"), "--verify", str(ll_path)],
        capture_output=True, text=True,
    )
    ll_path.unlink(missing_ok=True)
    if r.returncode != 0:
        print(f"VEGA DOT4 SAFETY AUDIT FAILED on {dxbc_path.name}:\n{r.stdout}{r.stderr}")
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dll", required=True, help="Path to user-supplied official AMD FSR 4.1.2 Lite DLL")
    ap.add_argument("--ffx-sdk-root", required=True, help="Path to FidelityFX-SDK checkout")
    ap.add_argument("--dxc", default=None, help="Path to dxc.exe")
    ap.add_argument("--build-dir", default=str(PROVIDER_DIR / "build_lite_1080"))
    ap.add_argument("--gen-dir", default=None)
    ap.add_argument("--vega-fix", action="store_true", help="Compile bit-exact Vega 8 dot4 fix (-DFSR4_VEGA_DOT4_DYN=1)")
    ap.add_argument("--vega-fp16", action="store_true", help="Compile experimental packed-FP16 dot4 (-DFSR4_VEGA_FP16_DOT4=1)")
    ap.add_argument("--codegen-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.vega_fix and args.vega_fp16:
        print("Cannot combine --vega-fix and --vega-fp16")
        return 2
    vega_mode = "dyn" if args.vega_fix else ("fp16" if args.vega_fp16 else None)

    dxc = args.dxc or shutil.which("dxc")
    if not dxc:
        print("dxc.exe not found; pass --dxc")
        return 2

    ffx_sdk = Path(args.ffx_sdk_root).resolve()
    build_dir = Path(args.build_dir).resolve()
    gen = Path(args.gen_dir).resolve() if args.gen_dir else (build_dir / "gen")
    dxbc_dir = gen / "dxbc"
    dxbc_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(LITE_MANIFEST.read_text(encoding="utf8"))

    # 1. Carve t21_lite_std
    print("== step 1/4: carve t21_lite_std from official 4.1.2 Lite DLL ==")
    raw_t18 = carve_lite_t18(Path(args.dll), manifest["t18_size"], manifest["t18_sha256"])
    t18 = raw_t18 + bytes(INIT_BUF_SIZE - len(raw_t18))

    # 2. Compile Lite kernels + colour variants + RCAS
    print(f"== step 2/4: compile Lite 1080p kernels (vega={vega_mode or 'off'}) ==")
    vega_flags = []
    if vega_mode == "dyn":
        vega_flags = ["-DFSR4_VEGA_DOT4_DYN=1", "-I", str(SHADERS)]
    elif vega_mode == "fp16":
        vega_flags = ["-DFSR4_VEGA_FP16_DOT4=1", "-enable-16bit-types", "-I", str(SHADERS)]

    compiled = {}
    ae_dxbc = None
    pre_defines = [
        "-HV", "2021", "-DFFX_MLSR_AUTOEXPOSURE_ENABLED=1",
        "-DFFX_MLSR_DEPTH_INVERTED=1", "-DFFX_MLSR_JITTERED_MOTION_VECTORS=0",
        "-DFFX_MLSR_LOW_RES_MV=1", "-DFFX_MLSR_RESOLUTION=0",
        "-I", str(SHADERS / "reimpl411"),
        "-I", str(ffx_sdk / "Kits/FidelityFX/upscalers/fsr4/dx12"),
    ]
    sdk_inc = [
        "-I", str(ffx_sdk / "Kits/FidelityFX/api/internal/gpu"),
        "-I", str(ffx_sdk / "Kits/FidelityFX/upscalers/fsr4/include/gpu"),
        "-I", str(ffx_sdk / "Kits/FidelityFX/upscalers/fsr4/internal/shaders"),
    ]
    for p in manifest["passes"]:
        pix = p["pix_pass"]
        src = PUBLIC_ROOT / p["kernel"]
        out = dxbc_dir / f"{sym_for(pix)}.dxbc"
        cmd = [dxc, "-T", p["profile"], "-E", p["entry"], "-O3", "-Fo", str(out), str(src)]
        if p.get("enable_16bit_types"):
            cmd.append("-enable-16bit-types")
        if "AUTOEXPOSURE" in pix:
            cmd += ["-HV", "2021", "-DFFX_GPU=1", "-DFFX_HLSL=1"] + sdk_inc[:4]
        elif pix == "FFX_FSR4_PASS_0":
            cmd += ["-DFFX_MLSR_COLORSPACE=0"] + pre_defines
        if p.get("has_dot4"):
            cmd += vega_flags
        run(cmd)
        if p.get("has_dot4") and vega_mode:
            verify_vega_dxil(dxc, out)
        blob = out.read_bytes()
        if "AUTOEXPOSURE" in pix:
            ae_dxbc = blob
        else:
            compiled[pix] = blob
        print(f"  {pix:30s} {src.name:24s} -> {len(blob):6d} B")

    # Colour variants (cs1/2/3) of PRE and Lite POST
    color_families = [
        ("pre_lite", "shaders_ffx_fsr4_pass_0",
         PUBLIC_ROOT / "bench/shaders/reimpl411/pre_rev_411.hlsl",
         "fsr4_model_v07_fp8_no_scale_prepass", "cs_6_6", True, False),
        ("post_lite", "shaders_ffx_fsr4_pass_26",
         PUBLIC_ROOT / "bench/shaders/reimpl412_lite/lite_postpass.hlsl",
         "fsr4_model_v07_fp8_no_scale_postpass", "cs_6_6", True, True),
    ]
    color_out = []
    for stem, base_sym, src, entry, prof, f16, has_dot4 in color_families:
        variants = {}
        for cs in COLOR_CS:
            out = dxbc_dir / f"{stem}_cs{cs}.dxbc"
            cmd = [dxc, "-T", prof, "-E", entry, "-O3", "-no-warnings",
                   f"-DFFX_MLSR_COLORSPACE={cs}", "-Fo", str(out), str(src)]
            if f16:
                cmd.append("-enable-16bit-types")
            if stem == "pre_lite":
                cmd += pre_defines
            if has_dot4:
                cmd += vega_flags
            run(cmd)
            if has_dot4 and vega_mode:
                verify_vega_dxil(dxc, out)
            variants[cs] = out.read_bytes()
        color_out.append((stem, base_sym, variants))
    print(f"  colour variants: {len(color_out) * 3} compiled")

    # RCAS 5 variants
    cas = {}
    for name, cs, ae in CAS_VARIANTS:
        out = dxbc_dir / f"cas_{name}.dxbc"
        cmd = [
            dxc, "-T", "cs_6_4", "-E", "fsr_rcas_pass", "-O3", "-HV", "2021",
            "-enable-16bit-types", "-no-warnings",
            f"-DFFX_MLSR_COLORSPACE={cs}", f"-DFFX_MLSR_AUTOEXPOSURE_ENABLED={ae}",
            *sdk_inc, "-Fo", str(out), str(CAS_HLSL),
        ]
        run(cmd)
        srv = probe_exposure_srv(dxc, out)
        cas[name] = (out.read_bytes(), srv)
    print(f"  RCAS variants: {len(cas)} compiled")

    # 3. Codegen
    print("== step 3/4: emit provider411 codegen ==")
    blobs, decls, rows = [], [], []
    emitted = set()
    blob_count = 0

    def emit_blob(sym, data, comment):
        blobs.append(f"// {comment}")
        emit_c_array(sym, data, 'extern "C" const unsigned char', blobs)
        blobs.append(f'extern "C" const unsigned int fsr411_size_{sym} = {len(data)};')
        blobs.append("")
        decls.append(sym)
        emitted.add(sym)

    for p in manifest["passes"]:
        pix = p["pix_pass"]
        if "AUTOEXPOSURE" in pix:
            sym, data = AE_SYM, ae_dxbc
        else:
            sym, data = sym_for(pix), compiled[pix]
        sha = hashlib.sha256(data).hexdigest()
        if sym not in emitted:
            emit_blob(sym, data, f"{pix}: {p['role']} (compiled at build time)")
            blob_count += 1
            blobs.append(f'extern "C" const char* kernel_{sym} = "{p["kernel"]}";')
        d = p["dispatch"] or [0, 0, 0]
        rows.append(
            f'    {{ "{pix}", "{p["role"]}", {CLASS_ENUM[p["classification"]]}, '
            f'{ROOT_ENUM[p["root"]] if p.get("root") else "FSR411_ROOT_EPI"}, '
            f'{{{d[0]}u, {d[1]}u, {d[2]}u}}, {sym}, fsr411_size_{sym}, '
            f'"{sha}", kernel_{sym} }},'
        )

    (gen / "shader_blobs.cpp").write_text(
        "// GENERATED by bench/tools/build_412_lite_dll.py - do not edit.\n"
        '#include "shader_blobs.h"\n\n' + "\n".join(blobs) +
        f"\nconst unsigned int fsr411_blob_count = {blob_count};\n", encoding="utf8")

    hdr = ["// GENERATED by bench/tools/build_412_lite_dll.py - do not edit.",
           "#pragma once", '#include <stdint.h>', "",
           '#ifdef __cplusplus', 'extern "C" {', "#endif"]
    for sym in decls:
        hdr += [f'extern const unsigned char {sym}[];',
                f'extern const unsigned int fsr411_size_{sym};',
                f'extern const char* kernel_{sym};']
    hdr += ["#ifdef __cplusplus", "}", "#endif",
            "extern const unsigned int fsr411_blob_count;"]
    (gen / "shader_blobs.h").write_text("\n".join(hdr) + "\n", encoding="utf8")

    (gen / "pass_table.h").write_text(
        "// GENERATED by bench/tools/build_412_lite_dll.py - do not edit.\n"
        "#pragma once\n#include <stdint.h>\n#include \"shader_blobs.h\"\n\n"
        "enum fsr411_pass_class {\n"
        "    FSR411_CLASS_UNVALIDATED = 0,\n"
        "    FSR411_CLASS_EXACT_REPLAY = 1,\n"
        "    FSR411_CLASS_EXACT_411 = 2,\n};\n\n"
        "enum fsr411_root_sig {\n"
        "    FSR411_ROOT_PRE = 0,\n"
        "    FSR411_ROOT_EPI,\n"
        "    FSR411_ROOT_COMPUTE,\n"
        "    FSR411_ROOT_NOCBV,\n"
        "    FSR411_ROOT_POST,\n};\n\n"
        "struct fsr411_pass_entry {\n"
        "    const char* pix_pass;\n    const char* role;\n"
        "    enum fsr411_pass_class classification;\n"
        "    enum fsr411_root_sig root;\n    uint32_t dispatch[3];\n"
        "    const unsigned char* dxbc;\n    uint32_t dxbc_size;\n"
        "    const char* dxbc_sha256;\n    const char* kernel_path;\n};\n\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "extern const struct fsr411_pass_entry fsr411_pass_table[];\n"
        "extern const int fsr411_pass_count;\n"
        "#ifdef __cplusplus\n}\n#endif\n\n"
        "#ifdef FSR411_PASS_TABLE_IMPLEMENTATION\n#include <stddef.h>\n"
        "const struct fsr411_pass_entry fsr411_pass_table[] = {\n" +
        "\n".join(rows) + "\n};\n"
        f"const int fsr411_pass_count = {len(rows)};\n#endif\n", encoding="utf8")

    # CAS
    cas_cpp = ["// GENERATED by bench/tools/build_412_lite_dll.py - do not edit.",
               '#include "cas_variants.h"', ""]
    for name, _, _ in CAS_VARIANTS:
        data, _srv = cas[name]
        emit_c_array(f"fsr411_cas_dxbc_{name}", data, 'extern "C" const unsigned char', cas_cpp)
        cas_cpp.append(f'extern "C" const unsigned int fsr411_cas_size_{name} = {len(data)};')
        cas_cpp.append("")

    def cas_entry(name):
        data, srv = cas[name]
        sha = hashlib.sha256(data).hexdigest()
        srv_lit = "FSR411_NO_SRV" if srv is None else f"{srv}u"
        return f'{{ fsr411_cas_dxbc_{name}, {len(data)}u, "{sha}", {srv_lit} }}'

    cas_cpp += [
        'extern "C" const struct fsr411_cas_blob fsr411_cas_variant_by_cs[4] = {',
        "    { 0, 0, 0, 0 },",
        f"    {cas_entry('cs1')},", f"    {cas_entry('cs2')},", f"    {cas_entry('cs3')},",
        "};",
        'extern "C" const struct fsr411_cas_blob fsr411_cas_variant_by_ae[2] = {',
        f"    {cas_entry('ae0')},", f"    {cas_entry('ae1')},",
        "};", ""]
    (gen / "cas_variants.cpp").write_text("\n".join(cas_cpp), encoding="utf8")
    (gen / "cas_variants.h").write_text(
        "// GENERATED by bench/tools/build_412_lite_dll.py - do not edit.\n"
        "#pragma once\n\n"
        "#define FSR411_NO_SRV 0xFFFFFFFFu\n"
        f"#define FSR411_EXPOSURE_SRV {SDK_EXPOSURE_SRV}u\n"
        f"#define FSR411_EXPOSURE_SRV_NO_AE {NO_AE_EXPOSURE_SRV}u\n"
        "struct fsr411_cas_blob { const unsigned char* dxbc; unsigned int size;\n"
        "                         const char* sha256; unsigned int exposure_srv; };\n\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "extern const struct fsr411_cas_blob fsr411_cas_variant_by_cs[4];\n"
        "extern const struct fsr411_cas_blob fsr411_cas_variant_by_ae[2];\n"
        "#ifdef __cplusplus\n}\n#endif\n", encoding="utf8")

    cas_inc = ["// GENERATED by bench/tools/build_412_lite_dll.py - do not edit."]
    emit_c_array("kCasDxbc", cas["ae0"][0], "static const unsigned char", cas_inc)
    cas_inc.append(f"static const unsigned kCasDxbcSize = {len(cas['ae0'][0])}u;")
    (gen / "cas_blob.inc").write_text("\n".join(cas_inc) + "\n", encoding="utf8")

    # CBV + Tensor slices
    cbv = ["// GENERATED by bench/tools/build_412_lite_dll.py - do not edit."]
    emit_c_array("kPreCbv1", bytes(PRE_CBV_SIZE), "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizePreCbv1 = 35584u;")
    emit_c_array("kPostCbv1", bytes(POST_CBV_SIZE), "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizePostCbv1 = 24576u;")
    for name, k in (("kTensorSlice", 1), ("kTensorSlice2160", 2), ("kTensorSlice4320", 4)):
        data = tensor_slice_bytes(k)
        emit_c_array(name, data, "static const unsigned char", cbv)
        cbv.append(f"static const unsigned kSize{name[1:]} = 272u;")
    (gen / "cbv_blobs.inc").write_text("\n".join(cbv) + "\n", encoding="utf8")

    # t18 (27,392 B zero-padded to 131,072 B)
    t18_lines = ["// GENERATED by bench/tools/build_412_lite_dll.py - do not edit.",
                 f"// t21_lite_std ({len(raw_t18)} B) zero-padded to {len(t18)} B."]
    emit_c_array("kT18", t18, "static const unsigned char", t18_lines)
    t18_lines.append("static const size_t kSizeT18 = sizeof(kT18);")
    (gen / "t18_blob.inc").write_text("\n".join(t18_lines) + "\n", encoding="utf8")

    # AE
    ae_lines = ["// GENERATED by bench/tools/build_412_lite_dll.py - do not edit."]
    emit_c_array("kAeDxbc", ae_dxbc, "static const unsigned char", ae_lines)
    ae_lines.append(f"static const unsigned kAeDxbcSize = {len(ae_dxbc)};")
    (gen / "ae_blob.inc").write_text("\n".join(ae_lines) + "\n", encoding="utf8")

    # Colour variants
    prep_h = [
        "// GENERATED by bench/tools/build_412_lite_dll.py - do not edit.",
        "#pragma once", "#include <stdint.h>", "",
        f"#define FSR411_PREPOST_NO_SRV {PREPOST_NO_SRV}u",
        "struct fsr411_prepost_blob { const unsigned char* dxbc; unsigned int size;",
        "                            const char* sha256; unsigned int exposure_srv; };",
        "typedef struct fsr411_prepost_blob fsr411_prepost_blob;", "",
        '#ifdef __cplusplus\nextern "C" {\n#endif',
        "extern const struct fsr411_prepost_blob* fsr411_prepost_variant(",
        "    const unsigned char* linear_dxbc, unsigned int colorspace);",
        "#ifdef __cplusplus\n}\n#endif",
    ]
    prep_cpp = ["// GENERATED by bench/tools/build_412_lite_dll.py - do not edit.",
                '#include "prepost_colorspace_blobs.h"',
                '#include "shader_blobs.h"', ""]
    lookups = []
    for stem, base_sym, variants in color_out:
        for cs in COLOR_CS:
            data = variants[cs]
            sym = f"shaders_fsr411_prepost_{stem}_cs{cs}"
            emit_c_array(sym, data, 'extern "C" const unsigned char', prep_cpp)
            prep_cpp.append(f'extern "C" const unsigned int fsr411_size_{sym} = {len(data)};')
        prep_cpp.append(f"static const struct fsr411_prepost_blob fsr411_prepost_{stem}[3] = {{")
        for cs in COLOR_CS:
            data = variants[cs]
            sym = f"shaders_fsr411_prepost_{stem}_cs{cs}"
            sha = hashlib.sha256(data).hexdigest()
            prep_cpp.append(f'  {{ {sym}, fsr411_size_{sym}, "{sha}", FSR411_PREPOST_NO_SRV }},')
        prep_cpp += ["};", ""]
        lookups.append((base_sym, stem))
    prep_cpp += ['extern "C" const struct fsr411_prepost_blob* fsr411_prepost_variant(',
                 "    const unsigned char* linear_dxbc, unsigned int colorspace) {",
                 "  if (linear_dxbc == 0 || colorspace < 1 || colorspace > 3) return 0;",
                 "  const unsigned int idx = colorspace - 1;"]
    for base_sym, stem in lookups:
        prep_cpp.append(f"  if (linear_dxbc == {base_sym}) return &fsr411_prepost_{stem}[idx];")
    prep_cpp += ["  return 0;", "}", ""]
    (gen / "prepost_colorspace_blobs.h").write_text("\n".join(prep_h) + "\n", encoding="utf8")
    (gen / "prepost_colorspace_blobs.cpp").write_text("\n".join(prep_cpp), encoding="utf8")
    print(f"  gen dir: {gen}")

    if args.codegen_only:
        print("codegen-only: stopping before CMake.")
        return 0

    # 4. CMake build
    print("== step 4/4: CMake build (FSR411_LITE_1080=ON) ==")
    cfg = ["cmake", "-S", str(PROVIDER_DIR.resolve()), "-B", str(build_dir),
           "-G", "Visual Studio 18 2026", "-A", "x64",
           "-DFSR411_LITE_1080=ON",
           f"-DFSR411_GEN_DIR={gen}", f"-DFFX_SDK_ROOT={ffx_sdk}"]
    run(cfg)
    run(["cmake", "--build", str(build_dir), "--config", "Release", "--parallel", "4"])
    cands = sorted(build_dir.rglob("*fidelityfx_upscaler_dx12.dll"))
    if not cands:
        print("built DLL not found under", build_dir)
        return 2
    dll = cands[0]
    print(f"DLL: {dll} ({dll.stat().st_size} bytes, sha256 {hashlib.sha256(dll.read_bytes()).hexdigest()[:16]}...)")

    if args.smoke:
        smoke = build_dir / "Release/ffx411_smoke.exe"
        if not smoke.is_file():
            smoke = build_dir / "ffx411_smoke.exe"
        run([str(smoke), str(dll)], cwd=str(smoke.parent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
