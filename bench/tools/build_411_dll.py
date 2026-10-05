#!/usr/bin/env python3
"""Build the FFX-compatible 4.1.1 INT8 provider DLL from public sources plus
an official AMD provider DLL you supply yourself.

Pipeline (no AMD bytes vendored; everything proprietary is derived locally):
  1. extract_411_official.py carves the t18 initializer out of your
     official DLL, hash-verified against the pinned model hash. (All 28
     passes are reimplemented, so no AMD containers are needed.)
  2. dxc compiles the 28 reimplemented kernels (bench/shaders/reimpl411/)
     and the proven autoexposure kernel (candidates/ae_411_ours/ae_ours.hlsl).
     The 28 outputs are byte-identical to the validated blobs (see the
     reimpl411 README); the build refuses to continue on any compile error.
  3. Codegen emits shader_blobs.cpp/.h, pass_table.h, cbv_blobs.inc
     (zero-filled PRE/POST templates + a synthesized 272 B tensor slice),
     t18_blob.inc and ae_blob.inc into --gen-dir (default: <build>/gen).
  4. CMake builds the DLL (output name must stay
     amd_fidelityfx_upscaler_dx12.dll: game backends locate the provider by
     filename) plus the CPU-only smoke test. The DLL is local-only
     (*.dll is gitignored); never commit it.

Constant-buffer synthesis (why no capture bytes are needed):
  - PRE/POST b1: every byte the shaders read (header bytes 0-95, per the
    published cbuffer-footprint forensics) is written per-frame by
    Provider::PatchFrameCbvs from live dispatch values; all remaining bytes
    are zero in the measured exports and unread. The template is zeros.
  - Tensor b0 (272 B, 17 slots of (w,h,0,0)): the slot->pyramid-level layout
    below is measured geometry; the values derive from the pinned working
    class (960x540, upscale 1920x1080), which the provider holds fixed
    across render presets. No capture bytes.

Usage:
    python bench/tools/build_411_dll.py --dll <official dll> --ffx-sdk-root <SDK checkout> [--build-dir bench/provider411/build] [--smoke]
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
DEFAULT_MANIFEST = PUBLIC_ROOT / "bench/shaders/reimpl411/manifest_411_quality_p4.json"
AE_HLSL = PUBLIC_ROOT / "bench/shaders/candidates/ae_411_ours/ae_ours.hlsl"

PRE_CBV_SIZE = 35584
POST_CBV_SIZE = 24576
TENSOR_SLOTS = 17

# Pinned working class (provider holds tensor/middle dispatches on it).
WORK_W, WORK_H = 960, 540
UP_W, UP_H = 1920, 1080
# Measured slot->pyramid-level layout (Quality transaction): W=working,
# U=upscale, H=half (480x270), Q=quarter (240x135).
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


def tensor_slice_bytes():
    dims = {"W": (WORK_W, WORK_H), "U": (UP_W, UP_H),
            "H": (WORK_W // 2, WORK_H // 2), "Q": (WORK_W // 4, WORK_H // 4)}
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


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"FAILED: {' '.join(str(c) for c in cmd)}\n{r.stderr[-3000:]}")
        sys.exit(2)
    return r


def main():
    ap = argparse.ArgumentParser(description="Build the 4.1.1 provider DLL from public sources + official DLL.")
    ap.add_argument("--dll", required=True, help="your official amd_fidelityfx_upscaler_dx12.dll")
    ap.add_argument("--ffx-sdk-root", default=None, help="FidelityFX-SDK checkout (or $FFX_SDK_ROOT)")
    ap.add_argument("--dxc", default=None, help="dxc path (default: PATH lookup)")
    ap.add_argument("--build-dir", default=str(PROVIDER_DIR / "build"))
    ap.add_argument("--gen-dir", default=None, help="codegen output (default: <build>/gen)")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--codegen-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="run the CPU-only smoke test on the built DLL")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    passes = manifest["passes"]
    build_dir = Path(args.build_dir).resolve()
    gen = Path(args.gen_dir).resolve() if args.gen_dir else build_dir / "gen"
    gen.mkdir(parents=True, exist_ok=True)

    # 1. Extract official bits (t18 only; all 28 passes are homegrown).
    ext_dir = build_dir / "extracted"
    print("== step 1/4: extracting official t18 ==")
    r = subprocess.run([sys.executable, str(HERE.parent / "extract_411_official.py"),
                        "--dll", args.dll, "--out-dir", str(ext_dir),
                        "--manifest", args.manifest])
    if r.returncode != 0:
        sys.exit(2)
    t18 = (ext_dir / "t18.bin").read_bytes()

    # 2. Compile our kernels.
    dxc = args.dxc or shutil.which("dxc")
    if not dxc:
        print("dxc not found (pass --dxc).")
        sys.exit(2)
    print("== step 2/4: compiling reimplemented kernels ==")
    dxbc_dir = build_dir / "dxbc"
    dxbc_dir.mkdir(parents=True, exist_ok=True)
    # Per-kernel compile spec (from the validation evidence: pre_rev_411.json
    # defines + candidate compiler strings, ae_ours.hlsl rebuild comment).
    # PRE/POST/AE need -enable-16bit-types; PRE needs the FFX_MLSR_* defines
    # (evidence-pinned Quality permutation) + include dirs for the staged
    # headers and the SDK ml2code_runtime; AE needs the SDK gpu includes.
    ffx_sdk = Path(args.ffx_sdk_root) if args.ffx_sdk_root else None
    PRE_DEFINES = ["-DFFX_MLSR_AUTOEXPOSURE_ENABLED=1", "-DFFX_MLSR_COLORSPACE=0",
                   "-DFFX_MLSR_DEPTH_INVERTED=1", "-DFFX_MLSR_JITTERED_MOTION_VECTORS=0",
                   "-DFFX_MLSR_LOW_RES_MV=1", "-DFFX_MLSR_RESOLUTION=0"]
    PRE_ENTRY = "fsr4_model_v07_fp8_no_scale_prepass"
    POST_ENTRY = "fsr4_model_v07_fp8_no_scale_postpass"
    REIMPL_DIR = PUBLIC_ROOT / "bench/shaders/reimpl411"

    def compile_spec(stem, src):
        # 2160/4320 PRE/POST share the Quality include set (flat headers in
        # reimpl411/); their per-class geometry comes from FFX_MLSR_RESOLUTION.
        if stem.startswith("pre_rev_411"):
            cls = "2160" if stem.endswith("_2160") else "4320" if stem.endswith("_4320") else "1080"
            res = {"1080": "0", "2160": "1", "4320": "2"}[cls]
            defines = [d for d in PRE_DEFINES if not d.startswith("-DFFX_MLSR_RESOLUTION=")]
            defines.append(f"-DFFX_MLSR_RESOLUTION={res}")
            inc = ["-I", str(REIMPL_DIR), "-I", str(src.parent)]
            if ffx_sdk:
                inc += ["-I", str(Path(ffx_sdk) / "Kits/FidelityFX/upscalers/fsr4/dx12")]
            return (["-T", "cs_6_6", "-E", PRE_ENTRY, "-enable-16bit-types",
                     "-HV", "2021", "-O3"] + defines + inc)
        if stem.startswith("post_rev_411"):
            return (["-T", "cs_6_6", "-E", POST_ENTRY, "-enable-16bit-types",
                     "-HV", "2021", "-O3", "-I", str(REIMPL_DIR), "-I", str(src.parent)])
        if stem.startswith("pass"):
            return ["-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3"]
        return ["-T", "cs_6_6", "-E", stem, "-HV", "2021", "-O3"]

    compiled = {}  # pix_pass -> bytes
    for p in passes:
        if p["classification"] != "EXACT_411" or not p.get("kernel"):
            continue
        if "AUTOEXPOSURE" in p["pix_pass"]:
            continue  # AE compiled separately below (cs_6_4 + SDK includes)
        src = PUBLIC_ROOT / p["kernel"]
        if not src.is_file():
            print(f"missing kernel source {src} (fail-closed)")
            sys.exit(2)
        stem = src.stem
        out = dxbc_dir / f"{stem}.dxbc"
        run([dxc, str(src)] + compile_spec(stem, src) + ["-Fo", str(out)])
        compiled[p["pix_pass"]] = out.read_bytes()
        print(f"  {p['pix_pass']}: {src.name} ({len(compiled[p['pix_pass']])} B)")
    ae_out = dxbc_dir / "ae.dxbc"
    ae_inc = []
    if ffx_sdk:
        ae_inc = ["-I", str(Path(ffx_sdk) / "Kits/FidelityFX/api/internal/gpu"),
                  "-I", str(Path(ffx_sdk) / "Kits/FidelityFX/upscalers/fsr4/include/gpu")]
    run([dxc, str(AE_HLSL), "-T", "cs_6_4", "-E", "main", "-HV", "2021", "-O3",
         "-DFFX_GPU=1", "-DFFX_HLSL=1"] + ae_inc + ["-Fo", str(ae_out)])
    ae_dxbc = ae_out.read_bytes()
    print(f"  AE: ae_ours.hlsl ({len(ae_dxbc)} B)")
    compiled["FFX_FSR4_SPD_AUTOEXPOSURE_PASS"] = ae_dxbc

    # 3. Codegen.
    print("== step 3/4: emitting generated sources ==")
    blobs, table_rows = [], []
    for p in passes:
        pix, sym = p["pix_pass"], sym_for(p["pix_pass"])
        if pix in compiled:
            data, note = compiled[pix], " (our kernel, compiled above)"
        elif p.get("container"):
            data = (ext_dir / f"{p['container']}.dxbc").read_bytes()
            note = " (AMD container, extracted)"
            if hashlib.sha256(data).hexdigest() != p["container"]:
                print(f"hash mismatch on extracted {pix} (fail-closed)")
                sys.exit(2)
        else:
            data, note = b"\x00", " (PLACEHOLDER blob - fail-closed gate blocks this pass)"
        sha = hashlib.sha256(data).hexdigest()
        blobs.append(f"// {pix}: {p['role']}{note}")
        blobs.append(f'extern "C" const unsigned char {sym}[] = {{')
        for i in range(0, len(data), 16):
            blobs.append("    " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",")
        blobs.append("};")
        blobs.append(f'extern "C" const unsigned int fsr411_size_{sym} = {len(data)};')
        kpath = f'"{p["kernel"]}"' if p.get("kernel") else "0"
        blobs.append(f'extern "C" const char* kernel_{sym} = {kpath};')
        blobs.append("")
        d = p["dispatch"] or [0, 0, 0]
        table_rows.append(
            f'    {{ "{pix}", "{p["role"]}", {CLASS_ENUM[p["classification"]]}, '
            f'{ROOT_ENUM[p["root"]] if p.get("root") else "FSR411_ROOT_EPI"}, '
            f'{{{d[0]}u, {d[1]}u, {d[2]}u}}, {sym}, fsr411_size_{sym}, '
            f'"{sha}", {"kernel_" + sym if p.get("kernel") else "0"} }},')

    (gen / "shader_blobs.cpp").write_text(
        "// GENERATED by bench/tools/build_411_dll.py - do not edit.\n"
        "// EXACT_411 entries embed our compiled kernels; all other containers\n"
        "// are carved from the user's official DLL at build time (see receipt).\n"
        '#include "shader_blobs.h"\n\n' + "\n".join(blobs) +
        f"\nconst unsigned int fsr411_blob_count = {len(passes)};\n", encoding="utf8")
    hdr = ["// GENERATED by bench/tools/build_411_dll.py - do not edit.",
           "#pragma once", '#include <stdint.h>', "",
           '#ifdef __cplusplus', 'extern "C" {', "#endif"]
    for p in passes:
        sym = sym_for(p["pix_pass"])
        hdr += [f'extern const unsigned char {sym}[];',
                f'extern const unsigned int fsr411_size_{sym};',
                f'extern const char* kernel_{sym};']
    hdr += ["#ifdef __cplusplus", "}", "#endif",
            "extern const unsigned int fsr411_blob_count;"]
    (gen / "shader_blobs.h").write_text("\n".join(hdr) + "\n", encoding="utf8")

    (gen / "pass_table.h").write_text(
        "// GENERATED by bench/tools/build_411_dll.py - do not edit.\n"
        "// dxbc_sha256 pins the EMBEDDED blob (verifiable in the receipt),\n"
        "// unlike the research manifest pins which identify AMD containers.\n"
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
        "\n".join(table_rows) + "\n};\n" +
        f"const int fsr411_pass_count = {len(passes)};\n#endif\n", encoding="utf8")

    cbv = ["// GENERATED by bench/tools/build_411_dll.py - do not edit.",
           "// Zero-filled PRE/POST templates: every byte the shaders read is",
           "// patched per-frame by Provider::PatchFrameCbvs; the rest is zero",
           "// in the measured exports and unread. Tensor slice is synthesized",
           "// from the pinned working class (see script header)."]
    emit_c_array("kPreCbv1", bytes(PRE_CBV_SIZE),
                 "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizePreCbv1 = 35584u;")
    emit_c_array("kPostCbv1", bytes(POST_CBV_SIZE),
                 "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizePostCbv1 = 24576u;")
    emit_c_array("kTensorSlice", tensor_slice_bytes(),
                 "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizeTensorSlice = 272u;")
    (gen / "cbv_blobs.inc").write_text("\n".join(cbv) + "\n", encoding="utf8")

    t18_lines = ["// GENERATED by bench/tools/build_411_dll.py - do not edit.",
                 f"// t18 initializer ({len(t18)} B), carved from the user's official",
                 "// DLL and SHA-256 verified against the pinned model hash."]
    emit_c_array("kT18", t18, "static const unsigned char", t18_lines)
    t18_lines.append("static const size_t kSizeT18 = sizeof(kT18);")
    (gen / "t18_blob.inc").write_text("\n".join(t18_lines) + "\n", encoding="utf8")

    ae_lines = ["// GENERATED by bench/tools/build_411_dll.py - do not edit.",
                "// Proven autoexposure kernel, compiled from",
                "// bench/shaders/candidates/ae_411_ours/ae_ours.hlsl (proven work)."]
    emit_c_array("kAeDxbc", ae_dxbc, "static const unsigned char", ae_lines)
    ae_lines.append(f"static const unsigned kAeDxbcSize = {len(ae_dxbc)};")
    (gen / "ae_blob.inc").write_text("\n".join(ae_lines) + "\n", encoding="utf8")
    print(f"  gen dir: {gen}")

    if args.codegen_only:
        print("codegen-only: stopping before CMake.")
        return 0

    # 4. CMake build.
    ffx = str(Path(args.ffx_sdk_root).resolve()) if args.ffx_sdk_root else None
    print("== step 4/4: CMake build ==")
    # Force the Visual Studio generator: the FFX provider must link the
    # MSVC runtime (a MinGW/GCC default would smuggle in libgcc/libstdc++
    # dependencies no game machine provides, and mishandles the .def).
    cfg = ["cmake", "-S", str(PROVIDER_DIR.resolve()), "-B", str(build_dir),
           "-G", "Visual Studio 18 2026", "-A", "x64",
           f"-DFSR411_GEN_DIR={gen}"]
    if ffx:
        cfg.append(f"-DFFX_SDK_ROOT={ffx}")
    run(cfg)
    run(["cmake", "--build", str(build_dir), "--config", "Release",
         "--parallel", "4"])
    cands = sorted(build_dir.rglob("*fidelityfx_upscaler_dx12.dll"))
    if not cands:
        print("built DLL not found under", build_dir)
        sys.exit(2)
    dll = cands[0]
    print(f"DLL: {dll} ({dll.stat().st_size} bytes, "
          f"sha256 {hashlib.sha256(dll.read_bytes()).hexdigest()[:16]}...)")

    if args.smoke:
        smoke = build_dir / "Release/ffx411_smoke.exe"
        if not smoke.is_file():
            smoke = build_dir / "ffx411_smoke.exe"
        run([str(smoke), str(dll)], cwd=str(smoke.parent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
