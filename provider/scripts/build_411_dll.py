#!/usr/bin/env python3
"""Build the FFX-compatible 4.1.1 INT8 provider DLL from public sources plus
an official AMD provider DLL you supply yourself.

Pipeline (no AMD bytes vendored; everything proprietary is derived locally):
  1. extract_411_official.py carves the t18 initializer out of your
     official DLL, hash-verified against the pinned model hash.
  2. dxc compiles every kernel of the three public lanes (Quality 1080,
     2160, 4320) from the FULL_K-parameterized sources in reimpl411/, the
     Ultra Performance kernels from reimpl411_up/, the autoexposure kernel
     (candidates/ae_411_ours/ae_ours.hlsl), and the five RCAS variants from
     the SDK's rcas.hlsl (MIT) via cas_sharpen.hlsl. FULL_K=1/2/4 selects the
     1080/2160/4320 class.
     Each kernel's flags and output hash come from provider/shaders/kernel_pins.json:
     the pin is the exact DXBC this repo's toolchain produces for the code
     that was proven byte-exact. The build refuses any compile error and any
     kernel whose bytes differ from its pin (a different dxc version can
     change the generated code; see the pin file's "toolchain").
  3. Codegen emits into --gen-dir (default: <build>/gen):
       shader_blobs.cpp/.h   every kernel blob (AE shared across lanes)
       pass_table.h          fsr411_pass_table{,_2160,_4320} + counts
       cas_variants.h/.cpp   RCAS blobs + exposure SRV per variant
      prepost_colorspace_blobs.h/.cpp  cs1/2/3 PRE/POST/UP-1080 siblings + lookup
       cas_blob.inc          the LINEAR no-AE RCAS blob (kCasDxbc)
       cbv_blobs.inc         zero-filled PRE/POST templates + synthesized
                             tensor slices (1080/2160/4320 classes)
       t18_blob.inc, ae_blob.inc
  4. CMake builds the DLL (output name must stay
     amd_fidelityfx_upscaler_dx12.dll: game backends locate the provider by
     filename) plus the CPU-only smoke test. The DLL is local-only
     (*.dll is gitignored); never commit it.

DRS (FSR411_WITH_DRS) IS built: its pass tables alias the common kernels with
DRS geometry, and its t18 is the same carved Quality initializer.
Colour variants (FSR411_WITH_COLOR_VARIANTS) ARE built: cs1/2/3 siblings of the
PRE and POST LINEAR kernels (quality/2160/4320) and of the UP POST kernels
(1080/2160/4320), compiled from the same public HLSL with only
FFX_MLSR_COLORSPACE changed, and checked against kernel_pins.json
"color_variants".
Ultra Performance (FSR411_WITH_UP) IS built: its 9 specialised kernels per
family are compiled from the staged UP HLSL into the build dir.

Constant-buffer synthesis (why no capture bytes are needed):
  - PRE/POST b1: every byte the shaders read is written per-frame by
    Provider::PatchFrameCbvs; all remaining bytes are zero and unread.
  - Tensor b0 (272 B, 17 slots of (w,h,0,0)): the slot->pyramid-level layout
    is measured geometry; values scale with the class (working 960x540 x k,
    upscale 1920x1080 x k, k = 1 / 2 / 4 for 1080 / 2160 / 4320).

Usage:
    python provider/scripts/build_411_dll.py --dll <official dll> --ffx-sdk-root <SDK checkout> [--build-dir provider/host/build] [--smoke]
"""
import argparse
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parents[2]
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import dxc_cache
import build_412_lite_dll as vk_lite

PROVIDER_DIR = PUBLIC_ROOT / "provider/host"
SHADERS = PUBLIC_ROOT / "provider/shaders"
SHADER_SHIM_DIR = SHADERS / "sdk_shim"
MINGW_TOOLCHAIN = PUBLIC_ROOT / "cmake/mingw-w64-x86_64.cmake"
DEFAULT_MANIFEST = SHADERS / "reimpl411/manifest_411_quality_p4.json"
AE_HLSL = PUBLIC_ROOT / "provider/shaders/candidates/ae_411_ours/ae_ours.hlsl"
CAS_HLSL = PROVIDER_DIR / "cas_sharpen.hlsl"

# (manifest, symbol suffix, FULL_K). Quality keeps the unsuffixed names the host uses.
LANES = [
    (DEFAULT_MANIFEST, "", 1),
    (SHADERS / "reimpl411/manifest_411_2160.json", "_2160", 2),
    (SHADERS / "reimpl411/manifest_411_4320.json", "_4320", 4),
]
LANE_TAG = {1: "", 2: "@2160", 4: "@4320"}
LANE_RES = {1: 0, 2: 1, 4: 2}
ENTRY_SUFFIX = {1: "", 2: "_2160", 4: "_4320"}
AE_SYM = "shaders_ffx_fsr4_spd_autoexposure_pass"
# Ultra Performance. Only the 9 specialised passes per family are compiled from
# the staged homegrown HLSL; every other row reuses the common payload of the
# lane it names. UP_TABLES rows are (ffx pass number, or None for AE; dispatch
# x; dispatch y); dispatch z is 1.
UP_SPECIALISED = (2, 4, 6, 8, 10, 20, 22, 24, 26)
UP_FAMILIES = {  # family suffix -> (staged dir, HLSL file prefix, FULL_K)
    "": ("reimpl411_up", "up_pass", 1),
    "_2160": ("reimpl411_up", "up_pass", 2),
    "_4320": ("reimpl411_up", "up_pass", 4),
}
# (pass_table suffix, lane suffix, UP family suffix, grid)
UP_TABLES = [
    ("_up", "", "", [
        (None, 10, 6), (0, 120, 66), (1, 94, 1), (3, 94, 1), (5, 94, 1), (7, 47, 1),
        (9, 47, 1), (11, 47, 1), (13, 24, 1), (15, 24, 1), (17, 24, 1), (19, 47, 1),
        (21, 47, 1), (23, 94, 1), (25, 94, 1), (2, 15, 528), (4, 15, 528), (6, 8, 264),
        (8, 8, 264), (10, 8, 264), (12, 4, 132), (14, 4, 132), (16, 4, 132), (18, 4, 132),
        (20, 8, 264), (22, 8, 264), (24, 15, 528), (26, 60, 33)]),
    ("_up_1080", "", "", [
        (None, 10, 6), (0, 120, 68), (1, 94, 1), (3, 94, 1), (5, 94, 1), (7, 47, 1),
        (9, 47, 1), (11, 47, 1), (13, 24, 1), (15, 24, 1), (17, 24, 1), (19, 47, 1),
        (21, 47, 1), (23, 94, 1), (25, 94, 1), (2, 15, 540), (4, 15, 540), (6, 8, 270),
        (8, 8, 270), (10, 8, 270), (12, 4, 135), (14, 4, 135), (16, 4, 135), (18, 4, 135),
        (20, 8, 270), (22, 8, 270), (24, 15, 540), (26, 60, 34)]),
    ("_up_2160", "_2160", "_2160", [
        (0, 160, 90), (1, 216, 1), (2, 20, 720), (3, 216, 1), (4, 20, 720), (5, 216, 1),
        (6, 10, 360), (7, 108, 1), (8, 10, 360), (9, 108, 1), (10, 10, 360), (11, 108, 1),
        (12, 5, 180), (13, 55, 1), (14, 5, 180), (15, 55, 1), (16, 5, 180), (17, 55, 1),
        (18, 5, 180), (19, 108, 1), (20, 10, 360), (21, 108, 1), (22, 10, 360), (23, 216, 1),
        (24, 20, 720), (25, 216, 1), (26, 80, 45)]),
    ("_up_2160_4k", "_2160", "_2160", [
        (0, 240, 135), (1, 188, 1), (2, 30, 1080), (3, 188, 1), (4, 30, 1080), (5, 188, 1),
        (6, 15, 540), (7, 94, 1), (8, 15, 540), (9, 94, 1), (10, 15, 540), (11, 94, 1),
        (12, 8, 270), (13, 47, 1), (14, 8, 270), (15, 47, 1), (16, 8, 270), (17, 47, 1),
        (18, 8, 270), (19, 94, 1), (20, 15, 540), (21, 94, 1), (22, 15, 540), (23, 188, 1),
        (24, 30, 1080), (25, 188, 1), (26, 120, 68)]),
    ("_up_4320", "_4320", "_4320", [
        (0, 480, 270), (1, 376, 1), (2, 60, 2160), (3, 376, 1), (4, 60, 2160), (5, 376, 1),
        (6, 30, 1080), (7, 188, 1), (8, 30, 1080), (9, 188, 1), (10, 30, 1080), (11, 188, 1),
        (12, 15, 540), (13, 94, 1), (14, 15, 540), (15, 94, 1), (16, 15, 540), (17, 94, 1),
        (18, 15, 540), (19, 188, 1), (20, 30, 1080), (21, 188, 1), (22, 30, 1080), (23, 376, 1),
        (24, 60, 2160), (25, 376, 1), (26, 240, 135)]),
]

# DRS tables (fsr411_pass_table_drs{,_2160,_4320}). Rows alias the quality / 2160 / 4320
# common payloads (fam None = no UP kernel), so no DRS kernels are emitted. The DRS
# initializer is the same carved t18 bytes (sha a54e552f, Quality-identical); see
# t18_drs_blob.inc. Grids are taken from private bench/provider411/pass_table.h.
DRS_TABLES = [
    ("_drs", "", None, [
        (None, 20, 12), (0, 120, 68), (1, 94, 1), (3, 94, 1), (5, 94, 1), (7, 47, 1),
        (9, 47, 1), (11, 47, 1), (13, 24, 1), (15, 24, 1), (17, 24, 1), (19, 47, 1),
        (21, 47, 1), (23, 94, 1), (25, 94, 1), (2, 15, 540), (4, 15, 540), (6, 8, 270),
        (8, 8, 270), (10, 8, 270), (12, 4, 135), (14, 8, 270), (16, 8, 270), (18, 4, 135),
        (20, 8, 270), (22, 8, 270), (24, 15, 540), (26, 60, 34)]),
    ("_drs_2160", "_2160", None, [
        (0, 240, 135), (1, 188, 1), (2, 30, 1080), (3, 188, 1), (4, 30, 1080), (5, 188, 1),
        (6, 15, 540), (7, 94, 1), (8, 15, 540), (9, 94, 1), (10, 15, 540), (11, 94, 1),
        (12, 8, 270), (13, 47, 1), (14, 8, 270), (15, 47, 1), (16, 8, 270), (17, 47, 1),
        (18, 8, 270), (19, 94, 1), (20, 15, 540), (21, 94, 1), (22, 15, 540), (23, 188, 1),
        (24, 30, 1080), (25, 188, 1), (26, 120, 68)]),
    ("_drs_4320", "_4320", None, [
        (0, 480, 270), (1, 376, 1), (2, 60, 2160), (3, 376, 1), (4, 60, 2160), (5, 376, 1),
        (6, 30, 1080), (7, 188, 1), (8, 30, 1080), (9, 188, 1), (10, 30, 1080), (11, 188, 1),
        (12, 15, 540), (13, 94, 1), (14, 15, 540), (15, 94, 1), (16, 15, 540), (17, 94, 1),
        (18, 15, 540), (19, 188, 1), (20, 30, 1080), (21, 188, 1), (22, 30, 1080), (23, 376, 1),
        (24, 60, 2160), (25, 376, 1), (26, 240, 135)]),
]

# (name, FFX_MLSR_COLORSPACE, FFX_MLSR_AUTOEXPOSURE_ENABLED)
CAS_VARIANTS = [("ae0", 0, 0), ("ae1", 0, 1), ("cs1", 1, 0), ("cs2", 2, 0), ("cs3", 3, 0)]

# Colour variants (FFX_MLSR_COLORSPACE 1 NON_LINEAR, 2 SRGB, 3 PQ). Each row is
# (stem, lane suffix, stage, LINEAR base symbol). Flags are the pinned set from
# the private colorspace_variant_build_v1 manifest; see color_spec().
COLOR_CS = (1, 2, 3)
COLOR_CS_NAMES = {1: "NON_LINEAR", 2: "SRGB", 3: "PQ"}
EXPOSURE_NAMES = ("r_auto_exposure_texture", "r_input_exposure")
PREPOST_NO_SRV = 0xFFFFFFFF
COLOR_FAMILIES = [
    ("pre_quality", "", "pre", "shaders_ffx_fsr4_pass_0"),
    ("pre_2160", "_2160", "pre", "shaders_ffx_fsr4_pass_0_2160"),
    ("pre_4320", "_4320", "pre", "shaders_ffx_fsr4_pass_0_4320"),
    ("post_quality", "", "post", "shaders_ffx_fsr4_pass_26"),
    ("post_2160", "_2160", "post", "shaders_ffx_fsr4_pass_26_2160"),
    ("post_4320", "_4320", "post", "shaders_ffx_fsr4_pass_26_4320"),
    ("up_post_1080", "", "up", "shaders_up_ffx_fsr4_pass_26"),
    ("up_post_2160", "_2160", "up", "shaders_up_2160_ffx_fsr4_pass_26"),
    ("up_post_4320", "_4320", "up", "shaders_up_4320_ffx_fsr4_pass_26"),
]

PRE_CBV_SIZE = 35584
POST_CBV_SIZE = 24576
TENSOR_SLOTS = 17

# Pinned working class at 1080 (k = 1); 2160 / 4320 scale both dims by k.
WORK_W, WORK_H = 960, 540
UP_W, UP_H = 1920, 1080
# Measured slot->pyramid-level layout: W=working, U=upscale, H=half, Q=quarter.
_SLOT_LEVELS = ["W", "U", "W", "W", "H", "H", "H", "Q", "Q", "Q",
                "H", "H", "W", "W", "U", "U", "U"]

ROOT_ENUM = {
    "pre (26176)": "FSR411_ROOT_PRE",
    "epi (26033)": "FSR411_ROOT_EPI",
    "compute (26039)": "FSR411_ROOT_COMPUTE",
    "nocbv (26044)": "FSR411_ROOT_NOCBV",
    "post (26065)": "FSR411_ROOT_POST",
}
# RCAS exposure registers the host binds: FSR4UPSCALER_AutoExposure (AE sibling)
# and the no-AE sibling's own r_input_exposure. Checked against the containers.
SDK_EXPOSURE_SRV = 17
NO_AE_EXPOSURE_SRV = 6
CLASS_ENUM = {
    "UNVALIDATED_411": "FSR411_CLASS_UNVALIDATED",
    "EXACT_411_REPLAY": "FSR411_CLASS_EXACT_REPLAY",
    "EXACT_411": "FSR411_CLASS_EXACT_411",
}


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


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"FAILED: {' '.join(str(c) for c in cmd)}\n{r.stderr[-3000:]}")
        sys.exit(2)
    return r


def cmake_generator_args(generator: str | None, mingw: bool = False) -> list[str]:
    """Return CMake generator/architecture flags.

    Visual Studio generators are multi-config and need -A x64; Ninja,
    Unix Makefiles and MinGW Makefiles are single-config and must never get
    -A x64.
    """
    if mingw:
        gen = generator or ("Ninja" if shutil.which("ninja") else "Unix Makefiles")
        return ["-G", gen]
    if generator:
        args = ["-G", generator]
        if "Visual Studio" in generator:
            args += ["-A", "x64"]
        return args
    if os.name == "nt":
        return ["-A", "x64"]
    return []


def is_multi_config_generator(generator: str | None, mingw: bool) -> bool:
    if mingw:
        return False
    if generator:
        return "Visual Studio" in generator or "Xcode" in generator
    return os.name == "nt"


def runner_prefix(args) -> list[str]:
    """Command prefix for running Windows test .exe files on a non-Windows host."""
    if args.runner:
        return shlex.split(args.runner)
    if os.name != "nt":
        wine = shutil.which("wine") or shutil.which("wine64")
        if wine:
            return [wine]
    return []


PINS_PATH = SHADERS / "kernel_pins.json"
PINS = json.loads(PINS_PATH.read_text(encoding="utf8"))


def pin_for(src, k=1):
    rel = Path(src).resolve().relative_to(PUBLIC_ROOT).as_posix()
    key = rel + LANE_TAG[k]
    pin = PINS["kernels"].get(key)
    if pin is None:
        print(f"{key} has no entry in {PINS_PATH.name} (fail-closed)")
        sys.exit(2)
    return pin


def pinned_flags(src, k=1):
    return ["-enable-16bit-types"] if pin_for(src, k)["enable_16bit_types"] else []


def check_pin(src, out, k=1):
    """Refuse a kernel whose compiled bytes differ from the proven pin."""
    pin = pin_for(src, k)
    got = hashlib.sha256(Path(out).read_bytes()).hexdigest()
    if got != pin["dxbc_sha256"]:
        print(f"{Path(src).name}{LANE_TAG[k]}: compiled DXBC {got[:16]}... != pinned {pin['dxbc_sha256'][:16]}...\n"
              f"  The pins were produced with: {PINS['toolchain']}\n"
              f"  A different dxc can change the generated code, so this kernel is not the one\n"
              f"  that was proven exact. Use the pinned dxc (--dxc) and rebuild (fail-closed).")
        sys.exit(2)



VEGA_CANDIDATES = SHADERS / "vega8_candidates"


def resolve_vega_src(src, vega_mode):
    """When --vega-fix or --vega-fp16 is active, substitute the instrumented
    Vega-safe HLSL from provider/shaders/vega8_candidates/<subdir>/<name> if it exists."""
    if not vega_mode:
        return src
    try:
        rel = Path(src).resolve().relative_to(SHADERS.resolve())
        cand = VEGA_CANDIDATES / rel
        if cand.is_file():
            return cand
    except ValueError:
        pass
    cand_flat = VEGA_CANDIDATES / Path(src).name
    return cand_flat if cand_flat.is_file() else src


def vega_extra_flags(vega_mode):
    if vega_mode == "dyn":
        return ["-DFSR4_VEGA_DOT4_DYN=1", "-I", str(SHADERS)]
    if vega_mode == "fp16":
        return ["-DFSR4_VEGA_FP16_DOT4=1", "-enable-16bit-types", "-I", str(SHADERS)]
    return []


def verify_vega_dxil(dxc, dxbc_path):
    """Audit compiled DXBC via vega_dot4_dyn_dxil.py --verify (fail-closed)."""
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


def compile_spec(stem, src, ffx_sdk, k=1):
    """Per-kernel dxc arguments (pre_rev_411 defines = evidence-pinned Quality
    permutation; FULL_K + FFX_MLSR_RESOLUTION select the 1080/2160/4320 geometry)."""
    REIMPL_DIR = SHADERS / "reimpl411"
    PRE_DEFINES = ["-DFFX_MLSR_AUTOEXPOSURE_ENABLED=1", "-DFFX_MLSR_COLORSPACE=0",
                   "-DFFX_MLSR_DEPTH_INVERTED=1", "-DFFX_MLSR_JITTERED_MOTION_VECTORS=0",
                   "-DFFX_MLSR_LOW_RES_MV=1"]
    full_k = f"-DFULL_K={k}"
    if stem.startswith("pre_rev_411"):
        res = str(LANE_RES[k])
        inc = ["-I", str(REIMPL_DIR), "-I", str(src.parent)]
        if ffx_sdk and (ffx_sdk / "Kits/FidelityFX/upscalers/fsr4/dx12").is_dir():
            inc += ["-I", str(ffx_sdk / "Kits/FidelityFX/upscalers/fsr4/dx12")]
        inc += ["-I", str(SHADER_SHIM_DIR)]
        return (["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_prepass",
                 "-HV", "2021", "-O3", full_k, f"-DFFX_MLSR_RESOLUTION={res}"]
                + pinned_flags(src, k) + PRE_DEFINES + inc)
    if stem.startswith("post_rev_411"):
        return (["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_postpass",
                 "-HV", "2021", "-O3", full_k, "-I", str(REIMPL_DIR), "-I", str(src.parent),
                 "-I", str(SHADER_SHIM_DIR)]
                + pinned_flags(src, k))
    if stem.startswith("pass"):
        return (["-T", "cs_6_6", "-E", "main", "-HV", "2021", "-O3", full_k,
                 "-I", str(REIMPL_DIR)] + pinned_flags(src, k))
    entry = stem + ENTRY_SUFFIX[k]
    return (["-T", "cs_6_6", "-E", entry, "-HV", "2021", "-O3", full_k,
             "-I", str(REIMPL_DIR)] + pinned_flags(src, k))


def up_entry(n, fam):
    """Entry point of the UP kernel for ffx pass n: logical pass n//2 (the
    HLSL names it reimpl_pass{n//2}_up<fam>); pass 26 is the POST kernel."""
    if n == 26:
        return "fsr4_model_v07_fp8_no_scale_postpass_up" + fam
    return f"reimpl_pass{n // 2}_up{fam}"


def load_passes(manifest_path):
    passes = json.loads(Path(manifest_path).read_text())["passes"]
    for p in passes:
        if p["classification"] != "EXACT_411" or not p.get("kernel"):
            print(f"{manifest_path}: {p['pix_pass']} has no public kernel (fail-closed)")
            sys.exit(2)
    return passes


def exposure_srv(dxc, dxbc_path):
    """Exposure SRV register the RCAS container declares (t17 AE, t6 no-AE).
    Returns None when the container reads no exposure texture (colour
    variants): the host then has no exposure SRV to bind (FSR411_NO_SRV)."""
    txt = run([dxc, "-dumpbin", str(dxbc_path)]).stdout
    for line in txt.splitlines():
        if "r_auto_exposure_texture" in line or "r_input_exposure" in line:
            m = re.search(r"\bt(\d+)\s+\d+\s*$", line)
            if m:
                return int(m.group(1))
    return None


def color_spec(stage, k, cs, src, ffx_sdk):
    """dxc arguments for one colour variant: the pinned private command with only
    the colorspace define varied. k: 1/2/4 = 1080/2160/4320 geometry."""
    res = LANE_RES[k]
    full_k = f"-DFULL_K={k}"
    if stage == "pre":
        inc = ["-I", str(SHADERS / "reimpl411"), "-I", str(src.parent)]
        if (ffx_sdk / "Kits/FidelityFX/upscalers/fsr4/dx12").is_dir():
            inc += ["-I", str(ffx_sdk / "Kits/FidelityFX/upscalers/fsr4/dx12")]
        inc += ["-I", str(SHADER_SHIM_DIR)]
        return (["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_prepass", "-O3",
                 "-HV", "2021", "-enable-16bit-types", "-no-warnings",
                 f"-DFFX_MLSR_COLORSPACE={cs}", "-DFFX_MLSR_AUTOEXPOSURE_ENABLED=1",
                 "-DFFX_MLSR_DEPTH_INVERTED=1", "-DFFX_MLSR_JITTERED_MOTION_VECTORS=0",
                 "-DFFX_MLSR_LOW_RES_MV=1", f"-DFFX_MLSR_RESOLUTION={res}", full_k]
                + inc)
    if stage == "post":
        return (["-T", "cs_6_6", "-E", "fsr4_model_v07_fp8_no_scale_postpass", "-O3",
                 "-HV", "2021", "-enable-16bit-types", "-no-warnings",
                 f"-DFFX_MLSR_COLORSPACE={cs}", "-DFFX_MLSR_AUTOEXPOSURE_ENABLED=1",
                 f"-DFFX_MLSR_RESOLUTION={res}", "-DFFX_DEBUG_VISUALIZE=0", full_k,
                 "-I", str(SHADERS / "reimpl411"), "-I", str(src.parent),
                 "-I", str(SHADER_SHIM_DIR)])
    return (["-T", "cs_6_6", "-E", up_entry(26, ENTRY_SUFFIX[k]), "-O3", "-HV", "2021",
             "-enable-16bit-types", "-no-warnings", f"-DFFX_MLSR_COLORSPACE={cs}", full_k,
             "-I", str(SHADERS / "reimpl411"), "-I", str(src.parent),
             "-I", str(SHADER_SHIM_DIR)])


def check_color_pin(stem, cs, out):
    """Colour variants are pinned like kernels (they are not byte-exact to AMD;
    the pin guards that the build reproduces the variant that was live-tested)."""
    pin = PINS["color_variants"].get(f"{stem}_cs{cs}")
    got = hashlib.sha256(Path(out).read_bytes()).hexdigest()
    if pin is None or got != pin["dxbc_sha256"]:
        print(f"colour {stem} cs{cs}: compiled {got[:16]}... does not match its pin "
              f"(toolchain {PINS['toolchain']}) (fail-closed)")
        sys.exit(2)


def declares_exposure(dxc, dxbc_path):
    txt = run([dxc, "-dumpbin", str(dxbc_path)]).stdout
    return any(name in txt for name in EXPOSURE_NAMES)


def discover_targets() -> dict[str, dict]:
    """Discover plugin GPU targets from provider/shaders/targets/*/target.json.

    Only targets whose "pipeline" is "full" or "both" apply here; a missing
    "pipeline" defaults to "lite" so existing Lite-only targets stay untouched.
    Overrides map FFX pass names (optionally prefixed "UP:") to a relative HLSL
    path, or to a per-class dict {"1080": ..., "2160": ..., "4320": ...}.
    """
    targets: dict[str, dict] = {}
    targets_root = SHADERS / "targets"
    if not targets_root.is_dir():
        return targets
    for cfg_path in sorted(targets_root.glob("*/target.json")):
        data = json.loads(cfg_path.read_text(encoding="utf8").rstrip("\x00"))
        if data.get("pipeline", "lite") not in ("full", "both"):
            continue
        tdir = cfg_path.parent
        overrides: dict[tuple[bool, str, int], str] = {}
        for key, val in data.get("overrides", {}).items():
            up = key.startswith("UP:") or key.startswith("up:")
            pix = key.split(":", 1)[1] if up else key
            if isinstance(val, str):
                per_k = {1: val, 2: val, 4: val}
            else:
                per_k = {}
                for kname, rel in val.items():
                    k = {"1080": 1, "2160": 2, "4320": 4,
                         "1": 1, "2": 2, "4": 4}.get(str(kname))
                    if k is None:
                        raise ValueError(f"target {data.get('name')}: bad resolution key {kname!r}")
                    per_k[k] = rel
            for k, rel in per_k.items():
                p = (tdir / rel).resolve()
                if not p.is_file():
                    raise FileNotFoundError(f"target {data.get('name')} missing override shader: {p}")
                overrides[(up, pix, k)] = p.relative_to(PUBLIC_ROOT).as_posix()
        spec = dict(data)
        spec["dir"] = tdir
        spec["overrides"] = overrides
        targets[data["name"]] = spec
        for alias in data.get("aliases", []):
            targets[alias] = spec
    return targets


def main():
    plugin_targets = discover_targets()
    builtin_targets = ("generic",)
    all_target_names = list(builtin_targets) + [
        name for name in sorted(plugin_targets) if name not in builtin_targets
    ]
    ap = argparse.ArgumentParser(description="Build the 4.1.1 provider DLL from public sources + official DLL.")
    ap.add_argument("--dll", default=None, help="your official amd_fidelityfx_upscaler_dx12.dll")
    ap.add_argument("--ffx-sdk-root", default=None, help="FidelityFX-SDK checkout (or $FFX_SDK_ROOT); required for RCAS")
    ap.add_argument("--dxc", default=None, help="dxc path (default: PATH lookup)")
    ap.add_argument("--cmake", default=None, help="cmake path (default: PATH lookup)")
    ap.add_argument("--generator", default=None, help="optional CMake generator (default: auto-detect Visual Studio x64 or use Ninja/Makefiles with --mingw)")
    ap.add_argument("--toolchain", default=None, help="Path to a CMake toolchain file (e.g. cmake/mingw-w64-x86_64.cmake)")
    ap.add_argument("--mingw", action="store_true", help="Cross-compile with MinGW-w64 (uses cmake/mingw-w64-x86_64.cmake and a single-config generator)")
    ap.add_argument("--runner", default=None, help="Command prefix used to run Windows binaries under --smoke (e.g. wine or \"proton run\")")
    ap.add_argument("--build-dir", default=str(PROVIDER_DIR / "build"))
    ap.add_argument("--gen-dir", default=None, help="codegen output (default: <build>/gen)")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--codegen-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="run the CPU-only smoke test on the built DLL")
    ap.add_argument("--backend", choices=["dx12", "vk", "both"], default="dx12",
                    help="Graphics backend to compile/build: dx12 (default), vk, or both")
    ap.add_argument("--vk-build-dir", default=None,
                    help="Vulkan CMake build dir (default: <build-dir>/vk with --backend both, else <build-dir>)")
    ap.add_argument("--vk-gen-dir", default=None,
                    help="Vulkan codegen output dir (default: <vk-build-dir>/gen)")
    ap.add_argument("--vk-smoke", action="store_true", help="run ffx_vk_smoke.exe on the built Vulkan DLL")
    ap.add_argument("--vk-oracle", action="store_true", help="run ffx_vk_oracle.exe on the built Vulkan DLL")
    ap.add_argument("--full-412", action="store_true",
                    help="stamp the Full provider as 4.1.2 (FSR411_FULL_412=ON) for the built backend(s)")
    ap.add_argument("--vega-fix", action="store_true",
                    help="build Vega/RDNA1-safe kernels (-DFSR4_VEGA_DOT4_DYN=1, PR #66 workaround; skips stock DXBC pins and runs DXIL safety audit)")
    ap.add_argument("--vega-fp16", action="store_true",
                    help="build Vega 8 2x-rate packed-FP16 dot4 kernels (-DFSR4_VEGA_FP16_DOT4=1 -enable-16bit-types; skips stock DXBC pins and runs DXIL safety audit)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="parallel DXC compile workers")
    ap.add_argument("--no-cache", action="store_true", help="disable content-hash DXBC cache")
    ap.add_argument("--cache-dir", default=str(PUBLIC_ROOT / ".dxbc_cache"), help="content-hash DXBC cache directory")
    ap.add_argument("--target", choices=all_target_names, default="generic",
                    help="Shader/backend target (generic or plugin targets from provider/shaders/targets/*/target.json). Use --list-targets to inspect.")
    ap.add_argument("--list-targets", action="store_true", help="List available builtin and plugin targets and exit")
    args = ap.parse_args()
    if args.list_targets:
        print("Builtin targets: generic")
        seen = set()
        for spec in plugin_targets.values():
            if spec["name"] in seen:
                continue
            seen.add(spec["name"])
            aliases = f" (aliases: {', '.join(spec.get('aliases', []))})" if spec.get("aliases") else ""
            print(f"Plugin target  : {spec['name']}{aliases} — {spec.get('description', '')}")
        return 0
    if not args.dll:
        ap.error("--dll is required unless --list-targets is set")
    if args.vega_fix and args.vega_fp16:
        print('Specify at most one of --vega-fix or --vega-fp16')
        sys.exit(2)
    if args.backend == "dx12" and (args.vk_smoke or args.vk_oracle):
        print("--vk-smoke/--vk-oracle require --backend vk or both")
        sys.exit(2)
    plugin_spec = plugin_targets.get(args.target)
    if plugin_spec and (args.vega_fix or args.vega_fp16):
        print("Cannot combine --target with legacy --vega-fix/--vega-fp16")
        sys.exit(2)
    target_overrides = plugin_spec["overrides"] if plugin_spec else {}

    vega_mode = 'fp16' if args.vega_fp16 else ('dyn' if args.vega_fix else None)
    if vega_mode:
        if args.backend == "vk":
            print(f'== Vega 8 mode enabled: {vega_mode} (stock DXBC pins bypassed; SPIR-V build, DXIL audit skipped) ==')
        else:
            print(f'== Vega 8 mode enabled: {vega_mode} (stock DXBC pins bypassed; DXIL safety audit active) ==')

    build_dir = Path(args.build_dir).resolve()
    gen = Path(args.gen_dir).resolve() if args.gen_dir else build_dir / "gen"
    if args.vk_build_dir:
        vk_build_dir = Path(args.vk_build_dir).resolve()
    elif args.backend == "both":
        vk_build_dir = build_dir / "vk"
    else:
        vk_build_dir = build_dir
    vk_gen = Path(args.vk_gen_dir).resolve() if args.vk_gen_dir else (vk_build_dir / "gen")
    cache_dir = None if args.no_cache else Path(args.cache_dir).resolve()
    ffx_sdk = Path(args.ffx_sdk_root).resolve() if args.ffx_sdk_root else None
    if not ffx_sdk or not (ffx_sdk / "Kits/FidelityFX/api/internal/gpu/ffx_core.h").is_file():
        print("--ffx-sdk-root must point at a FidelityFX-SDK checkout (api/internal/gpu/ffx_core.h missing; fail-closed)")
        sys.exit(2)

    # 1. Extract the official t18 (hash-pinned).
    ext_dir = build_dir / "extracted"
    print("== step 1/4: extracting official t18 ==")
    r = subprocess.run([sys.executable, str(HERE.parent / "extract_411_official.py"),
                        "--dll", args.dll, "--out-dir", str(ext_dir),
                        "--manifest", args.manifest])
    if r.returncode != 0:
        sys.exit(2)
    t18 = (ext_dir / "t18.bin").read_bytes()
    t18_up = (ext_dir / "t18_up.bin").read_bytes()

    dxc = dxc_cache.find_dxc(args.dxc)
    if not dxc:
        print("dxc not found (looked for dxc / dxc.exe on PATH); pass --dxc).")
        sys.exit(2)
    ctx = {
        "args": args,
        "dxc": dxc,
        "cache_dir": cache_dir,
        "ffx_sdk": ffx_sdk,
        "t18": t18,
        "t18_up": t18_up,
        "vega_mode": vega_mode,
        "target_overrides": target_overrides,
        "build_dir": build_dir,
        "gen": gen,
        "vk_build_dir": vk_build_dir,
        "vk_gen": vk_gen,
    }
    return _run_backends(ctx)


def _compile_and_codegen(ctx: dict, backend: str, gen: Path) -> int:
    args = ctx["args"]
    dxc = ctx["dxc"]
    cache_dir = ctx["cache_dir"]
    ffx_sdk = ctx["ffx_sdk"]
    t18 = ctx["t18"]
    t18_up = ctx["t18_up"]
    vega_mode = ctx["vega_mode"]
    target_overrides = ctx["target_overrides"]
    is_vk = backend == "vk"

    def override_for(up: bool, pix: str, k: int):
        return target_overrides.get((up, pix, k))

    # 2. Compile kernels, AE, RCAS, and colour variants in parallel with content-hash cache.
    t_compile0 = time.perf_counter()
    print(f"== step 2/4: compiling kernels (backend={backend}, jobs={args.jobs}, cache={'off' if args.no_cache else 'on'}) ==")
    gen.mkdir(parents=True, exist_ok=True)
    dxbc_dir = (gen / "spv") if is_vk else (ctx["build_dir"] / "dxbc")
    dxbc_dir.mkdir(parents=True, exist_ok=True)

    lanes = [(Path(args.manifest), "", 1)] + LANES[1:]
    jobs = []
    lane_checks = []
    lane_kernel_path = {}
    for mpath, suffix, k in lanes:
        for p in load_passes(mpath):
            if "AUTOEXPOSURE" in p["pix_pass"]:
                continue  # AE is shared by all lanes; compiled below
            canonical = PUBLIC_ROOT / p["kernel"]
            override_rel = override_for(False, p["pix_pass"], k)
            eff_src = PUBLIC_ROOT / override_rel if override_rel else canonical
            src = resolve_vega_src(eff_src, vega_mode)
            if not src.is_file():
                print(f"missing kernel source {src} (fail-closed)")
                sys.exit(2)
            out = dxbc_dir / f"{suffix or '_q'}_{canonical.stem}.dxbc"
            spec = compile_spec(canonical.stem, canonical, ffx_sdk, k)
            if vega_mode and src != eff_src:
                spec = spec + vega_extra_flags(vega_mode)
            key = ("lane", suffix, p["pix_pass"])
            jobs.append(dxc_cache.CompileJob(
                key=key, src=src, args=tuple(spec), out=out,
                verify_vega=bool(vega_mode), label=f"{suffix or 'q'}_{p['pix_pass']}",
            ))
            lane_checks.append((key, suffix, p["pix_pass"], canonical, out, k, override_rel is None))
            lane_kernel_path[(suffix, p["pix_pass"])] = eff_src.relative_to(PUBLIC_ROOT).as_posix()

    # Ultra Performance kernels: specialised passes only, from the staged HLSL.
    up_kernel_path = {}  # (family, n) -> repo-relative HLSL path
    up_checks = []
    for fam, (fam_dir, prefix, k) in UP_FAMILIES.items():
        for n in UP_SPECIALISED:
            canonical = SHADERS / fam_dir / f"{prefix}{n:02d}.hlsl"
            override_rel = override_for(True, f"FFX_FSR4_PASS_{n}", k)
            eff_src = PUBLIC_ROOT / override_rel if override_rel else canonical
            if not eff_src.is_file():
                print(f"missing UP kernel source {eff_src} (fail-closed)")
                sys.exit(2)
            v_up_src = resolve_vega_src(eff_src, vega_mode)
            out = dxbc_dir / f"up{fam or '_q'}_{canonical.stem}.dxbc"
            up_spec = (["-T", "cs_6_6", "-E", up_entry(n, fam), "-HV", "2021", "-O3",
                        "-no-warnings", f"-DFULL_K={k}",
                        "-I", str(SHADERS / "reimpl411"), "-I", str(eff_src.parent)]
                       + pinned_flags(canonical, k))
            if vega_mode and v_up_src != eff_src:
                up_spec = up_spec + vega_extra_flags(vega_mode)
            key = ("up", fam, n)
            jobs.append(dxc_cache.CompileJob(
                key=key, src=v_up_src, args=tuple(up_spec), out=out,
                verify_vega=bool(vega_mode), label=f"up{fam or '_1080'}_pass{n}",
            ))
            up_kernel_path[(fam, n)] = eff_src.relative_to(PUBLIC_ROOT).as_posix()
            up_checks.append((key, fam, n, canonical, out, k, override_rel is None))

    ae_out = dxbc_dir / "ae.dxbc"
    ae_inc = ["-I", str(ffx_sdk / "Kits/FidelityFX/api/internal/gpu")]
    for rel in ("Kits/FidelityFX/upscalers/fsr4/include/gpu",
                "Kits/FidelityFX/upscalers/fsr3/include/gpu"):
        d = ffx_sdk / rel
        if d.is_dir():
            ae_inc += ["-I", str(d)]
    ae_inc += ["-I", str(SHADER_SHIM_DIR)]
    ae_spec = (["-T", "cs_6_4", "-E", "main", "-HV", "2021", "-O3",
                "-DFFX_GPU=1", "-DFFX_HLSL=1"] + ae_inc
               + pinned_flags(AE_HLSL))
    jobs.append(dxc_cache.CompileJob(
        key=("ae",), src=AE_HLSL, args=tuple(ae_spec), out=ae_out,
        verify_vega=False, label="ae_ours",
    ))

    cas_inc = ["-I", str(ffx_sdk / "Kits/FidelityFX/api/internal/gpu")]
    for rel in ("Kits/FidelityFX/upscalers/fsr4/include/gpu",
                "Kits/FidelityFX/upscalers/fsr4/internal/shaders",
                "Kits/FidelityFX/upscalers/fsr3/include/gpu"):
        d = ffx_sdk / rel
        if d.is_dir():
            cas_inc += ["-I", str(d)]
    # Last so a full FSR 4 SDK checkout still takes precedence.
    cas_inc += ["-I", str(SHADER_SHIM_DIR)]
    if is_vk:
        # VK SPIR-V build resolves the shim headers first (same as Lite).
        cas_inc = ["-I", str(SHADER_SHIM_DIR)] + cas_inc
    for name, cs, ae in CAS_VARIANTS:
        out = dxbc_dir / f"cas_{name}.dxbc"
        cas_spec = (["-T", "cs_6_4", "-E", "fsr_rcas_pass", "-O3", "-HV", "2021",
                     "-enable-16bit-types", "-no-warnings",
                     f"-DFFX_MLSR_COLORSPACE={cs}", f"-DFFX_MLSR_AUTOEXPOSURE_ENABLED={ae}"]
                    + cas_inc)
        jobs.append(dxc_cache.CompileJob(
            key=("cas", name), src=CAS_HLSL, args=tuple(cas_spec), out=out,
            verify_vega=False, label=f"cas_{name}",
        ))

    lane_manifest = {suffix: mpath for mpath, suffix, _k in lanes}
    color_jobs_meta = []
    for stem, suffix, stage, base_sym in COLOR_FAMILIES:
        k = {"": 1, "_2160": 2, "_4320": 4}[suffix]
        up_stage = stage == "up"
        if up_stage:
            canonical = SHADERS / UP_FAMILIES[suffix][0] / f"{UP_FAMILIES[suffix][1]}26.hlsl"
            pix = "FFX_FSR4_PASS_26"
            base_path = dxbc_dir / f"up{suffix or '_q'}_{canonical.stem}.dxbc"
            base_key = (f"up{suffix}", "FFX_FSR4_PASS_26")
        else:
            pix = "FFX_FSR4_PASS_0" if stage == "pre" else "FFX_FSR4_PASS_26"
            canonical = PUBLIC_ROOT / next(p["kernel"] for p in load_passes(lane_manifest[suffix])
                                           if p["pix_pass"] == pix)
            base_path = dxbc_dir / f"{suffix or '_q'}_{canonical.stem}.dxbc"
            base_key = (suffix, pix)
        override_rel = override_for(up_stage, pix, k)
        eff_src = PUBLIC_ROOT / override_rel if override_rel else canonical
        cs_outs = {}
        for cs in COLOR_CS:
            out = dxbc_dir / f"color_{stem}_cs{cs}.dxbc"
            c_src = resolve_vega_src(eff_src, vega_mode)
            c_spec = color_spec(stage, k, cs, eff_src, ffx_sdk)
            if vega_mode and c_src != eff_src:
                c_spec = c_spec + vega_extra_flags(vega_mode)
            jobs.append(dxc_cache.CompileJob(
                key=("color", stem, cs), src=c_src, args=tuple(c_spec), out=out,
                verify_vega=bool(vega_mode), label=f"color_{stem}_cs{cs}",
            ))
            cs_outs[cs] = out
        color_jobs_meta.append((stem, base_sym, base_path, cs_outs, override_rel is None, base_key))

    if is_vk:
        # Same job set compiled to SPIR-V with the register-shift binding map.
        # Drop -O3/-O2/-O1/-O0/-Od before appending -Oconfig=... (mutually exclusive in DXC).
        spirv_args = tuple(vk_lite.spirv_extra_args())
        opt_flags = {"-O3", "-O2", "-O1", "-O0", "-Od"}
        jobs = [
            dataclasses.replace(
                job,
                args=tuple(a for a in job.args if a not in opt_flags) + spirv_args,
                out=job.out.with_suffix(".spv"),
                verify_vega=False,
            )
            for job in jobs
        ]

    try:
        blobs_by_key, n_hits, n_compiled = dxc_cache.compile_batch(
            jobs, dxc=dxc, cache_dir=cache_dir, max_workers=args.jobs,
        )
    except RuntimeError as exc:
        print(exc)
        sys.exit(2)

    compiled = {}  # (suffix, pix_pass) -> bytes
    for key, suffix, pix_pass, canonical, out, k, pinned in lane_checks:
        if not is_vk and not vega_mode and pinned:
            check_pin(canonical, out, k)
        compiled[(suffix, pix_pass)] = blobs_by_key[key]

    for key, fam, n, canonical, out, k, pinned in up_checks:
        if not is_vk and not vega_mode and pinned:
            check_pin(canonical, out, k)
        compiled[(f"up{fam}", f"FFX_FSR4_PASS_{n}")] = blobs_by_key[key]

    if not is_vk:
        check_pin(AE_HLSL, ae_out)
    ae_dxbc = blobs_by_key[("ae",)]

    cas = {}  # name -> (bytes, exposure_srv)
    for name, _cs, _ae in CAS_VARIANTS:
        blob = blobs_by_key[("cas", name)]
        if is_vk:
            srv = vk_lite.probe_exposure_srv_spv(blob)
        else:
            out = dxbc_dir / f"cas_{name}.dxbc"
            srv = exposure_srv(dxc, out)
        if srv is None and name.startswith("ae"):
            print(f"RCAS {name} declares no exposure SRV (fail-closed)")
            sys.exit(2)
        cas[name] = (blob, srv)
    if cas["ae1"][1] != SDK_EXPOSURE_SRV or cas["ae0"][1] != NO_AE_EXPOSURE_SRV:
        print(f"RCAS exposure registers ae1=t{cas['ae1'][1]} ae0=t{cas['ae0'][1]}, "
              f"expected t{SDK_EXPOSURE_SRV}/t{NO_AE_EXPOSURE_SRV} (fail-closed)")
        sys.exit(2)

    color = []  # (stem, base symbol, {cs: dxbc bytes})
    for stem, base_sym, base_path, cs_outs, pinned, base_key in color_jobs_meta:
        if is_vk:
            base_srv = vk_lite.probe_exposure_srv_spv(compiled[base_key])
        else:
            base_srv = exposure_srv(dxc, base_path)
        if base_srv != SDK_EXPOSURE_SRV:
            print(f"colour base {base_sym} does not declare t{SDK_EXPOSURE_SRV} (fail-closed)")
            sys.exit(2)
        variants = {}
        for cs in COLOR_CS:
            blob = blobs_by_key[("color", stem, cs)]
            if is_vk:
                if vk_lite.probe_exposure_srv_spv(blob) is not None:
                    print(f"colour {stem} cs{cs} declares an exposure SRV (fail-closed)")
                    sys.exit(2)
            else:
                out = cs_outs[cs]
                if not vega_mode and pinned:
                    check_color_pin(stem, cs, out)
                if declares_exposure(dxc, out):
                    print(f"colour {stem} cs{cs} declares an exposure SRV (fail-closed)")
                    sys.exit(2)
            variants[cs] = blob
        color.append((stem, base_sym, variants))
    print(f"  compiled {len(jobs)} shaders in {time.perf_counter() - t_compile0:.2f}s "
          f"(cache hits: {n_hits}, freshly compiled: {n_compiled})")

    # 3. Codegen.
    print("== step 3/4: emitting generated sources ==")
    blobs, emitted = [], set()
    decls, table_blocks = [], []
    blob_count = 0

    def emit_blob(sym, data, comment):
        blobs.append(f"// {comment}")
        blobs.append(f'extern "C" const unsigned char {sym}[] = {{')
        for i in range(0, len(data), 16):
            blobs.append("    " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",")
        blobs.append("};")
        blobs.append(f'extern "C" const unsigned int fsr411_size_{sym} = {len(data)};')
        emitted.add(sym)
        decls.append(sym)

    for mpath, suffix, _k in lanes:
        rows = []
        for p in load_passes(mpath):
            pix = p["pix_pass"]
            if "AUTOEXPOSURE" in pix:
                sym, data = AE_SYM, ae_dxbc
            else:
                sym, data = sym_for(pix) + suffix, compiled[(suffix, pix)]
            sha = hashlib.sha256(data).hexdigest()
            if sym not in emitted:
                emit_blob(sym, data, f"{pix}: {p['role']} (compiled at build time)")
                blob_count += 1
                kpath = lane_kernel_path.get((suffix, pix), p["kernel"])
                blobs.append(f'extern "C" const char* kernel_{sym} = "{kpath}";')
            d = p["dispatch"] or [0, 0, 0]
            rows.append(
                f'    {{ "{pix}", "{p["role"]}", {CLASS_ENUM[p["classification"]]}, '
                f'{ROOT_ENUM[p["root"]] if p.get("root") else "FSR411_ROOT_EPI"}, '
                f'{{{d[0]}u, {d[1]}u, {d[2]}u}}, {sym}, fsr411_size_{sym}, '
                f'"{sha}", kernel_{sym} }},')
        table_blocks.append((suffix, rows, len(rows)))
    # Ultra Performance and DRS tables: role/root/class from the named lane's manifest,
    # common rows reuse that lane's payload, specialised UP rows the UP kernels (DRS: fam None, none).
    for tname, lane, fam, grid in UP_TABLES + DRS_TABLES:
        passes = {p["pix_pass"]: p for p in load_passes(lane_manifest[lane])}
        rows = []
        for n, x, y in grid:
            if n is None:
                p = next(v for k, v in passes.items() if "AUTOEXPOSURE" in k)
                sym, data, kpath = AE_SYM, ae_dxbc, None
            else:
                pix = f"FFX_FSR4_PASS_{n}"
                p = passes[pix]
                if fam is not None and n in UP_SPECIALISED:
                    sym = "shaders_up" + fam + sym_for(pix)[len("shaders"):]
                    data, kpath = compiled[(f"up{fam}", pix)], up_kernel_path[(fam, n)]
                else:
                    sym = sym_for(pix) + lane
                    data = compiled[(lane, pix)]
                    kpath = lane_kernel_path.get((lane, pix), p["kernel"])
            if sym not in emitted:
                emit_blob(sym, data, f"{p['pix_pass']}: {p['role']} (UP, compiled at build time)")
                blob_count += 1
                blobs.append(f'extern "C" const char* kernel_{sym} = "{kpath or p["kernel"]}";')
            sha = hashlib.sha256(data).hexdigest()
            rows.append(
                f'    {{ "{p["pix_pass"]}", "{p["role"]}", {CLASS_ENUM[p["classification"]]}, '
                f'{ROOT_ENUM[p["root"]] if p.get("root") else "FSR411_ROOT_EPI"}, '
                f'{{{x}u, {y}u, 1u}}, {sym}, fsr411_size_{sym}, '
                f'"{sha}", kernel_{sym} }},')
        table_blocks.append((tname, rows, len(rows)))

    # Each entry's kernel_path symbol must exist for every row; emitted above
    # per unique symbol. Fine because rows reference only emitted symbols.
    (gen / "shader_blobs.cpp").write_text(
        "// GENERATED by provider/scripts/build_411_dll.py - do not edit.\n"
        "// Every kernel is compiled at build time from the public HLSL sources.\n"
        '#include "shader_blobs.h"\n\n' + "\n".join(blobs) +
        f"\nconst unsigned int fsr411_blob_count = {blob_count};\n", encoding="utf8")
    hdr = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
           "#pragma once", '#include <stdint.h>', "",
           '#ifdef __cplusplus', 'extern "C" {', "#endif"]
    for sym in decls:
        hdr += [f'extern const unsigned char {sym}[];',
                f'extern const unsigned int fsr411_size_{sym};',
                f'extern const char* kernel_{sym};']
    hdr += ["#ifdef __cplusplus", "}", "#endif",
            "extern const unsigned int fsr411_blob_count;"]
    (gen / "shader_blobs.h").write_text("\n".join(hdr) + "\n", encoding="utf8")

    decl_lines, def_lines = [], []
    for suffix, rows, n in table_blocks:
        decl_lines += [f"extern const struct fsr411_pass_entry fsr411_pass_table{suffix}[];",
                       f"extern const int fsr411_pass_count{suffix};"]
        def_lines += [f"const struct fsr411_pass_entry fsr411_pass_table{suffix}[] = {{",
                      "\n".join(rows), "};",
                      f"const int fsr411_pass_count{suffix} = {n};"]
    (gen / "pass_table.h").write_text(
        "// GENERATED by provider/scripts/build_411_dll.py - do not edit.\n"
        "// dxbc_sha256 pins the EMBEDDED blob (verifiable in the receipt).\n"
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
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n" +
        "\n".join(decl_lines) + "\n"
        "#ifdef __cplusplus\n}\n#endif\n\n"
        "#ifdef FSR411_PASS_TABLE_IMPLEMENTATION\n#include <stddef.h>\n" +
        "\n".join(def_lines) + "\n#endif\n", encoding="utf8")

    # RCAS variants: header contract consumed by provider.h / frame.cpp.
    cas_cpp = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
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
        return (f'{{ fsr411_cas_dxbc_{name}, {len(data)}u, "{sha}", {srv_lit} }}')

    cas_cpp += [
        'extern "C" const struct fsr411_cas_blob fsr411_cas_variant_by_cs[4] = {',
        "    { 0, 0, 0, 0 },",  # LINEAR selects by AE; index 0 is unused
        f"    {cas_entry('cs1')},", f"    {cas_entry('cs2')},", f"    {cas_entry('cs3')},",
        "};",
        'extern "C" const struct fsr411_cas_blob fsr411_cas_variant_by_ae[2] = {',
        f"    {cas_entry('ae0')},", f"    {cas_entry('ae1')},",
        "};", ""]
    (gen / "cas_variants.cpp").write_text("\n".join(cas_cpp), encoding="utf8")
    (gen / "cas_variants.h").write_text(
        "// GENERATED by provider/scripts/build_411_dll.py - do not edit.\n"
        "#pragma once\n\n"
        "// RCAS has two selector axes: LINEAR chooses its AUTO_EXPOSURE sibling;\n"
        "// NON_LINEAR/SRGB/PQ choose their colour sibling. PRE/POST/RCAS are\n"
        "// switched as one triplet by Provider::RecreateColorspacePsos.\n"
        "// exposure_srv is the register the compiled container declares for its\n"
        "// exposure texture (read from its DXIL resource metadata).\n"
        "#define FSR411_NO_SRV 0xFFFFFFFFu\n"
        f"#define FSR411_EXPOSURE_SRV {SDK_EXPOSURE_SRV}u\n"
        f"#define FSR411_EXPOSURE_SRV_NO_AE {NO_AE_EXPOSURE_SRV}u\n"
        "struct fsr411_cas_blob { const unsigned char* dxbc; unsigned int size;\n"
        "                         const char* sha256; unsigned int exposure_srv; };\n\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "extern const struct fsr411_cas_blob fsr411_cas_variant_by_cs[4];\n"
        "extern const struct fsr411_cas_blob fsr411_cas_variant_by_ae[2];\n"
        "#ifdef __cplusplus\n}\n#endif\n", encoding="utf8")
    cas_inc_lines = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
                     "// LINEAR no-AE RCAS (kCasDxbc), compiled from the SDK's rcas.hlsl."]
    emit_c_array("kCasDxbc", cas["ae0"][0], "static const unsigned char", cas_inc_lines)
    cas_inc_lines.append(f"static const unsigned kCasDxbcSize = {len(cas['ae0'][0])}u;")
    (gen / "cas_blob.inc").write_text("\n".join(cas_inc_lines) + "\n", encoding="utf8")

    cbv = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
           "// Zero-filled PRE/POST templates: every byte the shaders read is",
           "// patched per-frame by Provider::PatchFrameCbvs; the rest is zero",
           "// and unread. Tensor slices are synthesized per class (see script header)."]
    emit_c_array("kPreCbv1", bytes(PRE_CBV_SIZE), "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizePreCbv1 = 35584u;")
    emit_c_array("kPostCbv1", bytes(POST_CBV_SIZE), "static const unsigned char", cbv)
    cbv.append("static const unsigned kSizePostCbv1 = 24576u;")
    for name, k in (("kTensorSlice", 1), ("kTensorSlice2160", 2), ("kTensorSlice4320", 4)):
        data = tensor_slice_bytes(k)
        emit_c_array(name, data, "static const unsigned char", cbv)
        cbv.append(f"static const unsigned kSize{name[1:]} = 272u;")
    (gen / "cbv_blobs.inc").write_text("\n".join(cbv) + "\n", encoding="utf8")

    t18_lines = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
                 f"// t18 initializer ({len(t18)} B), carved from the user's official",
                 "// DLL and SHA-256 verified against the pinned model hash."]
    emit_c_array("kT18", t18, "static const unsigned char", t18_lines)
    t18_lines.append("static const size_t kSizeT18 = sizeof(kT18);")
    (gen / "t18_blob.inc").write_text("\n".join(t18_lines) + "\n", encoding="utf8")
    t18_slots_lines = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
                       "// Single embedded t18 weight slot; slot 0 = kT18.",
                       "static const unsigned char* const kT18Slots[] = { kT18 };",
                       "static const size_t kT18SlotSizes[] = { kSizeT18 };",
                       'static const char* const kT18SlotNames[] = { "stock" };',
                       "static const int kT18SlotCount = 1;"]
    (gen / "t18_slots.inc").write_text("\n".join(t18_slots_lines) + "\n", encoding="utf8")
    # DRS initializer: DRS t18 is byte-identical to the quality t18 (sha a54e552f,
    # verified by the carve), so the same bytes back kT18_DRS. No second carve.
    t18_drs_lines = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
                     "// DRS t18 initializer (== quality t18, sha a54e552f), same carved bytes."]
    emit_c_array("kT18_DRS", t18, "static const unsigned char", t18_drs_lines)
    t18_drs_lines += ["static const size_t kSizeT18_DRS = sizeof(kT18_DRS);",
                      "static const int kT18_DRS_PRESENT = 1;"]
    (gen / "t18_drs_blob.inc").write_text("\n".join(t18_drs_lines) + "\n", encoding="utf8")
    t18_up_lines = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
                    f"// UP t18 initializer ({len(t18_up)} B), carved from the user's official",
                    "// DLL and SHA-256 verified against the pinned UP model hash."]
    emit_c_array("kT18_UP", t18_up, "static const unsigned char", t18_up_lines)
    t18_up_lines += ["static const size_t kSizeT18_UP = sizeof(kT18_UP);",
                     "static const int kT18_UP_PRESENT = 1;"]
    (gen / "t18_up_blob.inc").write_text("\n".join(t18_up_lines) + "\n", encoding="utf8")

    ae_lines = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
                "// Autoexposure kernel, compiled from",
                "// provider/shaders/candidates/ae_411_ours/ae_ours.hlsl."]
    emit_c_array("kAeDxbc", ae_dxbc, "static const unsigned char", ae_lines)
    ae_lines.append(f"static const unsigned kAeDxbcSize = {len(ae_dxbc)};")
    (gen / "ae_blob.inc").write_text("\n".join(ae_lines) + "\n", encoding="utf8")
    # Colour variant payloads + lookup, consumed by provider.cpp (FSR411_WITH_COLOR_VARIANTS).
    prep_h = [
        "// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
        "#pragma once",
        "#include <stdint.h>", "",
        "// No exposure SRV: every cs1/2/3 payload below declares neither t6",
        "// (r_input_exposure) nor t17 (r_auto_exposure_texture), so the frame",
        "// heap binds nothing extra when a variant is selected. LINEAR keeps",
        "// t17 as before.",
        f"#define FSR411_PREPOST_NO_SRV {PREPOST_NO_SRV}u",
        "struct fsr411_prepost_blob { const unsigned char* dxbc; unsigned int size;",
        "                            const char* sha256; unsigned int exposure_srv; };",
        "typedef struct fsr411_prepost_blob fsr411_prepost_blob;", "",
        '#ifdef __cplusplus\nextern "C" {\n#endif',
        "// Atomic PRE/POST colorspace selection by LINEAR base blob pointer.",
        "// colorspace 1..3 selects the NON_LINEAR/SRGB/PQ sibling of the family",
        "// whose LINEAR blob lives at linear_dxbc; cs0 and unknown bases yield 0.",
        "// DRS and UP PRE rows alias the base pointers below, so they resolve",
        "// through the same lookup with no extra branches.",
        "extern const struct fsr411_prepost_blob* fsr411_prepost_variant(",
        "    const unsigned char* linear_dxbc, unsigned int colorspace);",
        "#ifdef __cplusplus\n}\n#endif",
    ]
    prep_cpp = ["// GENERATED by provider/scripts/build_411_dll.py - do not edit.",
                '#include "prepost_colorspace_blobs.h"',
                '#include "shader_blobs.h"', ""]
    lookups = []
    for stem, base_sym, variants in color:
        for cs in COLOR_CS:
            data = variants[cs]
            sym = f"shaders_fsr411_prepost_{stem}_cs{cs}"
            prep_cpp.append(f"// {stem} cs{cs} ({COLOR_CS_NAMES[cs]}), compiled at build time "
                            f"from public HLSL ({len(data)} B).")
            emit_c_array(sym, data, 'extern "C" const unsigned char', prep_cpp)
            prep_cpp.append(f'extern "C" const unsigned int fsr411_size_{sym} = {len(data)};')
        prep_cpp.append(f"// {stem}: cs1/2/3 siblings of LINEAR {base_sym}.")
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
    if is_vk:
        manifest_entries = []
        for job in jobs:
            blob = blobs_by_key[job.key]
            manifest_entries.append({
                "key": list(job.key) if isinstance(job.key, tuple) else str(job.key),
                "label": job.label,
                "file": job.out.relative_to(gen).as_posix(),
                "size": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
                **vk_lite.spirv_manifest_entry(blob),
            })
        vk_manifest = {
            "schema": "fsr411_vk_shader_manifest_v1",
            "backend": "vk",
            "target": args.target,
            "dxc_version": dxc_cache.dxc_version_id(dxc),
            "spirv_args": vk_lite.spirv_extra_args(),
            "shader_count": len(manifest_entries),
            "shaders": manifest_entries,
        }
        manifest_file = gen / "vk_shader_manifest.json"
        manifest_file.write_text(json.dumps(vk_manifest, indent=2) + "\n", encoding="utf8")
        print(f"  vk shader manifest: {manifest_file} ({len(manifest_entries)} shaders)")
    print(f"  gen dir: {gen}")
    return 0


def _find_built_binary(build_dir: Path, name: str) -> Path | None:
    for cand in (build_dir / "Release" / name, build_dir / name):
        if cand.is_file():
            return cand
    hits = sorted(build_dir.rglob(name))
    return hits[0] if hits else None


def _run_backends(ctx: dict) -> int:
    args = ctx["args"]
    backends = ["dx12", "vk"] if args.backend == "both" else [args.backend]
    for backend in backends:
        gen = ctx["gen"] if backend == "dx12" else ctx["vk_gen"]
        _compile_and_codegen(ctx, backend, gen)
    if args.codegen_only:
        print("codegen-only: stopping before CMake.")
        return 0
    for backend in backends:
        rc = _build_dx12(ctx) if backend == "dx12" else _build_vk(ctx)
        if rc:
            return rc
    return 0


def _build_dx12(ctx: dict) -> int:
    args = ctx["args"]
    build_dir = ctx["build_dir"]
    gen = ctx["gen"]
    ffx_sdk = ctx["ffx_sdk"]
    # 4. CMake build.
    print("== step 4/4: CMake build ==")
    toolchain = Path(args.toolchain).resolve() if args.toolchain else (MINGW_TOOLCHAIN if args.mingw else None)
    mingw_mode = bool(args.mingw or (toolchain is not None and "mingw" in toolchain.name.lower()))
    if toolchain is not None and not toolchain.is_file():
        print(f"toolchain file not found: {toolchain}")
        return 2
    cmake_exe = dxc_cache.find_cmake(args.cmake) or "cmake"
    gen_args = cmake_generator_args(args.generator, mingw=mingw_mode)
    multi_config = is_multi_config_generator(args.generator, mingw_mode)
    cfg = [cmake_exe, "-S", str(PROVIDER_DIR.resolve()), "-B", str(build_dir), *gen_args]
    if toolchain is not None:
        cfg += [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}"]
    if not multi_config:
        cfg += ["-DCMAKE_BUILD_TYPE=Release"]
    cfg += [f"-DFSR411_GEN_DIR={gen}", f"-DFFX_SDK_ROOT={ffx_sdk}"]
    if args.full_412:
        cfg += ["-DFSR411_FULL_412=ON"]
    run(cfg)
    build_cmd = [cmake_exe, "--build", str(build_dir)]
    if multi_config:
        build_cmd += ["--config", "Release"]
    build_cmd += ["--parallel", "4"]
    run(build_cmd)
    cands = [p for p in (build_dir / "Release/amd_fidelityfx_upscaler_dx12.dll",
                         build_dir / "amd_fidelityfx_upscaler_dx12.dll") if p.is_file()]
    if not cands:
        cands = sorted(build_dir.rglob("*fidelityfx_upscaler_dx12.dll"))
    if not cands:
        print("built DLL not found under", build_dir)
        return 2
    dll = cands[0]
    print(f"DLL: {dll} ({dll.stat().st_size} bytes, "
          f"sha256 {hashlib.sha256(dll.read_bytes()).hexdigest()[:16]}...)")

    if args.smoke:
        smoke = next((p for p in (build_dir / "Release/ffx411_smoke.exe", build_dir / "ffx411_smoke.exe") if p.is_file()), None)
        if smoke is None:
            print("smoke executable not found under", build_dir)
            return 2
        prefix = runner_prefix(args)
        if os.name != "nt" and not prefix:
            print("note: running Windows smoke test on a non-Windows host requires --runner (e.g. --runner wine)")
            return 2
        r = run(prefix + [str(smoke), str(dll)], cwd=str(smoke.parent))
        if r.stdout:
            print(r.stdout.rstrip())
    return 0


def _build_vk(ctx: dict) -> int:
    args = ctx["args"]
    vk_build_dir = ctx["vk_build_dir"]
    vk_gen = ctx["vk_gen"]
    ffx_sdk = ctx["ffx_sdk"]
    toolchain = Path(args.toolchain).resolve() if args.toolchain else (MINGW_TOOLCHAIN if args.mingw else None)
    mingw_mode = bool(args.mingw or (toolchain is not None and "mingw" in toolchain.name.lower()))
    if toolchain is not None and not toolchain.is_file():
        print(f"toolchain file not found: {toolchain}")
        return 2
    cmake_exe = dxc_cache.find_cmake(args.cmake) or "cmake"
    full_412 = "ON" if args.full_412 else "OFF"
    print(f"== step 4/4: CMake build (vk, FSR411_LITE_1080=OFF, FSR411_FULL_412={full_412}) ==")
    gen_args = cmake_generator_args(args.generator, mingw=mingw_mode)
    multi_config = is_multi_config_generator(args.generator, mingw_mode)
    vk_source = (PUBLIC_ROOT / "provider/vk").resolve()
    cfg = [cmake_exe, "-S", str(vk_source), "-B", str(vk_build_dir), *gen_args]
    if toolchain is not None:
        cfg += [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}"]
    if not multi_config:
        cfg += ["-DCMAKE_BUILD_TYPE=Release"]
    cfg += [
        "-DFSR411_LITE_1080=OFF",
        f"-DFSR411_FULL_412={full_412}",
        f"-DFSR411_GEN_DIR={vk_gen}",
        f"-DFFX_SDK_ROOT={ffx_sdk}",
    ]
    run(cfg)
    build_cmd = [cmake_exe, "--build", str(vk_build_dir),
                 "--target", "fsr411_ffx_vk", "ffx_vk_smoke", "ffx_vk_oracle"]
    if multi_config:
        build_cmd += ["--config", "Release"]
    build_cmd += ["--parallel", "4"]
    run(build_cmd)
    dll = _find_built_binary(vk_build_dir, "amd_fidelityfx_upscaler_vk.dll")
    if dll is None:
        print("built Vulkan DLL not found under", vk_build_dir)
        return 2
    print(f"DLL: {dll} ({dll.stat().st_size} bytes, sha256 {hashlib.sha256(dll.read_bytes()).hexdigest()})")
    alias_dll = _find_built_binary(vk_build_dir, "amd_fidelityfx_vk.dll")
    if alias_dll is not None:
        print(f"DLL: {alias_dll} ({alias_dll.stat().st_size} bytes, "
              f"sha256 {hashlib.sha256(alias_dll.read_bytes()).hexdigest()})")

    def run_vk_tool(exe_name: str) -> int:
        exe = _find_built_binary(vk_build_dir, exe_name)
        if exe is None:
            print(f"{exe_name} not found under", vk_build_dir)
            return 2
        prefix = runner_prefix(args)
        if os.name != "nt" and not prefix:
            print(f"note: running {exe_name} on a non-Windows host requires --runner (e.g. --runner wine)")
            return 2
        r = run(prefix + [str(exe), str(dll)], cwd=str(exe.parent))
        if r.stdout:
            print(r.stdout.rstrip())
        return 0

    if args.vk_smoke:
        rc = run_vk_tool("ffx_vk_smoke.exe")
        if rc:
            return rc
    if args.vk_oracle:
        rc = run_vk_tool("ffx_vk_oracle.exe")
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
