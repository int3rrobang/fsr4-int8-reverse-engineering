#!/usr/bin/env python3
"""Validate and canonicalize a PIX PRE-pass export without touching source exports."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from datetime import UTC, datetime
from pathlib import Path

DXGI_FORMATS = {
    2: ("R32G32B32A32_FLOAT", 16), 10: ("R16G16B16A16_FLOAT", 8),
    16: ("R32G32_FLOAT", 8), 26: ("R11G11B10_FLOAT", 4),
    28: ("R8G8B8A8_UNORM", 4), 34: ("R16G16_FLOAT", 4),
    41: ("R32_FLOAT", 4), 42: ("R32_UINT", 4), 45: ("D24_UNORM_S8_UINT", 4),
    46: ("R24_UNORM_X8_TYPELESS", 4), 47: ("X24_TYPELESS_G8_UINT", 4),
    20: ("D32_FLOAT_S8X24_UINT", 8), 21: ("R32_FLOAT_X8X24_TYPELESS", 8),
    22: ("X32_TYPELESS_G8X24_UINT", 8),
}
DX10_FOURCC = b"DX10"
LEGACY_D3DFORMAT = {
    112: ("R16G16_FLOAT", 4),
    113: ("R16G16B16A16_FLOAT", 8),
    114: ("R32_FLOAT", 4),
}
CSV_VALUE = re.compile(r"^\s*value,\s*([^,]+),xint\s*$", re.IGNORECASE)


def sha256_file(path: Path, offset: int = 0) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(offset)
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dds_metadata(path: Path) -> dict:
    data = path.read_bytes()[:148]
    if len(data) < 128 or data[:4] != b"DDS ":
        raise ValueError(f"{path}: not a DDS file")
    size, flags, height, width, pitch, depth, mip_count = struct.unpack_from("<7I", data, 4)
    if size != 124:
        raise ValueError(f"{path}: unexpected DDS header size {size}")
    pf_size, pf_flags, fourcc, rgb_bits, rmask, gmask, bmask, amask = struct.unpack_from("<8I", data, 76)
    if pf_size != 32:
        raise ValueError(f"{path}: unexpected pixel-format size {pf_size}")
    dx10 = fourcc.to_bytes(4, "little") == DX10_FOURCC
    offset = 148 if dx10 else 128
    array_size = 1
    resource_dimension = None
    misc_flag = None
    format_id = None
    if dx10:
        if len(data) < 148:
            raise ValueError(f"{path}: missing DX10 extension")
        format_id, resource_dimension, misc_flag, array_size, _ = struct.unpack_from("<5I", data, 128)
        format_name, bytes_per_pixel = DXGI_FORMATS.get(format_id, (f"DXGI_FORMAT_{format_id}", None))
        header_type = "DX10"
    else:
        if fourcc in LEGACY_D3DFORMAT:
            format_name, bytes_per_pixel = LEGACY_D3DFORMAT[fourcc]
        elif not fourcc and rgb_bits == 32 and [rmask, gmask, bmask, amask] == [0x000000ff, 0x0000ff00, 0x00ff0000, 0xff000000]:
            format_name, bytes_per_pixel = "R8G8B8A8_UNORM", 4
        else:
            bytes_per_pixel = rgb_bits // 8 if rgb_bits else None
            format_name = f"legacy-fourcc-{fourcc.to_bytes(4, 'little').decode('ascii', 'replace').rstrip(chr(0))}" if fourcc else "legacy-rgb"
        header_type = "legacy"
    expected = None
    if bytes_per_pixel is not None:
        expected = 0
        w, h, d = width, height, max(depth, 1)
        for _ in range(max(mip_count, 1)):
            expected += w * h * d * bytes_per_pixel * array_size
            w, h, d = max(w // 2, 1), max(h // 2, 1), max(d // 2, 1)
    file_size = path.stat().st_size
    payload_size = file_size - offset
    return {
        "filename": path.name, "file_size": file_size, "sha256": sha256_file(path),
        "header_type": header_type, "header_size": offset, "width": width, "height": height,
        "depth": depth, "mip_count": max(mip_count, 1), "array_size": array_size,
        "resource_dimension": resource_dimension, "misc_flag": misc_flag,
        "dxgi_format": format_name, "dxgi_format_id": format_id,
        "pitch_or_linear_size": pitch, "payload_offset": offset, "payload_size": payload_size,
        "payload_sha256": sha256_file(path, offset), "calculated_payload_size": expected,
        "payload_size_matches_calculation": expected == payload_size if expected is not None else None,
        "legacy_pixel_format": None if dx10 else {"flags": pf_flags, "fourcc": fourcc, "rgb_bits": rgb_bits, "masks": [rmask, gmask, bmask, amask]},
    }


def compare_files(left: Path, right: Path, payload_offset: int = 0, words: bool = False) -> dict:
    if left.stat().st_size != right.stat().st_size:
        return {"file_size_equal": False, "whole_file_equal": False}
    changed_bytes = changed_words = 0
    first = []
    with left.open("rb") as a, right.open("rb") as b:
        a.seek(payload_offset)
        b.seek(payload_offset)
        absolute = payload_offset
        while True:
            lhs, rhs = a.read(1024 * 1024), b.read(1024 * 1024)
            if not lhs:
                break
            if lhs != rhs:
                changed_bytes += sum(x != y for x, y in zip(lhs, rhs))
                if len(first) < 16:
                    first.extend(absolute + index for index, (x, y) in enumerate(zip(lhs, rhs)) if x != y and len(first) < 16)
                if words:
                    changed_words += sum(x != y for x, y in zip(memoryview(lhs).cast("I"), memoryview(rhs).cast("I")))
            absolute += len(lhs)
    payload_bytes = left.stat().st_size - payload_offset
    header_equal = left.read_bytes()[:payload_offset] == right.read_bytes()[:payload_offset]
    return {
        "file_size_equal": True, "whole_file_equal": header_equal and changed_bytes == 0,
        "payload_equal": changed_bytes == 0, "changed_bytes": changed_bytes,
        "changed_byte_percent": changed_bytes * 100.0 / payload_bytes if payload_bytes else 0,
        "first_changed_file_offsets": first,
        "changed_uint32_words": changed_words if words else None,
    }


def csv_matches_raw(csv_path: Path, raw_path: Path) -> dict:
    values = different_words = 0
    first_differences = []
    with csv_path.open("rt", encoding="utf-8", newline="") as source, raw_path.open("rb") as raw:
        for line in source:
            match = CSV_VALUE.match(line)
            if not match:
                continue
            csv_value = int(match.group(1).strip(), 0) & 0xffffffff
            raw_bytes = raw.read(4)
            if len(raw_bytes) != 4:
                return {"csv_values": values, "reconstructed_bytes": values * 4, "matches_raw": False, "reason": "raw file ended before CSV"}
            raw_value = struct.unpack("<I", raw_bytes)[0]
            if csv_value != raw_value:
                different_words += 1
                if len(first_differences) < 16:
                    first_differences.append({"word": values, "byte_offset": values * 4, "csv_hex": f"{csv_value:08X}", "raw_hex": f"{raw_value:08X}"})
            values += 1
        trailing = raw.read(1)
    return {
        "csv_values": values, "reconstructed_bytes": values * 4,
        "matches_raw": not trailing and values * 4 == raw_path.stat().st_size and different_words == 0,
        "different_words": different_words, "first_differences": first_differences,
    }


def cbv_report(name: str, source: Path, post: Path, logical_size: int, ring_offset: int, root_param: int, materialized: Path | None) -> tuple[dict, bytes]:
    raw = source.read_bytes()
    logical = raw[:logical_size]
    result = {
        "name": name, "pre_file": source.name, "post_file": post.name,
        "source_export_size": len(raw), "logical_size": logical_size,
        "ring_offset": ring_offset, "root_signature_parameter": root_param,
        "logical_pre_sha256": hashlib.sha256(logical).hexdigest(),
        "logical_pre_post_equal": logical == post.read_bytes()[:logical_size],
        "raw_export_starts_at_bound_address": None,
    }
    if materialized and materialized.exists():
        with materialized.open("rb") as view:
            view.seek(ring_offset)
            result["raw_export_starts_at_bound_address"] = view.read(logical_size) == logical
            result["materialized_resource"] = str(materialized)
    if name == "cbv0":
        fields = struct.unpack("<16f5I2fI2f", logical[:104])
        labels = ["inv_size", "scale", "inv_scale", "jitter", "mv_scale", "tex_size", "max_render_size", "motion_vector_jitter_cancellation"]
        result["decoded_members"] = {label: list(fields[index * 2:index * 2 + 2]) for index, label in enumerate(labels)}
        result["decoded_members"].update(dict(zip(["width", "height", "reset", "width_lr", "height_lr"], fields[16:21])))
        result["decoded_members"].update(dict(zip(["pre_exposure", "previous_pre_exposure", "rcas_enabled", "rcas_sharpness", "pad"], fields[21:26])))
        result["remaining_8_bytes_sha256"] = hashlib.sha256(logical[104:]).hexdigest()
        result["pix_layout"] = "MLSR_Optimized_Constants; PIX declares 112 bytes; first 104 bytes decode as its visible members, final eight bytes retained verbatim."
    else:
        result["pix_layout"] = "cbPass_Weights: uint4 embedded_encoder1_DownscaleStridedConv2x2_downscale_conv_weight_dwords_C[64] (1024 bytes)."
    return result, logical


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--materialized-cbv-resource", type=Path)
    args = parser.parse_args()
    exports, out = args.exports.resolve(), args.out.resolve()
    if out.exists():
        raise SystemExit(f"Refusing to overwrite derived output: {out}")
    try:
        from capture_paths import require_path
        require_path(exports, "--exports")
    except ImportError:
        pass
    except FileNotFoundError as e:
        raise SystemExit(f"error: {e}")
    if not exports.is_dir():
        raise SystemExit(f"Exports directory not found: {exports}")
    out.mkdir(parents=True)
    original_files = sorted(path for path in exports.iterdir() if path.is_file())
    expected = {"cbv0_pix.png", "cbv0_pre_4664.bin", "cbv0_post_4664.bin", "cbv1_pix.png", "cbv1_pre_4664.bin", "cbv1_post_4664.bin", "t0_pre_4664.dds", "t1_pre_4664.dds", "t1_post_4664.dds", "t2_pre_4664.dds", "t2_post_4664.dds", "t3_pre_4664.dds", "t4_pre_4664.dds", "t17_pre_4664.dds", "u3_pre_4664.dds", "u3_post_4664.dds", "u11_pre_4664.bin", "u11_post_4664.bin", "u11_pre_4664.csv", "u11_post_4664.csv"}
    dds = {path.name: dds_metadata(path) for path in original_files if path.suffix.lower() == ".dds"}
    cbv0, cbv0_bytes = cbv_report("cbv0", exports / "cbv0_pre_4664.bin", exports / "cbv0_post_4664.bin", 112, 322048, 3, args.materialized_cbv_resource)
    cbv1, cbv1_bytes = cbv_report("cbv1", exports / "cbv1_pre_4664.bin", exports / "cbv1_post_4664.bin", 1024, 321024, 2, args.materialized_cbv_resource)
    (out / "cbv0_pre_4664.trimmed.bin").write_bytes(cbv0_bytes)
    (out / "cbv1_pre_4664.trimmed.bin").write_bytes(cbv1_bytes)
    comparisons = {
        "t1": {"headers_equal": (exports / "t1_pre_4664.dds").read_bytes()[:dds["t1_pre_4664.dds"]["payload_offset"]] == (exports / "t1_post_4664.dds").read_bytes()[:dds["t1_post_4664.dds"]["payload_offset"]], "comparison": compare_files(exports / "t1_pre_4664.dds", exports / "t1_post_4664.dds", dds["t1_pre_4664.dds"]["payload_offset"])},
        "t2": {"headers_equal": (exports / "t2_pre_4664.dds").read_bytes()[:dds["t2_pre_4664.dds"]["payload_offset"]] == (exports / "t2_post_4664.dds").read_bytes()[:dds["t2_post_4664.dds"]["payload_offset"]], "comparison": compare_files(exports / "t2_pre_4664.dds", exports / "t2_post_4664.dds", dds["t2_pre_4664.dds"]["payload_offset"])},
        "u3": {"headers_equal": (exports / "u3_pre_4664.dds").read_bytes()[:dds["u3_pre_4664.dds"]["payload_offset"]] == (exports / "u3_post_4664.dds").read_bytes()[:dds["u3_post_4664.dds"]["payload_offset"]], "comparison": compare_files(exports / "u3_pre_4664.dds", exports / "u3_post_4664.dds", dds["u3_pre_4664.dds"]["payload_offset"])},
        "u11": compare_files(exports / "u11_pre_4664.bin", exports / "u11_post_4664.bin", words=True),
    }
    csv_checks = {state: csv_matches_raw(exports / f"u11_{state}_4664.csv", exports / f"u11_{state}_4664.bin") for state in ("pre", "post")}
    files = [{"filename": path.name, "size": path.stat().st_size, "sha256": sha256_file(path), "kind": path.suffix.lower()[1:]} for path in original_files]
    manifest = {
        "schema_version": "1.0.0", "generated_at": datetime.now(UTC).isoformat(),
        "provenance": {"exports_directory": str(exports), "original_exports_preserved": True, "derived_directory": str(out), "expected_files_present": expected <= {path.name for path in original_files}, "unexpected_files": sorted({path.name for path in original_files} - expected), "missing_expected_files": sorted(expected - {path.name for path in original_files})},
        "capture": "cp2077_fsr4.0.2_balanced_lowsettings_1.wpix", "global_id": 4664, "dispatch": [120, 68, 1], "pipeline_state": "FFX_FSR4_PRE_PASS", "command_list_object": 25991,
        "pix_semantics": {"pre": "Show Prior: immediately before Global ID 4664", "post": "immediately after Global ID 4664"},
        "files": files, "dds": dds, "cbvs": {"cbv0": cbv0, "cbv1": cbv1}, "comparisons": comparisons, "csv_validation": csv_checks,
        "bindings": {"b0": {"semantic": "MLSR_Optimized_Constants", "access": "CBV", "resource_object": 26026, "root_parameter": 3, "derived_file": "cbv0_pre_4664.trimmed.bin"}, "b1": {"semantic": "cbPass_Weights", "access": "CBV", "resource_object": 26026, "root_parameter": 2, "derived_file": "cbv1_pre_4664.trimmed.bin"}, "t0": {"semantic": "FSR4UPSCALER_History", "access": "SRV", "resource_object": None, "pre_file": "t0_pre_4664.dds"}, "t1": {"semantic": "r_velocity", "access": "SRV", "resource_object": 15736, "pre_file": "t1_pre_4664.dds", "post_file": "t1_post_4664.dds"}, "t2": {"semantic": "r_depth", "access": "SRV", "resource_object": 15664, "pre_file": "t2_pre_4664.dds", "post_file": "t2_post_4664.dds"}, "t3": {"semantic": "r_input_color", "access": "SRV", "resource_object": None, "pre_file": "t3_pre_4664.dds"}, "t4": {"semantic": "FSR4UPSCALER_Recurrent", "access": "SRV", "resource_object": None, "pre_file": "t4_pre_4664.dds"}, "t17": {"semantic": "FSR4UPSCALER_AutoExposure", "access": "SRV", "resource_object": None, "pre_file": "t17_pre_4664.dds"}, "u3": {"semantic": "FSR4UPSCALER_HistoryReprojected", "access": "UAV", "resource_object": 25998, "pre_file": "u3_pre_4664.dds", "post_file": "u3_post_4664.dds"}, "u11": {"semantic": "FSR4UPSCALER_ScratchBuffer", "access": "UAV", "resource_object": 25999, "pre_file": "u11_pre_4664.bin", "post_file": "u11_post_4664.bin", "logical_size": 20880256, "stride": 4, "elements": 5220064}},
        "samplers": {"s0": {"semantic": "g_history_sampler", "source": "existing capture root-signature contract"}},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary = ["# Balanced PRE 4664 PIX export validation", "", "Originals remain in the capture store (`FSR4_CAPTURE_STORE`, default `cp_captures/`) under `4.0.2_balanced/pix_grabs`; this directory only contains derived metadata and trimmed logical CBVs.", "", f"- Export inventory: {len(original_files)} files; expected set complete: {manifest['provenance']['expected_files_present']}", f"- t1 payload equal: {comparisons['t1']['comparison']['payload_equal']}; t2 payload equal: {comparisons['t2']['comparison']['payload_equal']}", f"- u3 payload changed bytes: {comparisons['u3']['comparison']['changed_bytes']}; u11 changed bytes: {comparisons['u11']['changed_bytes']}", f"- u11 CSV matches raw: pre={csv_checks['pre']['matches_raw']}, post={csv_checks['post']['matches_raw']}", f"- CBV logical pre/post equal: b0={cbv0['logical_pre_post_equal']}, b1={cbv1['logical_pre_post_equal']}", "", "See `manifest.json` for immutable source hashes, DDS metadata, comparisons, and canonical binding data."]
    (out / "VALIDATION.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
