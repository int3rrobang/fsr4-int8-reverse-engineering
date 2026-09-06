#!/usr/bin/env python3
"""Compare independent PIX exports at a fixed PRE dispatch boundary."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from validate_pix_pre_fixture import CSV_VALUE, dds_metadata

NAME = re.compile(r"^(u3|u11)_(pre|post)_4664(?P<suffix>.*)\.(dds|bin)$", re.IGNORECASE)


def hash_file(path: Path, offset: int = 0) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        source.seek(offset)
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(path: Path) -> dict:
    match = NAME.match(path.name)
    if not match:
        raise ValueError(path)
    resource, phase = match.group(1).lower(), match.group(2).lower()
    stat = path.stat()
    item = {
        "filename": path.name,
        "resource": resource,
        "phase": phase,
        "classification": "canonical" if not match.group("suffix") else "repeat",
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
        "size": stat.st_size,
        "sha256": hash_file(path),
    }
    if path.suffix.lower() == ".dds":
        item["dds"] = dds_metadata(path)
    return item


def dds_payload(path: Path, metadata: dict) -> bytes:
    with path.open("rb") as source:
        source.seek(metadata["payload_offset"])
        return source.read()


def observations(group: list[dict], root: Path) -> dict:
    ordered = sorted(group, key=lambda item: (item["classification"] != "canonical", item["filename"]))
    first = ordered[0]
    is_dds = first["filename"].endswith(".dds")
    values = {}
    headers = {}
    for item in ordered:
        path = root / item["filename"]
        if is_dds:
            metadata = item["dds"]
            values[item["filename"]] = dds_payload(path, metadata)
            headers[item["filename"]] = path.read_bytes()[:metadata["payload_offset"]]
        else:
            values[item["filename"]] = path.read_bytes()
    pairwise = {}
    for left in ordered:
        for right in ordered:
            if left["filename"] >= right["filename"]:
                continue
            lhs, rhs = values[left["filename"]], values[right["filename"]]
            changed = [index for index, (a, b) in enumerate(zip(lhs, rhs)) if a != b]
            entry = {"payload_equal": not changed, "changed_byte_count": len(changed), "first_payload_offsets": changed[:16]}
            if is_dds:
                entry["header_equal"] = headers[left["filename"]] == headers[right["filename"]]
                entry["whole_file_equal"] = entry["header_equal"] and entry["payload_equal"]
            if first["resource"] == "u11":
                words = [index for index in range(len(lhs) // 4) if lhs[index * 4:index * 4 + 4] != rhs[index * 4:index * 4 + 4]]
                entry["changed_uint32_word_count"] = len(words)
                entry["first_uint32_indices"] = words[:16]
            pairwise[f"{left['filename']} :: {right['filename']}"] = entry
    variable_bytes = [index for index in range(len(next(iter(values.values())))) if len({data[index] for data in values.values()}) > 1]
    variable_words = []
    if first["resource"] == "u11":
        variable_words = [index for index in range(len(variable_bytes) and len(next(iter(values.values()))) // 4) if len({data[index * 4:index * 4 + 4] for data in values.values()}) > 1]
    locations = []
    if first["resource"] == "u3":
        for component_index in sorted({offset // 2 for offset in variable_bytes}):
            byte_offset = component_index * 2
            raw = {filename: struct.unpack_from("<H", data, byte_offset)[0] for filename, data in values.items()}
            half = {filename: struct.unpack("<e", struct.pack("<H", value))[0] for filename, value in raw.items()}
            pixel, component = divmod(component_index, 4)
            x, y = pixel % 1920, pixel // 1920
            locations.append({"payload_byte_offset": byte_offset, "pixel": pixel, "x": x, "y": y, "component": "RGBA"[component], "uint16": raw, "float16": half})
    else:
        for word in variable_words:
            locations.append({"uint32_index": word, "byte_offset": word * 4, "uint32": {filename: struct.unpack_from("<I", data, word * 4)[0] for filename, data in values.items()}})
    return {
        "observations": ordered,
        "unique_payload_sha256": sorted({hashlib.sha256(value).hexdigest() for value in values.values()}),
        "all_payloads_identical": not variable_bytes,
        "pairwise": pairwise,
        "variable_byte_count": len(variable_bytes),
        "variable_byte_offsets": variable_bytes[:256],
        "variable_uint32_word_count": len(variable_words) if first["resource"] == "u11" else None,
        "variable_locations": locations[:256],
        "value_set_complete": len(locations) <= 256,
    }


def csv_bin_differences(csv_path: Path, bin_path: Path) -> list[dict]:
    differences = []
    word = 0
    with csv_path.open("rt", encoding="utf-8", newline="") as csv, bin_path.open("rb") as raw:
        for line in csv:
            match = CSV_VALUE.match(line)
            if not match:
                continue
            csv_value = int(match.group(1).strip(), 0) & 0xffffffff
            raw_value = struct.unpack("<I", raw.read(4))[0]
            if csv_value != raw_value:
                differences.append({"uint32_index": word, "byte_offset": word * 4, "csv_value": csv_value, "bin_value": raw_value})
            word += 1
    if word != 5220064:
        raise ValueError(f"unexpected CSV word count {word}")
    return differences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exports, out = args.exports.resolve(), args.out.resolve()
    targets = [out / "pix_pre_4664_residual_forensics.json", out / "RESIDUAL.md"]
    if any(target.exists() for target in targets):
        raise SystemExit(f"Refusing to overwrite residual-forensics output under: {out}")
    candidates = [path for path in exports.iterdir() if path.is_file() and NAME.match(path.name)]
    info = [file_info(path) for path in sorted(candidates)]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in info:
        groups[(item["resource"], item["phase"])].append(item)
    required = {("u3", "pre"), ("u3", "post"), ("u11", "pre"), ("u11", "post")}
    if set(groups) != required:
        raise SystemExit(f"expected exactly {required}, found {set(groups)}")
    analyses = {f"{resource}_{phase}": observations(group, exports) for (resource, phase), group in groups.items()}
    original_csv_differences = csv_bin_differences(exports / "u11_post_4664.csv", exports / "u11_post_4664.bin")
    u11_pre = (exports / "u11_pre_4664.bin").read_bytes()
    u11_post_paths = sorted(item["filename"] for item in groups[("u11", "post")])
    for entry in original_csv_differences:
        offset = entry["byte_offset"]
        entry["pre_value"] = struct.unpack_from("<I", u11_pre, offset)[0]
        entry["post_observations"] = {name: struct.unpack_from("<I", (exports / name).read_bytes(), offset)[0] for name in u11_post_paths}
    result = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "exports_directory": str(exports),
        "repeat_detection": {"method": "u3/u11, pre/post, Global ID 4664 filename pattern plus newer timestamps; canonical names have no suffix", "files": info},
        "groups": analyses,
        "original_u11_post_csv_vs_bin_differences": original_csv_differences,
        "classification": {
            "pre_deterministic": analyses["u3_pre"]["all_payloads_identical"] and analyses["u11_pre"]["all_payloads_identical"],
            "post_deterministic": analyses["u3_post"]["all_payloads_identical"] and analyses["u11_post"]["all_payloads_identical"],
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "pix_pre_4664_residual_forensics.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    lines = ["# PIX PRE 4664 repeat-export forensics", "", "This report compares source exports without modifying them.", ""]
    for name in ("u3_pre", "u11_pre", "u3_post", "u11_post"):
        group = analyses[name]
        lines.append(f"- `{name}`: {len(group['observations'])} observations, payload-identical={group['all_payloads_identical']}, variable bytes={group['variable_byte_count']}.")
    lines.append(f"- Original u11 post CSV-vs-BIN: {len(original_csv_differences)} differing uint32 words.")
    (out / "RESIDUAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "pix_pre_4664_residual_forensics.json")


if __name__ == "__main__":
    main()
