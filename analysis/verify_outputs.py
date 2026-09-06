#!/usr/bin/env python3
"""Verify generated static-analysis artifacts against the untouched input bytes.

Maintainer receipt: validates the private local DLL inventory
(analysis/dll_metadata.json, shader_inventory.*, source_build_matches_*).
Not expected to run on a fresh clone — it exits with code 2 and a pointer
instead of a traceback when the archive is absent.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

REQUIRED_ARCHIVE_FILES = (
    "dll_metadata.json",
    "shader_inventory.json",
    "shader_inventory.csv",
    "source_build_matches.json",
    "source_build_matches_original.json",
    "source_build_matches_post_original.json",
    "source_build_matches_post_402b.json",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    root = Path("analysis")
    missing = [name for name in REQUIRED_ARCHIVE_FILES if not (root / name).is_file()]
    if missing:
        print(
            "verify_outputs: private analysis archive not present "
            f"(missing under {root}/: {', '.join(missing)}). This script is the "
            "maintainer's receipt for the local DLL inventory; it is not expected "
            "to run on a fresh clone. See README.md.",
            file=sys.stderr,
        )
        sys.exit(2)
    metadata = json.loads((root / "dll_metadata.json").read_text(encoding="utf-8"))
    inventory = json.loads((root / "shader_inventory.json").read_text(encoding="utf-8"))
    original = {}
    for record in metadata:
        data = Path(record["path"]).read_bytes()
        assert len(data) == record["size"]
        assert sha(data) == record["sha256"]
        original[record["label"]] = data
    for row in inventory:
        blob = original[row["source"]][row["blob_offset"]:row["blob_offset"] + row["blob_size"]]
        assert len(blob) == row["blob_size"]
        assert sha(blob) == row["sha256"]
        extracted = Path(row["extracted_path"])
        assert extracted.read_bytes() == blob
        assert Path(row["dxc_dump_path"]).is_file()
        assert row["dxc_dump_ok"]
    with (root / "shader_inventory.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == len(inventory)
    source_build_b = json.loads((root / "source_build_matches.json").read_text(encoding="utf-8"))
    source_build_original = json.loads((root / "source_build_matches_original.json").read_text(encoding="utf-8"))
    source_post_original = json.loads((root / "source_build_matches_post_original.json").read_text(encoding="utf-8"))
    source_post_b = json.loads((root / "source_build_matches_post_402b.json").read_text(encoding="utf-8"))
    assert len(source_build_b) == len(source_build_original) == 19
    assert sum(bool(row["dll_offsets"]) for row in source_build_b) == 15
    assert sum(bool(row["dll_offsets"]) for row in source_build_original) == 19
    assert all(row["compiler_exit_code"] == 0 for row in source_build_b + source_build_original)
    assert len(source_post_original) == len(source_post_b) == 180
    assert sum(bool(row["dll_offsets"]) for row in source_post_original) == 180
    assert sum(bool(row["dll_offsets"]) for row in source_post_b) == 0
    assert all(row["compiler_exit_code"] == 0 for row in source_post_original + source_post_b)
    lineage = json.loads((root / "original_vs_402b.json").read_text(encoding="utf-8"))
    assert len(lineage["initializer_lineage"]) == 6
    assert all(row["source_equals_original"] and row["source_equals_b"] for row in lineage["initializer_lineage"])
    mapping = lineage["container_mapping"]
    assert mapping["core_neural_byte_identical"] == 144
    assert mapping["core_neural_semantically_equivalent_differently_compiled"] == 252
    assert mapping["core_neural_materially_different"] == 0
    assert mapping["core_neural_unmapped_or_unknown"] == 0
    assert mapping["framework_or_non_neural_byte_identical"] == 929
    metadata_by_label = {record["label"]: record for record in metadata}
    assert metadata_by_label["4.0.2c-int8"]["sha256"] == "c7720bc16bede334f59a1a32cd22edbcbbb159685ed5240e61350a5fb0bc8a94"
    shaders_b = sorted(row["sha256"] for row in inventory if row["source"] == "4.0.2b-int8")
    shaders_c = sorted(row["sha256"] for row in inventory if row["source"] == "4.0.2c-int8")
    assert len(shaders_b) == len(shaders_c) == 1325
    assert shaders_b == shaders_c
    report = (root / "STATIC_ANALYSIS.md").read_text(encoding="utf-8")
    for heading in ("Executive summary", "Inventory and provenance", "Shader packaging and inventory",
                    "Published 4.0.2 source vs 4.0.2b", "Original 4.0.2 INT8 vs 4.0.2b",
                    "4.0.2b vs 4.0.2c", "4.0.2b vs official 4.1.1", "Same graph or not?",
                    "Uncertainties and static-analysis limits", "Next highest-value experiment", "Reproduction"):
        assert heading in report
    result = {
        "status": "ok", "dlls": len(metadata), "containers": len(inventory),
        "unique_container_hashes": len({row["sha256"] for row in inventory}),
        "dxc_dumps": len({row["dxc_dump_path"] for row in inventory}),
        "source_build_samples_b": len(source_build_b),
        "source_build_exact_matches_b": sum(bool(row["dll_offsets"]) for row in source_build_b),
        "source_build_samples_original": len(source_build_original),
        "source_build_exact_matches_original": sum(bool(row["dll_offsets"]) for row in source_build_original),
        "source_post_samples_each": len(source_post_original),
        "source_post_exact_matches_original": sum(bool(row["dll_offsets"]) for row in source_post_original),
        "source_post_exact_matches_b": sum(bool(row["dll_offsets"]) for row in source_post_b),
        "402b_402c_shader_multiset_equal": shaders_b == shaders_c,
    }
    (root / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
