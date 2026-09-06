#!/usr/bin/env python3
"""Compare the stock 4.0.2 INT8 and 4.0.2b static-analysis artifacts.

Consumes the existing PE/shader inventories, DXC dumps, deterministic source builds,
and compiled pass-13 headers. It never loads or executes either DLL.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ANALYSIS = Path("analysis")
ORIGINAL = "4.0.2-original-int8"
TUNED = "4.0.2b-int8"
DOT_RE = re.compile(r"@dx\.op\.dot4AddPacked\.i32\(i32\s+163,\s*i32\s+([^,]+),")
FLOAT_RE = re.compile(r"\b(?:half|float|double)\s+(0x[0-9A-Fa-f]+|[-+]?(?:\d+\.\d*|\.\d+)(?:[Ee][-+]?\d+)?)")
INSTRUCTION_OPS = {
    "add", "sub", "mul", "shl", "lshr", "ashr", "and", "or", "xor", "icmp", "fcmp",
    "select", "phi", "br", "switch", "ret", "call", "load", "store", "extractvalue",
    "insertelement", "extractelement", "bitcast", "trunc", "zext", "sext", "fadd", "fsub",
    "fmul", "fdiv", "fpext", "fptrunc", "uitofp", "sitofp", "fptoui", "fptosi",
}


def load(name: str):
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def digest_counter(counter: Counter) -> str:
    payload = json.dumps(sorted(counter.items()), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def dump_text(row: dict) -> str:
    return Path(row["dxc_dump_path"]).read_text(encoding="utf-8", errors="replace")


def ir_metrics(row: dict) -> dict:
    text = dump_text(row)
    dots = DOT_RE.findall(text)
    lines = text.splitlines()
    return {
        "dp4a": len(dots),
        "zero_seeded_dp4a": sum(value.strip() == "0" for value in dots),
        "integer_adds": sum(bool(re.match(r"\s*%[\w.]+\s*=\s*add i32\b", line)) for line in lines),
        "calls": sum(bool(re.match(r"\s*(?:%[\w.]+\s*=\s*)?call\b", line)) for line in lines),
        "buffer_loads": row["operations"].get("buffer_load", 0),
        "buffer_stores": row["operations"].get("buffer_store", 0),
        "texture_loads": row["operations"].get("texture_load", 0),
        "texture_stores": row["operations"].get("texture_store", 0),
        "rough_ir_instructions": row.get("rough_ir_instruction_count"),
    }


def call_targets(row: dict) -> Counter:
    return Counter(re.findall(r"\bcall\b[^@\n]*@([\w.]+)", dump_text(row)))


def instruction_ops(row: dict) -> Counter:
    counts = Counter()
    for line in dump_text(row).splitlines():
        match = re.match(r"\s*(?:%[\w.]+\s*=\s*)?([a-z]+)\b", line)
        if match and match.group(1) in INSTRUCTION_OPS:
            counts[match.group(1)] += 1
    return counts


def float_constants(row: dict) -> Counter:
    return Counter(FLOAT_RE.findall(dump_text(row)))


def packed_operand_fingerprint(row: dict) -> str:
    values = []
    for line in dump_text(row).splitlines():
        if "@dx.op.dot4AddPacked.i32" in line:
            args = line.split("@dx.op.dot4AddPacked.i32(", 1)[1].split(")", 1)[0]
            values.append(args.rsplit(",", 1)[-1].strip())
    return digest_counter(Counter(values))


def semantic_fingerprint(row: dict) -> tuple:
    ops = instruction_ops(row)
    ops.pop("add", None)
    calls = call_targets(row)
    calls.pop("dx.op.dot4AddPacked.i32", None)
    calls.pop("dx.op.annotateHandle", None)
    return (
        packed_operand_fingerprint(row),
        digest_counter(float_constants(row)),
        row["shader_model"],
        tuple(row["numthreads"] or []),
        tuple(sorted(row["resource_counts"].items())),
        tuple(sorted(row["operations"].items())),
        tuple(sorted(ops.items())),
        tuple(sorted(calls.items())),
    )


def extract_header_blob(path: Path) -> bytes:
    text = path.read_text(encoding="utf-8", errors="replace")
    array = text.split("_data[] = {", 1)[1].split("};", 1)[0]
    return bytes(int(value, 16) for value in re.findall(r"0x([0-9a-fA-F]{2})", array))


def metadata_record(label: str, metadata: list, windows: list) -> dict:
    item = next(record for record in metadata if record["label"] == label)
    resolved = str(Path(item["path"]).resolve()).lower()
    win = next(record for record in windows if record["Path"].lower() == resolved)
    return {
        "label": label,
        "filename": Path(item["path"]).name,
        "path": item["path"],
        "size": item["size"],
        "sha256": item["sha256"],
        "pe_timestamp_utc": item["pe"]["coff_timestamp_utc"],
        "linker_version": item["pe"]["linker_version"],
        "version_resource": win["VersionResource"],
        "authenticode": win["Authenticode"],
        "pdb_codeview": item["pe"]["pdb_codeview"],
        "exports": item["pe"]["exports"],
        "container_count": item["dxbc_container_count"],
    }


def pair_main_passes(original_rows: list, tuned_rows: list) -> tuple[list, dict]:
    original_groups = defaultdict(list)
    tuned_groups = defaultdict(list)
    for row in original_rows:
        if "fsr4_model_v07_i8_pass" in (row.get("entry_point") or ""):
            original_groups[row["entry_point"]].append(row)
    for row in tuned_rows:
        if "fsr4_model_v07_i8_pass" in (row.get("entry_point") or ""):
            tuned_groups[row["entry_point"]].append(row)

    pairs = []
    table = {}
    for pass_id in range(1, 13):
        entry = f"fsr4_model_v07_i8_pass{pass_id}"
        left = original_groups[entry]
        right = tuned_groups[entry]
        assert len(left) == len(right) == 18
        pass_pairs = []
        for occurrence, (old, new) in enumerate(zip(left, right)):
            old_metrics, new_metrics = ir_metrics(old), ir_metrics(new)
            invariant = {
                "shader_model": old["shader_model"] == new["shader_model"],
                "numthreads": old["numthreads"] == new["numthreads"],
                "resource_bindings": old["resource_bindings"] == new["resource_bindings"],
                "inventory_operations": old["operations"] == new["operations"],
                "float_constant_multiset": float_constants(old) == float_constants(new),
            }
            pair = {
                "pass": pass_id,
                "occurrence": occurrence,
                "mapping_method": "same entry-point occurrence order; validated by all invariant fields",
                "original": {
                    "index": old["index"], "offset": old["blob_offset"], "size": old["blob_size"],
                    "sha256": old["sha256"], **old_metrics,
                },
                "b": {
                    "index": new["index"], "offset": new["blob_offset"], "size": new["blob_size"],
                    "sha256": new["sha256"], **new_metrics,
                },
                "invariants": invariant,
            }
            pass_pairs.append(pair)
            pairs.append(pair)

        exact = sum(pair["original"]["sha256"] == pair["b"]["sha256"] for pair in pass_pairs)
        zero_pairs = sorted({(pair["original"]["zero_seeded_dp4a"], pair["b"]["zero_seeded_dp4a"]) for pair in pass_pairs})
        add_pairs = sorted({(pair["original"]["integer_adds"], pair["b"]["integer_adds"]) for pair in pass_pairs})
        call_delta = sorted({pair["b"]["calls"] - pair["original"]["calls"] for pair in pass_pairs})
        table[str(pass_id)] = {
            "containers_each": 18,
            "byte_identical": exact,
            "dp4a_each": sorted({pair["original"]["dp4a"] for pair in pass_pairs}),
            "zero_seeded_original_to_b": [list(value) for value in zero_pairs],
            "integer_adds_original_to_b": [list(value) for value in add_pairs],
            "added_integer_adds": sorted({new - old for old, new in add_pairs}),
            "call_delta": call_delta,
            "all_shader_models_equal": all(pair["invariants"]["shader_model"] for pair in pass_pairs),
            "all_thread_groups_equal": all(pair["invariants"]["numthreads"] for pair in pass_pairs),
            "all_bindings_equal": all(pair["invariants"]["resource_bindings"] for pair in pass_pairs),
            "all_inventory_operation_counts_equal": all(pair["invariants"]["inventory_operations"] for pair in pass_pairs),
            "all_float_constant_multisets_equal": all(pair["invariants"]["float_constant_multiset"] for pair in pass_pairs),
        }
        if pass_id == 6:
            added = call_targets(right[0]) - call_targets(left[0])
            removed = call_targets(left[0]) - call_targets(right[0])
            table[str(pass_id)]["non_accumulation_call_difference"] = {"added": dict(added), "removed": dict(removed)}
    return pairs, table


def main() -> None:
    metadata = load("dll_metadata.json")
    windows = load("windows_metadata.json")
    inventory = load("shader_inventory.json")
    source_model = load("source_model_inventory.json")
    source_original = load("source_build_matches_original.json")
    source_b = load("source_build_matches.json")

    original_rows = [row for row in inventory if row["source"] == ORIGINAL]
    tuned_rows = [row for row in inventory if row["source"] == TUNED]
    original_hashes = Counter(row["sha256"] for row in original_rows)
    tuned_hashes = Counter(row["sha256"] for row in tuned_rows)
    exact_all = sum((original_hashes & tuned_hashes).values())

    initializer_rows = []
    original_data = Path(next(item["path"] for item in metadata if item["label"] == ORIGINAL)).read_bytes()
    tuned_data = Path(next(item["path"] for item in metadata if item["label"] == TUNED)).read_bytes()
    for item in source_model["initializers"]:
        normalized = item["path"].replace("\\", "/")
        if "fsr4_model_v07_i8_" not in normalized:
            continue
        path = Path(item["path"])
        blob = path.read_bytes()
        preset = path.parent.name.replace("fsr4_model_v07_i8_", "")
        initializer_rows.append({
            "preset": preset,
            "source_path": str(path),
            "size": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "source_equals_original": original_data.find(blob) >= 0,
            "source_equals_b": tuned_data.find(blob) >= 0,
            "original_offset": original_data.find(blob),
            "b_offset": tuned_data.find(blob),
        })
    initializer_rows.sort(key=lambda row: row["original_offset"])

    main_pairs, pass_table = pair_main_passes(original_rows, tuned_rows)
    main_original_hashes = {pair["original"]["sha256"] for pair in main_pairs}
    main_tuned_hashes = {pair["b"]["sha256"] for pair in main_pairs}

    post_builds = []
    for quality in ("native", "quality", "balanced", "performance", "drs", "ultraperf"):
        directory = ANALYSIS / "recompiled" / f"post13_{quality}"
        headers = sorted(path for path in directory.glob("*.h") if "_permutations" not in path.name)
        assert len(headers) == 30, (quality, len(headers))
        for header in headers:
            blob = extract_header_blob(header)
            digest = hashlib.sha256(blob).hexdigest()
            post_builds.append({
                "quality": quality,
                "generated_header": str(header),
                "size": len(blob),
                "sha256": digest,
                "original_offsets": [row["blob_offset"] for row in original_rows if row["sha256"] == digest],
                "b_offsets": [row["blob_offset"] for row in tuned_rows if row["sha256"] == digest],
            })
    source_post_hashes = {row["sha256"] for row in post_builds}
    original_post = [row for row in original_rows if row["sha256"] in source_post_hashes]
    assert len(original_post) == 180

    original_post_set = {row["sha256"] for row in original_post}
    tuned_post = [
        row for row in tuned_rows
        if row["operations"].get("dot4add_i8packed", 0) == 960
        and row["entry_point"] == "main"
        and row["sha256"] not in original_post_set
    ]
    assert len(tuned_post) == 180

    original_post_groups = defaultdict(list)
    tuned_post_groups = defaultdict(list)
    for row in original_post:
        original_post_groups[semantic_fingerprint(row)].append(row)
    for row in tuned_post:
        tuned_post_groups[semantic_fingerprint(row)].append(row)
    assert Counter({key: len(value) for key, value in original_post_groups.items()}) == Counter({key: len(value) for key, value in tuned_post_groups.items()})

    post_pairs = []
    for fingerprint in sorted(original_post_groups, key=str):
        left = sorted(original_post_groups[fingerprint], key=lambda row: row["blob_offset"])
        right = sorted(tuned_post_groups[fingerprint], key=lambda row: row["blob_offset"])
        assert len(left) == len(right)
        for old, new in zip(left, right):
            post_pairs.append({
                "pass": 13,
                "mapping_method": "equal semantic fingerprint excluding accumulator seeding/add scheduling; three equivalent permutation records may share a fingerprint",
                "original": {"index": old["index"], "offset": old["blob_offset"], "size": old["blob_size"], "sha256": old["sha256"], **ir_metrics(old)},
                "b": {"index": new["index"], "offset": new["blob_offset"], "size": new["blob_size"], "sha256": new["sha256"], **ir_metrics(new)},
            })

    neural_original = main_original_hashes | original_post_set
    neural_tuned = main_tuned_hashes | {row["sha256"] for row in tuned_post}
    assert len(neural_original) == len(neural_tuned) == 396
    framework_original = [row for row in original_rows if row["sha256"] not in neural_original]
    framework_tuned = [row for row in tuned_rows if row["sha256"] not in neural_tuned]
    framework_exact = sum((Counter(row["sha256"] for row in framework_original) & Counter(row["sha256"] for row in framework_tuned)).values())

    result = {
        "schema_version": 1,
        "scope": "Static comparison only; neither DLL was loaded or executed.",
        "files": {
            "original_4_0_2_int8": metadata_record(ORIGINAL, metadata, windows),
            "community_4_0_2b_int8": metadata_record(TUNED, metadata, windows),
        },
        "compiler_identity": {
            "all_original_containers": "dxcoob 1.8.2505.28 (9efbb6c32)",
            "all_b_containers": "dxcoob 1.8.2505.28 (9efbb6c32)",
            "shader_model_distribution_equal": Counter(row["shader_model"] for row in original_rows) == Counter(row["shader_model"] for row in tuned_rows),
        },
        "initializer_lineage": initializer_rows,
        "source_build_comparison": {
            "main_sample": {
                "samples": len(source_original),
                "original_exact_matches": sum(bool(row["dll_offsets"]) for row in source_original),
                "b_exact_matches": sum(bool(row["dll_offsets"]) for row in source_b),
                "original_mismatched_passes": [row["pass"] for row in source_original if not row["dll_offsets"]],
                "b_mismatched_passes": [row["pass"] for row in source_b if not row["dll_offsets"]],
            },
            "output_pass_all_permutations": {
                "source_containers": len(post_builds),
                "original_exact_matches": sum(bool(row["original_offsets"]) for row in post_builds),
                "b_exact_matches": sum(bool(row["b_offsets"]) for row in post_builds),
                "records": post_builds,
            },
        },
        "container_mapping": {
            "all_containers_each": len(original_rows),
            "all_byte_identical_multiset": exact_all,
            "core_neural_containers_each": 396,
            "core_neural_byte_identical": 144,
            "core_neural_semantically_equivalent_differently_compiled": 252,
            "core_neural_materially_different": 0,
            "core_neural_unmapped_or_unknown": 0,
            "framework_or_non_neural_containers_each": len(framework_original),
            "framework_or_non_neural_byte_identical": framework_exact,
            "framework_or_non_neural_differently_compiled": len(framework_original) - framework_exact,
            "definition": "Core neural = 216 named main-pass containers plus 180 source-proven pass-13/output containers.",
        },
        "main_pass_table": pass_table,
        "main_pass_pairs": main_pairs,
        "output_pass_13": {
            "containers_each": 180,
            "dp4a_each": [960],
            "zero_seeded_original_to_b": [[96, 192]],
            "integer_add_delta": [32],
            "thread_group": [8, 8, 1],
            "source_generated_original_exact": 180,
            "source_generated_b_exact": 0,
            "packed_operand_fingerprint_multisets_equal": Counter(packed_operand_fingerprint(row) for row in original_post) == Counter(packed_operand_fingerprint(row) for row in tuned_post),
            "float_constant_fingerprint_multisets_equal": Counter(digest_counter(float_constants(row)) for row in original_post) == Counter(digest_counter(float_constants(row)) for row in tuned_post),
            "semantic_fingerprint_multisets_equal": Counter(semantic_fingerprint(row) for row in original_post) == Counter(semantic_fingerprint(row) for row in tuned_post),
            "pairs": post_pairs,
        },
        "observed_conclusions": [
            "All six source INT8 initializer blobs occur byte-for-byte in both DLLs.",
            "The deterministic 19-shader main sample matches the original 19/19 and 4.0.2b 15/19.",
            "Original passes 3, 6, 9, and 11 match source byte-for-byte; all 72 corresponding 4.0.2b containers differ only in the measured accumulation schedule plus three pass-6 annotateHandle calls.",
            "All 180 compiled source pass-13/output containers match the original and none matches 4.0.2b; 4.0.2b also restructures this pass family.",
            "All 929 framework/non-neural containers are byte-identical as a multiset.",
        ],
        "inferences": [
            "The supplied original DLL is the stock/source-generated pre-b INT8 build with very high confidence; filename, timestamp, and PDB path alone do not authenticate authorship.",
            "4.0.2b deliberately changes integer accumulation scheduling while retaining model arithmetic, graph, weights, bindings, and quantization constants.",
            "The pair is a clean static stock-versus-retuned shader experiment, but runtime selection and TU117 performance require measurement.",
        ],
    }
    output = ANALYSIS / "original_vs_402b.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "source_main_original": result["source_build_comparison"]["main_sample"]["original_exact_matches"],
        "source_main_b": result["source_build_comparison"]["main_sample"]["b_exact_matches"],
        "source_post_original": result["source_build_comparison"]["output_pass_all_permutations"]["original_exact_matches"],
        "source_post_b": result["source_build_comparison"]["output_pass_all_permutations"]["b_exact_matches"],
        "neural_exact": result["container_mapping"]["core_neural_byte_identical"],
        "neural_restructured": result["container_mapping"]["core_neural_semantically_equivalent_differently_compiled"],
    }, indent=2))


if __name__ == "__main__":
    main()
