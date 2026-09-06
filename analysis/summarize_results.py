#!/usr/bin/env python3
"""Generate compact machine-readable summaries from the full static inventory."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def counter_json(counter: Counter) -> dict:
    return {str(k): v for k, v in sorted(counter.items(), key=lambda item: str(item[0]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", type=Path, default=Path("analysis"))
    ap.add_argument("--out", type=Path, default=Path("analysis/comparison_summary.json"))
    args = ap.parse_args()
    inventory = json.loads((args.analysis_dir / "shader_inventory.json").read_text(encoding="utf-8"))
    metadata = json.loads((args.analysis_dir / "dll_metadata.json").read_text(encoding="utf-8"))
    source = json.loads((args.analysis_dir / "source_model_inventory.json").read_text(encoding="utf-8"))
    source_build_path = args.analysis_dir / "source_build_matches.json"
    source_build = json.loads(source_build_path.read_text(encoding="utf-8")) if source_build_path.exists() else []

    labels = [m["label"] for m in metadata]
    by_source = {label: [r for r in inventory if r["source"] == label] for label in labels}
    summary = {"dlls": {}, "pairwise_exact_shader_intersections": {}, "initializer_matches": [],
               "source_build_sample": source_build}
    for label, rows in by_source.items():
        model_rows = [r for r in rows if r.get("entry_point") and "fsr4_model" in r["entry_point"]]
        entry_groups = defaultdict(list)
        for row in model_rows:
            entry_groups[row["entry_point"]].append(row)
        entries = {}
        for entry, group in sorted(entry_groups.items()):
            variants = Counter()
            for row in group:
                ops = row.get("operations", {})
                key = ("x".join(map(str, row.get("numthreads") or [])),
                       ops.get("dot4add_i8packed", 0), ops.get("dot4add_u8packed", 0),
                       row.get("blob_size"), tuple(sorted(row.get("resource_counts", {}).items())))
                variants[str(key)] += 1
            entries[entry] = {
                "count": len(group),
                "dot4add_i8packed_total": sum(r.get("operations", {}).get("dot4add_i8packed", 0) for r in group),
                "dot4add_u8packed_total": sum(r.get("operations", {}).get("dot4add_u8packed", 0) for r in group),
                "rough_ir_instruction_total": sum(r.get("rough_ir_instruction_count") or 0 for r in group),
                "variants": counter_json(variants),
            }
        summary["dlls"][label] = {
            "container_count": len(rows), "unique_container_hashes": len({r["sha256"] for r in rows}),
            "shader_models": counter_json(Counter(r.get("shader_model") for r in rows)),
            "thread_groups": counter_json(Counter("x".join(map(str, r.get("numthreads") or [])) for r in rows)),
            "compiler_idents": counter_json(Counter(r.get("compiler_ident") for r in rows)),
            "container_part_layouts": counter_json(Counter(",".join(p["fourcc"] for p in r["parts"]) for r in rows)),
            "dot4_shader_count": sum((r.get("operations", {}).get("dot4add_i8packed", 0) +
                                       r.get("operations", {}).get("dot4add_u8packed", 0)) > 0 for r in rows),
            "dot4add_i8packed_total": sum(r.get("operations", {}).get("dot4add_i8packed", 0) for r in rows),
            "dot4add_u8packed_total": sum(r.get("operations", {}).get("dot4add_u8packed", 0) for r in rows),
            "model_shader_count": len(model_rows), "model_entries": entries,
        }

    hashes = {label: {r["sha256"] for r in rows} for label, rows in by_source.items()}
    for i, left in enumerate(labels):
        for right in labels[i + 1:]:
            summary["pairwise_exact_shader_intersections"][f"{left} :: {right}"] = len(hashes[left] & hashes[right])

    dll_bytes = {m["label"]: Path(m["path"]).read_bytes() for m in metadata}
    for init in source["initializers"]:
        path = Path(init["path"])
        blob = path.read_bytes()
        summary["initializer_matches"].append({
            "path": str(path), "size": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
            "offsets": {label: data.find(blob) for label, data in dll_bytes.items()},
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"dlls": len(labels), "initializer_blobs": len(summary["initializer_matches"]),
                      "source_samples": len(source_build)}, indent=2))


if __name__ == "__main__":
    main()
