#!/usr/bin/env python3
"""Extract large .rdata regions not covered by validated DXBC containers.

These are candidate initializer/table regions, not asserted per-model blob boundaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    size = len(data)
    return -sum((n / size) * math.log2(n / size) for n in counts.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", type=Path, default=Path("analysis"))
    ap.add_argument("--minimum-size", type=int, default=65536)
    args = ap.parse_args()
    metadata = json.loads((args.analysis_dir / "dll_metadata.json").read_text(encoding="utf-8"))
    inventory = json.loads((args.analysis_dir / "shader_inventory.json").read_text(encoding="utf-8"))
    output_dir = args.analysis_dir / "nonshader_regions"
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for dll in metadata:
        label = dll["label"]
        data = Path(dll["path"]).read_bytes()
        rdata = next(section for section in dll["pe"]["sections"] if section["name"] == ".rdata")
        start, end = rdata["raw_offset"], rdata["raw_offset"] + rdata["raw_size"]
        covered = sorted((row["blob_offset"], row["blob_offset"] + row["blob_size"])
                         for row in inventory if row["source"] == label)
        merged = []
        for left, right in covered:
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
        cursor = start
        gaps = []
        for left, right in merged:
            if left > cursor:
                gaps.append((cursor, left))
            cursor = max(cursor, right)
        if cursor < end:
            gaps.append((cursor, end))
        for index, (left, right) in enumerate((g for g in gaps if g[1] - g[0] >= args.minimum_size)):
            blob = data[left:right]
            digest = hashlib.sha256(blob).hexdigest()
            out = output_dir / f"{label}_{index:02d}_{left:08x}_{len(blob)}_{digest[:16]}.bin"
            out.write_bytes(blob)
            records.append({"source": label, "offset": left, "size": len(blob), "sha256": digest,
                            "shannon_entropy_bits_per_byte": entropy(blob),
                            "zero_byte_fraction": blob.count(0) / len(blob), "path": str(out),
                            "classification": "candidate initializer/table region; boundaries unproven"})
    (args.analysis_dir / "nonshader_regions.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps({"regions": len(records), "bytes": sum(r["size"] for r in records)}, indent=2))


if __name__ == "__main__":
    main()
