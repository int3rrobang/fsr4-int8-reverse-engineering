#!/usr/bin/env python3
"""Build a replay state from validated PIX whole-resource and raw-buffer exports."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def copy_range(source: Path, offset: int, target: Path) -> None:
    with source.open("rb") as src, target.open("wb") as dst:
        src.seek(offset)
        shutil.copyfileobj(src, dst, 1024 * 1024)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--state-template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    validation_path, template_path, out = (args.validation_manifest.resolve(), args.state_template.resolve(), args.out.resolve())
    if out.exists():
        raise SystemExit(f"Refusing to overwrite derived output: {out}")
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    template = json.loads(template_path.read_text(encoding="utf-8"))
    exports = Path(validation["provenance"]["exports_directory"])
    try:
        from capture_paths import require_path
        require_path(exports, "validation exports_directory")
    except ImportError:
        pass
    except FileNotFoundError as e:
        raise SystemExit(f"error: {e}")
    if not validation["provenance"]["expected_files_present"]:
        raise SystemExit("PIX export inventory is incomplete")
    if not validation["csv_validation"]["pre"]["matches_raw"]:
        raise SystemExit("u11 pre CSV does not validate against raw export")

    out.mkdir(parents=True)
    payload_dir = out / "payloads"
    payload_dir.mkdir()
    dds_pre = {
        15664: "t2_pre_4664.dds", 15711: "t3_pre_4664.dds", 15736: "t1_pre_4664.dds",
        25994: "t4_pre_4664.dds", 25995: "t17_pre_4664.dds", 25997: "t0_pre_4664.dds",
        25998: "u3_pre_4664.dds",
    }
    dds_post = {25998: "u3_post_4664.dds"}
    filenames: dict[tuple[int, str], str] = {}
    for resource, filename in dds_pre.items():
        target = payload_dir / f"pre_{resource}.bin"
        copy_range(exports / filename, validation["dds"][filename]["payload_offset"], target)
        filenames[(resource, "pre")] = str(target.relative_to(out)).replace("\\", "/")
    for resource, filename in dds_post.items():
        target = payload_dir / f"post_{resource}.bin"
        copy_range(exports / filename, validation["dds"][filename]["payload_offset"], target)
        filenames[(resource, "post")] = str(target.relative_to(out)).replace("\\", "/")
    for state in ("pre", "post"):
        target = payload_dir / f"{state}_25999.bin"
        shutil.copyfile(exports / f"u11_{state}_4664.bin", target)
        filenames[(25999, state)] = str(target.relative_to(out)).replace("\\", "/")

    cbv = bytearray(819200)
    cbv1_raw = (exports / "cbv1_pre_4664.bin").read_bytes()
    if len(cbv1_raw) != len(cbv) - 321024:
        raise SystemExit("CBV1 PIX export does not span the declared ring-buffer tail")
    cbv[321024:] = cbv1_raw
    cbv_path = payload_dir / "pre_26026.bin"
    cbv_path.write_bytes(cbv)
    filenames[(26026, "pre")] = str(cbv_path.relative_to(out)).replace("\\", "/")

    template_parent = template_path.parent
    for resource in template["resources"]:
        key = (resource["id"], resource["phase"])
        if key in filenames:
            continue
        source = template_parent / resource["filename"]
        target = payload_dir / f"{resource['phase']}_{resource['id']}.bin"
        shutil.copyfile(source, target)
        filenames[key] = str(target.relative_to(out)).replace("\\", "/")

    state = template
    state["provenance"] = {
        "kind": "capture-export",
        "capture_exports": str(exports),
        "capture_root": str(exports.parent),
        "validation_manifest": str(validation_path),
        "method": "DDS payload extraction plus raw buffer export; no CSV data is used by replay",
        "global_id": validation["global_id"],
        "command_list": validation["command_list_object"],
        "limitations": {"u11_post_csv": "five uint32 words differ from raw Save Raw Data export; raw BIN is canonical", "resource_26025": "retained from static materialized capture setup because it was not directly exported by PIX and is not listed among Gather Accessed Resources"},
    }
    state["pre_pass"] = {"global_id": validation["global_id"], "command_list": validation["command_list_object"], "capture_export": True}
    hashes = {}
    for resource in state["resources"]:
        key = (resource["id"], resource["phase"])
        resource["filename"] = filenames[key]
        data = out / resource["filename"]
        hashes[f"{resource['phase']}:{resource['id']}"] = {"filename": resource["filename"], "sha256": sha256(data), "size": data.stat().st_size}
    state["payload_hashes"] = hashes
    (out / "pre_state_capture_export_manifest.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(out / "pre_state_capture_export_manifest.json")


if __name__ == "__main__":
    main()
