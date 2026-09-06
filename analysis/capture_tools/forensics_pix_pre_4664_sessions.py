#!/usr/bin/env python3
"""Analyze same-session versus fresh-session PIX POST exports at Global ID 4664."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from datetime import UTC, datetime
from pathlib import Path

from validate_pix_pre_fixture import dds_metadata

U3_NAMES = ["u3_post_same1.dds", "u3_post_same2.dds"] + [f"u3_post_r{i}.dds" for i in range(1, 6)]
U11_NAMES = ["u11_post_same1.bin", "u11_post_same2.bin"] + [f"u11_post_r{i}.bin" for i in range(1, 6)]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pairwise(data: dict[str, bytes]) -> dict:
    result = {}
    names = list(data)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            differing = [offset for offset, (a, b) in enumerate(zip(data[left], data[right])) if a != b]
            result[f"{left} :: {right}"] = {"equal": not differing, "different_byte_count": len(differing), "first_offsets": differing[:16]}
    return result


def raw_matrix(data: dict[str, bytes], width: int | None = None) -> list[dict]:
    unit = 2 if width else 4
    locations = []
    for index in range(len(next(iter(data.values()))) // unit):
        offset = index * unit
        values = {name: struct.unpack_from("<H" if unit == 2 else "<I", blob, offset)[0] for name, blob in data.items()}
        if len(set(values.values())) == 1:
            continue
        if unit == 2:
            pixel, component = divmod(index, 4)
            locations.append({"payload_byte_offset": offset, "pixel": pixel, "x": pixel % width, "y": pixel // width, "component": "RGBA"[component], "uint16": values, "float16": {name: struct.unpack("<e", struct.pack("<H", value))[0] for name, value in values.items()}})
        else:
            locations.append({"uint32_index": index, "byte_offset": offset, "uint32": values})
    return locations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--prior-forensics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exports, out = args.exports.resolve(), args.out.resolve()
    target = out / "pix_pre_4664_session_forensics.json"
    if target.exists():
        raise SystemExit(f"Refusing to overwrite: {target}")
    files = [exports / name for name in U3_NAMES + U11_NAMES]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing experiment exports: {missing}")
    u3_meta = {path.name: dds_metadata(path) for path in files if path.suffix.lower() == ".dds"}
    u3 = {name: (exports / name).read_bytes()[u3_meta[name]["payload_offset"]:] for name in U3_NAMES}
    u11 = {name: (exports / name).read_bytes() for name in U11_NAMES}
    prior = json.loads(args.prior_forensics.read_text(encoding="utf-8"))
    prior_u3_matrix = prior["u3"]["observation_matrix"]
    prior_both = [entry for entry in prior_u3_matrix if entry["uint16"]["u3_replay"] != entry["uint16"]["u3_post_original"] and entry["uint16"]["u3_replay"] != entry["uint16"]["u3_post_repeat"]]
    replay_values = {entry["payload_byte_offset"]: entry["uint16"]["u3_replay"] for entry in prior_both}
    u3_replay_matches = [{"payload_byte_offset": offset, "replay_uint16": value, "observations_matching_replay": [name for name, blob in u3.items() if struct.unpack_from("<H", blob, offset)[0] == value]} for offset, value in replay_values.items()]
    prior_u11_matrix = {entry["uint32_index"]: entry for entry in prior["u11"]["observation_matrix"]}
    old_variable_words = {entry["uint32_index"] for entry in prior_u11_matrix.values() if entry["uint32"]["u11_post_original"] != entry["uint32"]["u11_post_repeat"]}
    old_csv_words = {entry["uint32_index"] for entry in prior["u11"]["original_csv_vs_bin_differences"]}
    replay_residual_words = {entry["uint32_index"] for entry in prior_u11_matrix.values() if entry["uint32"]["u11_replay"] != entry["uint32"]["u11_post_original"]}
    special = prior_u11_matrix[1035346]
    replay_word = special["uint32"]["u11_replay"]
    special_values = {name: struct.unpack_from("<I", blob, 1035346 * 4)[0] for name, blob in u11.items()}
    u11_locations = raw_matrix(u11)
    new_words = {entry["uint32_index"] for entry in u11_locations}
    result = {
        "schema_version": "1.0.0", "generated_at": datetime.now(UTC).isoformat(),
        "experiment": {
            "exports_directory": str(exports),
            "protocol": "same1/same2 exported consecutively from one fixed materialized event state with no navigation or replay between exports; before every r-series capture (r1..r5) the operator switched to another PIX event and returned to Global ID 4664, deliberately inducing a replay/re-materialization before each export; one full PIX restart preceded the r series",
            "fixed_state_observations": U3_NAMES[:2],
            "replay_triggered_observations": U3_NAMES[2:],
        },
        "u3": {
            "observations": [{"filename": name, "file_sha256": digest((exports / name).read_bytes()), "payload_sha256": digest(u3[name]), "dds": u3_meta[name]} for name in U3_NAMES],
            "pairwise_payload": pairwise(u3), "session_a_deterministic": u3[U3_NAMES[0]] == u3[U3_NAMES[1]], "session_b_deterministic": len({digest(u3[name]) for name in U3_NAMES[2:]}) == 1,
            "variable_components": raw_matrix(u3, 1920),
            "previous_both_post_mismatch_component_count": len(prior_both),
            "previous_both_post_components_matching_replay": [entry for entry in u3_replay_matches if entry["observations_matching_replay"]],
        },
        "u11": {
            "observations": [{"filename": name, "sha256": digest(u11[name]), "size": len(u11[name])} for name in U11_NAMES],
            "pairwise": pairwise(u11), "session_a_deterministic": u11[U11_NAMES[0]] == u11[U11_NAMES[1]], "session_b_deterministic": len({digest(u11[name]) for name in U11_NAMES[2:]}) == 1,
            "variable_words": u11_locations,
            "correlation": {"variable_word_count": len(new_words), "with_prior_csv_anomaly": sorted(new_words & old_csv_words), "with_prior_pix_variability": sorted(new_words & old_variable_words), "with_replay_vs_original_residual": sorted(new_words & replay_residual_words), "new_outside_prior_pix_variability": sorted(new_words - old_variable_words)},
            "word_1035346": {"byte_offset": 4141384, "prior": special, "new_observations": special_values, "any_new_matches_replay": any(value == replay_word for value in special_values.values())},
        },
    }
    result["classification"] = {
        "session_a_internally_deterministic": result["u3"]["session_a_deterministic"] and result["u11"]["session_a_deterministic"],
        "session_b_internally_deterministic": result["u3"]["session_b_deterministic"] and result["u11"]["session_b_deterministic"],
        "u3_new_observation_matches_any_prior_both_post_replay_component": bool(result["u3"]["previous_both_post_components_matching_replay"]),
        "u11_new_observation_matches_replay_word_1035346": result["u11"]["word_1035346"]["any_new_matches_replay"],
    }
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
