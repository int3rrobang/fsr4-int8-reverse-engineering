#!/usr/bin/env python3
"""Run isolated capture-export PRE baseline trials and retain exact outputs."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import hashlib
from datetime import UTC, datetime
from pathlib import Path

MISMATCH = re.compile(r"mismatches=(\d+)")
RESOURCE = re.compile(r"post resource (\d+) mismatches (\d+) first (\d+)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--shader", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--u3-post", type=Path, action="append", required=True)
    parser.add_argument("--u11-post", type=Path, action="append", required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--debug-layer", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"Refusing to overwrite trial output: {out}")
    out.mkdir(parents=True)
    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def compare(expected: bytes, actual: bytes) -> list[dict]:
        return [{"offset": offset, "expected": left, "actual": right} for offset, (left, right) in enumerate(zip(expected, actual)) if left != right]

    u3_oracles = {path.name: path.read_bytes()[128:] for path in args.u3_post}
    u11_oracles = {path.name: path.read_bytes() for path in args.u11_post}
    if len({len(data) for data in u3_oracles.values()}) != 1 or len({len(data) for data in u11_oracles.values()}) != 1:
        raise RuntimeError("oracle sizes disagree")
    results = []
    command = [str(args.exe.resolve()), "micro", "pre", "--shader", str(args.shader), "--pix-contract", str(args.contract), "--pix-state-manifest", str(args.state), "--warmup", "1", "--iterations", "1"]
    run_dir = out / "current"
    run_dir.mkdir()
    for index in range(args.trials):
        env = os.environ.copy()
        env["FSR4BENCH_PIX_DUMP_DIR"] = str(run_dir)
        if args.debug_layer:
            env["FSR4BENCH_D3D12_DEBUG"] = "1"
        completed = subprocess.run(command, capture_output=True, text=True, env=env)
        text = completed.stdout + completed.stderr
        if completed.returncode not in (0, 2):
            raise RuntimeError(f"trial {index + 1} exited {completed.returncode}:\n{text[-2000:]}")
        u3_actual = (run_dir / "post_25998.bin").read_bytes()
        u11_actual = (run_dir / "post_25999.bin").read_bytes()
        if len(u3_actual) != len(next(iter(u3_oracles.values()))) or len(u11_actual) != len(next(iter(u11_oracles.values()))):
            raise RuntimeError(f"trial {index + 1} output size mismatch")
        total = [int(value) for value in MISMATCH.findall(text)]
        resources = [{"resource": int(resource), "mismatches": int(count), "first_offset": int(offset)} for resource, count, offset in RESOURCE.findall(text)]
        results.append({
            "trial": index + 1, "exit_code": completed.returncode,
            "reported_total_mismatches": total[-1] if total else None,
            "reported_resources": resources,
            "u3_sha256": digest(u3_actual), "u11_sha256": digest(u11_actual),
            "u3_vs_post": {name: compare(expected, u3_actual) for name, expected in u3_oracles.items()},
            "u11_vs_post": {name: compare(expected, u11_actual) for name, expected in u11_oracles.items()},
        })
    (out / "runs.json").write_text(json.dumps({"schema_version": "1.0.0", "generated_at": datetime.now(UTC).isoformat(), "command": command, "trials": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
