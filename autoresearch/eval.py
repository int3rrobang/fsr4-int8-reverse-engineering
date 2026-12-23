#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile and evaluate autoresearch pass-chain templates."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
PUBLIC_ROOT = HERE.parent.parent
sys.path.insert(0, str(PUBLIC_ROOT / "provider" / "scripts"))
import dxc_cache  # noqa: E402

FIXTURES = {"real": "u11_real_pre.bin", "synth_seed42": "u11_synth_seed42.bin", "synth_zero": "u11_synth_zero.bin"}


class FileLock:
    def __init__(self, path: Path, timeout_s: float = 600.0):
        self.path = path
        self.timeout_s = timeout_s
        self.file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        if os.name == "nt":
            import msvcrt
            deadline = time.monotonic() + self.timeout_s
            while True:
                self.file.seek(0)
                try:
                    msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        self.file.close()
                        raise TimeoutError(f"timed out waiting for lock {self.path} after {self.timeout_s}s")
                    time.sleep(0.25)
        else:
            import fcntl
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *_exc):
        if os.name == "nt":
            import msvcrt
            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        self.file.close()


def _json_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, dict) or data.get("schema") != "autoresearch_chain_template_v1":
        raise ValueError(f"unsupported chain template schema: {path}")
    if not isinstance(data.get("passes"), list) or not data["passes"]:
        raise ValueError(f"template has no passes: {path}")
    return data


def _compile_template(template_path: Path, dxc: str, cache_dir: Path, out_dir: Path,
                      vega_mode: str | None) -> tuple[dict[str, Any], int, int]:
    template = _json_file(template_path)
    jobs = []
    updated = json.loads(json.dumps(template))
    for index, item in enumerate(updated["passes"]):
        if not isinstance(item, dict):
            raise ValueError(f"pass {index} is not an object")
        for key in ("name", "hlsl", "entry", "profile", "root", "dispatch"):
            if key not in item:
                raise ValueError(f"pass {index} missing {key}")
        src = (PUBLIC_ROOT / item["hlsl"]).resolve()
        if not src.is_file():
            raise ValueError(f"shader source does not exist: {item['hlsl']}")
        args = ["-T", str(item["profile"]), "-E", str(item["entry"]), "-O3"]
        for define in item.get("defines", []):
            args.append("-D" + str(define))
        if item.get("enable_16bit_types"):
            args.append("-enable-16bit-types")
        if vega_mode and item.get("has_dot4"):
            if vega_mode == "dyn":
                args += ["-DFSR4_VEGA_DOT4_DYN=1", "-I", str(PUBLIC_ROOT / "provider/shaders")]
            else:
                args += ["-DFSR4_VEGA_FP16_DOT4=1", "-enable-16bit-types", "-I", str(PUBLIC_ROOT / "provider/shaders")]
        out = out_dir / f"{index:02d}_{item['name']}.dxbc"
        jobs.append(dxc_cache.CompileJob(
            key=index, src=src, args=tuple(args), out=out,
            verify_vega=bool(vega_mode and item.get("has_dot4")), label=str(item["name"]),
        ))
        item["dxbc"] = str(out.resolve())
    compiled, hits, fresh = dxc_cache.compile_batch(jobs, dxc=dxc, cache_dir=cache_dir)
    del compiled
    updated["source_template"] = str(template_path.resolve())
    return updated, hits, fresh


def _lock_path(value: str | None) -> Path:
    if value:
        return Path(value).expanduser().resolve()
    candidates = [PUBLIC_ROOT.parent / "bench/.gpu-benchmark.lock", HERE.parent / ".gpu.lock"]
    return next((p for p in candidates if p.exists()), candidates[-1])


def _materialize_chain(compiled_tpl: dict[str, Any], fixtures_dir: Path, fixture_name: str,
                       t18_name: str = "t18_lite_std.bin", cbv0_name: str = "cbv0_1080.bin") -> dict[str, Any]:
    out = json.loads(json.dumps(compiled_tpl))
    t18_sel = out.get("t18_fixture") or t18_name
    t18_path = Path(t18_sel)
    if not t18_path.is_absolute():
        cand_in_fix = fixtures_dir / t18_path
        t18_path = cand_in_fix if cand_in_fix.is_file() else (PUBLIC_ROOT / t18_path)
    out["t18_bin"] = str(t18_path.resolve())
    out["cbv0_bin"] = str((fixtures_dir / cbv0_name).resolve())
    out["u11_init_bin"] = str((fixtures_dir / fixture_name).resolve())
    return out


def _bench(exe: Path, baseline: Path, candidate: Path | None,
           args: argparse.Namespace, lock_path: Path) -> dict[str, Any]:
    cmd = [str(exe), "--chain", str(baseline),
           "--warmup", str(args.warmup), "--iters", str(args.iters), "--pairs", str(args.pairs),
           "--flush-mb", str(args.flush_mb)]
    if candidate:
        cmd += ["--chain-b", str(candidate)]
    if args.stable_power:
        cmd.append("--stable-power")
    if args.correctness_only:
        cmd.append("--correctness-only")
    with FileLock(lock_path):
        proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"chain_bench failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"chain_bench did not emit JSON: {proc.stdout[-2000:]}") from exc
    if not isinstance(result, dict) or result.get("schema") != "chain_bench_v1":
        raise RuntimeError("chain_bench returned an unsupported JSON schema")
    return result


def _verdict(result: dict[str, Any], track: str, min_psnr: float,
             candidate: bool, correctness_only: bool) -> str:
    if not candidate:
        return "BASELINE_PROFILE"
    corr = result.get("correctness") or {}
    mismatch = corr.get("mismatch_bytes")
    psnr = corr.get("psnr_db")
    if track == "EXACT" and mismatch is not None and mismatch > 0:
        return "REJECT_INCORRECT"
    if track == "APPROX_FAST" and psnr is not None and psnr < min_psnr:
        return "REJECT_INCORRECT"
    if correctness_only:
        return "PASS_CORRECTNESS_ONLY"
    ab = result.get("ab_summary") or {}
    speedup = ab.get("speedup_pct")
    paired_t = ab.get("paired_t_stat")
    if not isinstance(speedup, (int, float)) or not isinstance(paired_t, (int, float)):
        return "REJECT_NOISE"
    if speedup >= 1.0 and paired_t <= -2.5:
        return "KEEP_EXACT" if track == "EXACT" else "KEEP_APPROX"
    if speedup <= -1.0 and paired_t >= 2.5:
        return "REJECT_SLOWER"
    return "REJECT_NOISE"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path)
    ap.add_argument("--fixtures-dir", type=Path, required=True)
    ap.add_argument("--fixture", choices=FIXTURES, default="real")
    ap.add_argument("--chain-bench", type=Path, default=HERE.parent / "chain_bench/build/Release/chain_bench.exe")
    ap.add_argument("--dxc", default=None)
    ap.add_argument("--rga", default=None)
    ap.add_argument("--vega-fix", action="store_true")
    ap.add_argument("--vega-fp16", action="store_true")
    ap.add_argument("--track", choices=("EXACT", "APPROX_FAST"))
    ap.add_argument("--min-psnr-db", type=float, default=40.0)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--flush-mb", type=int, default=0)
    ap.add_argument("--stable-power", action="store_true")
    ap.add_argument("--correctness-only", action="store_true")
    ap.add_argument("--lock-file")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--note")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    try:
        if args.vega_fix and args.vega_fp16:
            raise ValueError("--vega-fix and --vega-fp16 cannot be combined")
        dxc = args.dxc or shutil.which("dxc")
        if not dxc:
            raise ValueError("dxc not found; pass --dxc")
        fixtures_dir = args.fixtures_dir.expanduser().resolve()
        fixture_name = FIXTURES[args.fixture]
        if args.fixture == "real" and not (fixtures_dir / fixture_name).is_file():
            args.fixture = "synth_seed42"
            fixture_name = FIXTURES[args.fixture]
        if not (fixtures_dir / fixture_name).is_file():
            raise ValueError(f"fixture not found: {fixtures_dir / fixture_name}")
        track = args.track or (_json_file(args.candidate or args.baseline).get("track", "EXACT"))
        if track not in ("EXACT", "APPROX_FAST"):
            raise ValueError(f"unsupported track: {track}")
        vega_mode = "dyn" if args.vega_fix else ("fp16" if args.vega_fp16 else None)
        cache_dir = PUBLIC_ROOT / ".dxbc_cache"
        temp_dir = Path(tempfile.mkdtemp(prefix="autoresearch_eval_"))
        baseline, bhit, bnew = _compile_template(args.baseline.resolve(), dxc, cache_dir, temp_dir / "baseline", vega_mode)
        candidate = None
        chit = cnew = 0
        if args.candidate:
            candidate, chit, cnew = _compile_template(args.candidate.resolve(), dxc, cache_dir, temp_dir / "candidate", vega_mode)
        baseline_json = temp_dir / "baseline.json"
        baseline_json.write_text(json.dumps(_materialize_chain(baseline, fixtures_dir, fixture_name)), encoding="utf8")
        candidate_json = None
        if candidate is not None:
            candidate_json = temp_dir / "candidate.json"
            candidate_json.write_text(json.dumps(_materialize_chain(candidate, fixtures_dir, fixture_name)), encoding="utf8")
        output: dict[str, Any] = {
            "schema": "autoresearch_eval_v1", "track": track, "fixture": args.fixture,
            "compile": {"cache_hits": bhit + chit, "compiled": bnew + cnew},
            "dry_run": args.dry_run,
        }
        if args.dry_run:
            output.update({"baseline_chain": str(baseline_json), "candidate_chain": str(candidate_json) if candidate_json else None,
                           "verdict": "DRY_RUN_OK"})
        else:
            result = _bench(args.chain_bench.resolve(), baseline_json, candidate_json,
                            args, _lock_path(args.lock_file))
            output["chain_bench"] = result
            output["verdict"] = _verdict(result, track, args.min_psnr_db, candidate is not None, args.correctness_only)
        if args.rga:
            output["rga"] = {"requested": args.rga, "status": "not_available_in_chain_bench_contract"}
        if args.record:
            ledger = HERE.parent / "results/results.jsonl"
            ledger.parent.mkdir(parents=True, exist_ok=True)
            record = dict(output)
            if args.note:
                record["note"] = args.note
            with FileLock(ledger.with_suffix(".jsonl.lock"), timeout_s=60.0):
                with ledger.open("a", encoding="utf8") as stream:
                    stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        print(json.dumps(output, separators=(",", ":")))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"schema": "autoresearch_eval_v1", "verdict": "BUILD_FAIL", "error": str(exc)}, separators=(",", ":")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
