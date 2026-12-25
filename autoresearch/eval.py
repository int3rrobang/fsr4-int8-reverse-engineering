#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile and evaluate autoresearch pass-chain templates."""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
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

FIXTURES = {
    "real": "u11_real_pre.bin",
    "synth_structured": "u11_synth_structured.bin",
    "synth_seed42": "u11_synth_seed42.bin",
    "synth_zero": "u11_synth_zero.bin",
}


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
        args = ["-T", str(item["profile"]), "-E", str(item["entry"]), "-O3",
                "-I", str(PUBLIC_ROOT / "provider/shaders")]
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
                       t18_name: str = "t18_lite_std.bin", cbv0_name: str = "cbv0_1080.bin",
                       win_paths: bool = False) -> dict[str, Any]:
    out = json.loads(json.dumps(compiled_tpl))
    t18_sel = out.get("t18_fixture") or t18_name
    t18_path = Path(t18_sel)
    if not t18_path.is_absolute():
        cand_in_fix = fixtures_dir / t18_path
        t18_path = cand_in_fix if cand_in_fix.is_file() else (PUBLIC_ROOT / t18_path)
    out["t18_bin"] = str(t18_path.resolve())
    out["cbv0_bin"] = str((fixtures_dir / cbv0_name).resolve())
    out["u11_init_bin"] = str((fixtures_dir / fixture_name).resolve())
    if win_paths:
        for key in ("t18_bin", "cbv0_bin", "u11_init_bin", "source_template"):
            if key in out:
                out[key] = _runner_path(out[key])
        for item in out.get("passes", []):
            if isinstance(item, dict) and "dxbc" in item:
                item["dxbc"] = _runner_path(item["dxbc"])
    return out


def _runner_prefix(args: argparse.Namespace) -> list[str]:
    runner = getattr(args, "runner", None)
    if runner:
        return shlex.split(runner)
    if os.name != "nt":
        wine = shutil.which("wine") or shutil.which("wine64")
        if wine:
            return [wine]
    return []


def _runner_path(p: str | Path) -> str:
    """Translate an absolute POSIX path to Wine's Z:\\ mapping."""
    if os.name == "nt":
        return str(p)
    return "Z:" + os.path.abspath(str(p)).replace("/", "\\")


def find_chain_bench(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    root = HERE.parent / "chain_bench"
    candidates = [
        root / "build/Release/chain_bench.exe",
        root / "build/chain_bench.exe",
        PUBLIC_ROOT / ".tools/fsr4-tools/chain_bench.exe",
    ]
    candidates += sorted(root.glob("build*/Release/chain_bench.exe"))
    candidates += sorted(root.glob("build*/chain_bench.exe"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


_STABLE_POWER_WARNED = False


def _bench(exe: Path, baseline: Path, candidate: Path | None,
           args: argparse.Namespace, lock_path: Path,
           correctness_only: bool | None = None) -> dict[str, Any]:
    prefix = _runner_prefix(args)
    exe_s = _runner_path(exe) if prefix else str(exe)
    baseline_s = _runner_path(baseline) if prefix else str(baseline)
    candidate_s = _runner_path(candidate) if (prefix and candidate) else (str(candidate) if candidate else None)
    cmd = [exe_s, "--chain", baseline_s,
           "--warmup", str(args.warmup), "--iters", str(args.iters), "--pairs", str(args.pairs),
           "--flush-mb", str(args.flush_mb)]
    if candidate_s:
        cmd += ["--chain-b", candidate_s]
    if getattr(args, "adapter", None):
        cmd += ["--adapter", str(args.adapter)]
    if args.stable_power:
        cmd.append("--stable-power")
    if args.correctness_only if correctness_only is None else correctness_only:
        cmd.append("--correctness-only")
    if prefix:
        cmd = prefix + cmd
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
    global _STABLE_POWER_WARNED
    if args.stable_power and not result.get("stable_power_enabled") and not _STABLE_POWER_WARNED:
        _STABLE_POWER_WARNED = True
        print(
            "[warn] --stable-power requested but unavailable (Developer Mode off?); "
            "clocks unlocked, expect higher variance",
            file=sys.stderr,
        )
    return result


TRACKS = ("EXACT", "INEXACT", "APPROXIMATE")
TRACK_ALIASES = {"APPROX_FAST": "APPROXIMATE"}


def _normalize_track(track: str) -> str:
    track = TRACK_ALIASES.get(track, track)
    if track not in TRACKS:
        raise ValueError(f"unsupported track: {track}")
    return track


def _default_min_psnr(track: str) -> float:
    return 50.0 if track == "INEXACT" else 40.0


def _fixture_correctness(result: dict[str, Any], track: str, min_psnr: float) -> tuple[bool, int]:
    corr = result.get("correctness") or {}
    mismatch = corr.get("mismatch_bytes")
    psnr = corr.get("psnr_db")
    maxabs = corr.get("max_abs_i8")
    bias = corr.get("signed_bias")
    hist_d2 = corr.get("hist_d2")
    hist_gt4 = corr.get("hist_gt4")
    total_bytes = corr.get("total_bytes")
    ok = True
    if track == "EXACT":
        if mismatch is not None and mismatch > 0:
            ok = False
    elif track == "INEXACT":
        if psnr is not None and psnr < min_psnr:
            ok = False
        if maxabs is not None and maxabs > 2:
            ok = False
        if hist_gt4 is not None and hist_gt4 > 0:
            ok = False
        if bias is not None and abs(bias) > 0.05:
            ok = False
        if hist_d2 is not None and total_bytes:
            if hist_d2 / max(int(total_bytes), 1) > 0.005:
                ok = False
    elif track == "APPROXIMATE":
        if psnr is not None and psnr < min_psnr:
            ok = False
        if bias is not None and abs(bias) > 0.5:
            ok = False
    return ok, int(mismatch or 0)


def _verdict(result: dict[str, Any], track: str, min_psnr: float,
             candidate: bool, correctness_only: bool, correctness_ok: bool = True) -> str:
    if not candidate:
        return "BASELINE_PROFILE"
    if not correctness_ok:
        return "REJECT_INCORRECT"
    if correctness_only:
        return "PASS_CORRECTNESS_ONLY"
    ab = result.get("ab_summary") or {}
    speedup = ab.get("speedup_pct")
    paired_t = ab.get("paired_t_stat")
    if not isinstance(speedup, (int, float)) or not isinstance(paired_t, (int, float)):
        return "REJECT_NOISE"
    if track == "APPROXIMATE":
        if speedup >= 5.0 and paired_t <= -2.5:
            return "KEEP_APPROX"
    elif speedup >= 1.0 and paired_t <= -2.5:
        return "KEEP_EXACT" if track == "EXACT" else "KEEP_INEXACT"
    if speedup <= -1.0 and paired_t >= 2.5:
        return "REJECT_SLOWER"
    return "REJECT_NOISE"


def _emit_omp_metrics(result: dict[str, Any] | None, total_mismatch: int,
                      candidate_present: bool) -> None:
    chain_ms = 0.0
    baseline_ms: float | None = None
    speedup_pct: float | None = None
    if result:
        ca = result.get("chain_a") or {}
        cb = result.get("chain_b") or {}
        if candidate_present:
            chain_ms = float(cb.get("median_us") or 0.0) / 1000.0
            baseline_ms = float(ca.get("median_us") or 0.0) / 1000.0
            ab = result.get("ab_summary") or {}
            speedup_pct = float(ab.get("speedup_pct") or 0.0)
        else:
            chain_ms = float(ca.get("median_us") or 0.0) / 1000.0
    print(f"METRIC chain_ms={chain_ms:.6f}")
    if candidate_present and baseline_ms is not None:
        print(f"METRIC baseline_ms={baseline_ms:.6f}")
        print(f"METRIC speedup_pct={(speedup_pct or 0.0):.6f}")
    print(f"METRIC mismatch_bytes={total_mismatch}")
    corr = (result or {}).get("correctness") or {}
    psnr = corr.get("psnr_db")
    psnr_val = 999.0 if psnr is None else float(psnr)
    max_abs_delta = float(corr.get("max_abs_i8") or 0)
    signed_bias = float(corr.get("signed_bias") or 0.0)
    print(f"METRIC psnr_db={psnr_val:.6f}")
    print(f"METRIC max_abs_delta={max_abs_delta:.6f}")
    print(f"METRIC signed_bias={signed_bias:.6f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path)
    ap.add_argument("--fixtures-dir", type=Path, required=True)
    ap.add_argument("--fixture", choices=FIXTURES, default="real")
    ap.add_argument("--all-fixtures", action="store_true")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--chain-bench", type=Path, default=None,
                    help="path to chain_bench.exe (auto-located under build/ or build*/ if omitted)")
    ap.add_argument("--runner", default=None,
                    help="command prefix to invoke Windows binaries under Wine/Proton (e.g. wine or \"proton run\")")
    ap.add_argument("--dxc", default=None)
    ap.add_argument("--rga", default=None)
    ap.add_argument("--vega-fix", action="store_true")
    ap.add_argument("--vega-fp16", action="store_true")
    ap.add_argument("--track", choices=("EXACT", "INEXACT", "APPROXIMATE", "APPROX_FAST"),
                    help="accuracy tier (APPROX_FAST is a deprecated alias for APPROXIMATE)")
    ap.add_argument("--min-psnr-db", type=float, default=None)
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
    ap.add_argument("--omp-metrics", action="store_true")
    args = ap.parse_args()
    try:
        if args.vega_fix and args.vega_fp16:
            raise ValueError("--vega-fix and --vega-fp16 cannot be combined")
        dxc = dxc_cache.find_dxc(args.dxc)
        if not dxc:
            raise ValueError("dxc not found; pass --dxc")
        chain_bench = find_chain_bench(args.chain_bench)
        if not args.dry_run and not chain_bench.is_file():
            raise ValueError(f"chain_bench executable not found: {chain_bench} (use --chain-bench)")
        fixtures_dir = args.fixtures_dir.expanduser().resolve()
        if args.all_fixtures:
            checked = [name for name in FIXTURES if (fixtures_dir / FIXTURES[name]).is_file()]
            if not checked:
                raise ValueError(f"no fixtures found in {fixtures_dir}")
            primary = next((n for n in ("real", "synth_structured", "synth_seed42") if n in checked), checked[0])
        else:
            name = args.fixture
            if name == "real" and not (fixtures_dir / FIXTURES[name]).is_file():
                for fallback in ("synth_structured", "synth_seed42"):
                    if (fixtures_dir / FIXTURES[fallback]).is_file():
                        name = fallback
                        break
            if not (fixtures_dir / FIXTURES[name]).is_file():
                raise ValueError(f"fixture not found: {fixtures_dir / FIXTURES[name]}")
            primary = name
            checked = [name]
        args.fixture = primary
        track = _normalize_track(
            args.track or (_json_file(args.candidate or args.baseline).get("track", "EXACT"))
        )
        min_psnr = args.min_psnr_db if args.min_psnr_db is not None else _default_min_psnr(track)
        vega_mode = "dyn" if args.vega_fix else ("fp16" if args.vega_fp16 else None)
        cache_dir = PUBLIC_ROOT / ".dxbc_cache"
        temp_dir = Path(tempfile.mkdtemp(prefix="autoresearch_eval_"))
        baseline, bhit, bnew = _compile_template(args.baseline.resolve(), dxc, cache_dir, temp_dir / "baseline", vega_mode)
        candidate = None
        chit = cnew = 0
        if args.candidate:
            candidate, chit, cnew = _compile_template(args.candidate.resolve(), dxc, cache_dir, temp_dir / "candidate", vega_mode)
        output: dict[str, Any] = {
            "schema": "autoresearch_eval_v1", "track": track, "fixture": primary,
            "fixtures_checked": checked,
            "compile": {"cache_hits": bhit + chit, "compiled": bnew + cnew},
            "dry_run": args.dry_run,
        }
        total_mismatch = 0
        primary_result: dict[str, Any] | None = None
        win_paths = bool(_runner_prefix(args))
        if args.dry_run:
            baseline_json = temp_dir / "baseline.json"
            baseline_json.write_text(json.dumps(_materialize_chain(baseline, fixtures_dir, FIXTURES[primary], win_paths=win_paths)), encoding="utf8")
            candidate_json = None
            if candidate is not None:
                candidate_json = temp_dir / "candidate.json"
                candidate_json.write_text(json.dumps(_materialize_chain(candidate, fixtures_dir, FIXTURES[primary], win_paths=win_paths)), encoding="utf8")
            output.update({"baseline_chain": str(baseline_json), "candidate_chain": str(candidate_json) if candidate_json else None,
                           "verdict": "DRY_RUN_OK"})
        else:
            results: dict[str, dict[str, Any]] = {}
            for fx in checked:
                baseline_json = temp_dir / f"baseline_{fx}.json"
                baseline_json.write_text(json.dumps(_materialize_chain(baseline, fixtures_dir, FIXTURES[fx], win_paths=win_paths)), encoding="utf8")
                candidate_json = None
                if candidate is not None:
                    candidate_json = temp_dir / f"candidate_{fx}.json"
                    candidate_json.write_text(json.dumps(_materialize_chain(candidate, fixtures_dir, FIXTURES[fx], win_paths=win_paths)), encoding="utf8")
                results[fx] = _bench(chain_bench.resolve(), baseline_json, candidate_json,
                                     args, _lock_path(args.lock_file),
                                     correctness_only=args.correctness_only or (fx != primary))
            primary_result = results[primary]
            correctness_by_fixture: dict[str, Any] = {}
            correctness_ok = True
            if candidate is not None:
                for fx in checked:
                    ok, mism = _fixture_correctness(results[fx], track, min_psnr)
                    corr = results[fx].get("correctness") or {}
                    correctness_by_fixture[fx] = {
                        "mismatch_bytes": mism,
                        "psnr_db": corr.get("psnr_db"),
                        "signed_bias": corr.get("signed_bias"),
                        "max_abs_delta": corr.get("max_abs_i8"),
                        "hist_d2": corr.get("hist_d2"),
                        "hist_gt4": corr.get("hist_gt4"),
                        "ok": ok,
                    }
                    total_mismatch += mism
                    correctness_ok = correctness_ok and ok
            else:
                total_mismatch = int((primary_result.get("correctness") or {}).get("mismatch_bytes") or 0)
            output["chain_bench"] = primary_result
            output["correctness_by_fixture"] = correctness_by_fixture
            output["total_mismatch_bytes"] = total_mismatch
            output["verdict"] = _verdict(primary_result, track, min_psnr, candidate is not None,
                                         args.correctness_only, correctness_ok)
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
        if args.omp_metrics:
            _emit_omp_metrics(primary_result, total_mismatch, candidate is not None)
            if output.get("verdict") == "REJECT_INCORRECT":
                return 1
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"schema": "autoresearch_eval_v1", "verdict": "BUILD_FAIL", "error": str(exc)}, separators=(",", ":")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
