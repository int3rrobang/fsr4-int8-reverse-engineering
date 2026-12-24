#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Parallel DXC compiler + content-hash DXBC cache for provider builds.

Keys each compile job by:
  - dxc --version banner
  - compiler flags (excluding -Fo / -I absolute roots)
  - SHA-256 of the primary HLSL source + all transitively resolved #include files

Also runs in-process Vega dot4 DXIL safety audits (`vega_dot4_dyn_dxil.audit_ir`)
so builds don't spawn a separate Python process per shader.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import vega_dot4_dyn_dxil as vega_audit

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_DXC_VERSION_CACHE: dict[str, str] = {}
_VERSION_LOCK = threading.Lock()


def find_dxc(explicit: str | None = None) -> str | None:
    """Locate DXC across platforms (Windows dxc.exe, Linux dxc, or .tools/dxc)."""
    if explicit:
        return explicit
    hit = shutil.which("dxc") or shutil.which("dxc.exe")
    if hit:
        return hit
    tools_dxc = Path(__file__).resolve().parents[2] / ".tools" / "dxc"
    for rel in ("bin/x64/dxc.exe", "bin/dxc.exe", "bin/dxc"):
        cand = tools_dxc / rel
        if cand.is_file():
            return str(cand)
    return None


def find_cmake(explicit: str | None = None) -> str | None:
    """Locate CMake across platforms."""
    if explicit:
        return explicit
    return shutil.which("cmake") or shutil.which("cmake.exe")


@dataclass(frozen=True)
class CompileJob:
    key: object
    src: Path
    args: tuple[str, ...]
    out: Path
    verify_vega: bool = False
    label: str = ""


def dxc_version_id(dxc: str) -> str:
    with _VERSION_LOCK:
        if dxc not in _DXC_VERSION_CACHE:
            r = subprocess.run([dxc, "--version"], capture_output=True, text=True)
            _DXC_VERSION_CACHE[dxc] = (r.stdout + r.stderr).strip()
        return _DXC_VERSION_CACHE[dxc]


def _extract_include_dirs(args: Sequence[str]) -> list[Path]:
    dirs: list[Path] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-I" and i + 1 < len(args):
            dirs.append(Path(args[i + 1]))
            i += 2
        elif a.startswith("-I") and len(a) > 2:
            dirs.append(Path(a[2:]))
            i += 1
        else:
            i += 1
    return dirs


def _hash_source_tree(src: Path, inc_dirs: Sequence[Path], h: "hashlib._Hash", seen: set[Path]) -> None:
    rp = src.resolve()
    if rp in seen:
        return
    seen.add(rp)
    data = rp.read_bytes()
    h.update(rp.name.encode("utf8"))
    h.update(b"\0")
    h.update(hashlib.sha256(data).digest())
    try:
        text = data.decode("utf8", errors="ignore")
    except Exception:
        return
    for inc in INCLUDE_RE.findall(text):
        cand_dirs = [rp.parent, *inc_dirs]
        for d in cand_dirs:
            p = d / inc
            if p.is_file():
                _hash_source_tree(p, inc_dirs, h, seen)
                break


def _cache_key(dxc: str, job: CompileJob) -> str:
    h = hashlib.sha256()
    h.update(b"dxbc_cache_v1\0")
    h.update(dxc_version_id(dxc).encode("utf8"))
    h.update(b"\0")
    # Hash semantic flags (skip -I paths; resolved included file contents are hashed below)
    i = 0
    while i < len(job.args):
        a = job.args[i]
        if a == "-I":
            i += 2
            continue
        if a.startswith("-I") and len(a) > 2:
            i += 1
            continue
        if a == "-Fo":
            i += 2
            continue
        h.update(a.encode("utf8"))
        h.update(b"\0")
        i += 1
    inc_dirs = _extract_include_dirs(job.args)
    _hash_source_tree(job.src, inc_dirs, h, set())
    return h.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _audit_vega_dxbc(dxc: str, dxbc_path: Path, label: str) -> None:
    r = subprocess.run([dxc, "-dumpbin", str(dxbc_path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"dxc -dumpbin failed on {label or dxbc_path.name}:\n{r.stderr[-2000:]}")
    res = vega_audit.audit_ir(r.stdout)
    if not res["vega_safe"]:
        raise RuntimeError(
            f"VEGA DOT4 SAFETY AUDIT FAILED on {label or dxbc_path.name}: {res}"
        )


def _run_one(dxc: str, job: CompileJob, cache_dir: Path | None) -> tuple[object, bytes, bool]:
    job.out.parent.mkdir(parents=True, exist_ok=True)
    ckey = _cache_key(dxc, job) if cache_dir is not None else None
    cache_file = (cache_dir / f"{ckey}.dxbc") if (cache_dir is not None and ckey) else None
    vega_mark = (cache_dir / f"{ckey}.vega_ok") if (cache_dir is not None and ckey) else None

    if cache_file is not None and cache_file.is_file():
        blob = cache_file.read_bytes()
        if not job.out.is_file() or job.out.read_bytes() != blob:
            _atomic_write(job.out, blob)
        if job.verify_vega and not (vega_mark is not None and vega_mark.is_file()):
            _audit_vega_dxbc(dxc, job.out, job.label)
            if vega_mark is not None:
                _atomic_write(vega_mark, b"ok\n")
        return job.key, blob, True

    cmd = [dxc, str(job.src), *job.args, "-Fo", str(job.out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"dxc failed on {job.label or job.src.name}:\n"
            f"  cmd: {' '.join(cmd)}\n{r.stderr[-3000:]}"
        )
    if job.verify_vega:
        _audit_vega_dxbc(dxc, job.out, job.label)
    blob = job.out.read_bytes()
    if cache_file is not None:
        _atomic_write(cache_file, blob)
        if job.verify_vega and vega_mark is not None:
            _atomic_write(vega_mark, b"ok\n")
    return job.key, blob, False


def compile_batch(
    jobs: Sequence[CompileJob],
    dxc: str,
    cache_dir: Path | None = None,
    max_workers: int | None = None,
) -> tuple[dict[object, bytes], int, int]:
    """Compile a batch of DXC jobs in parallel with optional content-hash caching.

    Returns (results_by_key, cache_hits, compiled_count).
    """
    if not jobs:
        return {}, 0, 0
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    dxc_version_id(dxc)  # warm version string once
    workers = max_workers or min(8, os.cpu_count() or 4)
    results: dict[object, bytes] = {}
    hits = 0
    compiled = 0

    if workers <= 1 or len(jobs) == 1:
        for job in jobs:
            k, blob, hit = _run_one(dxc, job, cache_dir)
            results[k] = blob
            hits += int(hit)
            compiled += int(not hit)
        return results, hits, compiled

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one, dxc, job, cache_dir): job for job in jobs}
        for fut in as_completed(futs):
            k, blob, hit = fut.result()
            results[k] = blob
            hits += int(hit)
            compiled += int(not hit)
    return results, hits, compiled
