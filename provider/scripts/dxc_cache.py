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

import ctypes
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

# Circuit-breaker defaults for child compiler processes (override via env):
#   FSR411_DXC_MAX_MEM_MB       per-dxc.exe commit cap (default 2048 MiB)
#   FSR411_DXC_MAX_TOTAL_MEM_MB aggregate batch commit cap (default 4096 MiB)
#   FSR411_DXC_TIMEOUT_S        per-compile timeout in seconds (default 120s)
_DEFAULT_MAX_MEM_MB = 2048
_DEFAULT_MAX_TOTAL_MEM_MB = 4096
_DEFAULT_TIMEOUT_S = 120


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
        return v if v > 0 else default
    except ValueError:
        return default


class _WinJobCap:
    """OS-enforced Win32 Job Object memory cap for child DXC processes.

    On Windows 8+, nested job objects are supported so this works even when the
    parent process is already inside a job. When a child attempts to commit
    beyond ProcessMemoryLimit (or the batch exceeds JobMemoryLimit), Windows
    fails the allocation inside that child immediately instead of exhausting
    system virtual memory.
    """

    def __init__(self, per_proc_mb: int, total_mb: int):
        self.handle = None
        if sys.platform != "win32" or (per_proc_mb <= 0 and total_mb <= 0):
            return
        from ctypes import wintypes

        class _BasicLimit(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]

        class _ExtLimit(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimit),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
        ]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        self._k32 = k32
        h = k32.CreateJobObjectW(None, None)
        if not h:
            return
        info = _ExtLimit()
        flags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if per_proc_mb > 0:
            flags |= 0x00000100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
            info.ProcessMemoryLimit = per_proc_mb * 1024 * 1024
        if total_mb > 0:
            flags |= 0x00000200  # JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = total_mb * 1024 * 1024
        info.BasicLimitInformation.LimitFlags = flags
        ok = k32.SetInformationJobObject(
            h, 9, ctypes.byref(info), ctypes.sizeof(info)
        )
        if not ok:
            k32.CloseHandle(h)
            return
        self.handle = h

    def assign(self, proc: subprocess.Popen) -> bool:
        if not self.handle or sys.platform != "win32":
            return False
        ph = getattr(proc, "_handle", None)
        if not ph:
            return False
        return bool(self._k32.AssignProcessToJobObject(self.handle, int(ph)))

    def close(self) -> None:
        if self.handle:
            self._k32.CloseHandle(self.handle)
            self.handle = None


def _run_dxc_capped(
    cmd: Sequence[str],
    label: str,
    job_cap: _WinJobCap | None = None,
    timeout_s: int | None = None,
) -> tuple[int, str, str]:
    """Run DXC under the OS memory circuit breaker and wall-clock timeout."""
    timeout = timeout_s if timeout_s is not None else _env_int("FSR411_DXC_TIMEOUT_S", _DEFAULT_TIMEOUT_S)
    own_cap = None
    if job_cap is None and sys.platform == "win32":
        per_mb = _env_int("FSR411_DXC_MAX_MEM_MB", _DEFAULT_MAX_MEM_MB)
        own_cap = _WinJobCap(per_mb, per_mb)
        job_cap = own_cap
    try:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if job_cap is not None:
            job_cap.assign(proc)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            raise RuntimeError(
                f"dxc TIMEOUT ({timeout}s) on {label}:\n  cmd: {' '.join(cmd)}\n{(stderr or '')[-1500:]}"
            )
        return proc.returncode, stdout or "", stderr or ""
    finally:
        if own_cap is not None:
            own_cap.close()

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


def _sanity_check_spirv(blob: bytes, label: str) -> None:
    """Cheap in-process structural sanity check for a compiled SPIR-V module.

    Rejects truncated/misaligned output, a bad magic word, malformed instruction
    streams, and any OpTypeImage whose sampled type is a 16-bit float (Vulkan
    sampled images cannot use FP16 sampled types).
    """
    name = label or "<spirv>"
    if len(blob) < 20:
        raise RuntimeError(f"SPIR-V sanity check failed on {name}: blob too small ({len(blob)} bytes)")
    if len(blob) % 4 != 0:
        raise RuntimeError(f"SPIR-V sanity check failed on {name}: size {len(blob)} is not word-aligned")
    words = struct.unpack(f"<{len(blob) // 4}I", blob)
    if words[0] != 0x07230203:
        raise RuntimeError(f"SPIR-V sanity check failed on {name}: bad magic 0x{words[0]:08x}")
    float16_ids: set[int] = set()
    images: list[tuple[int, int]] = []
    i = 5
    n = len(words)
    while i < n:
        w = words[i]
        wc = w >> 16
        op = w & 0xFFFF
        if wc == 0 or i + wc > n:
            raise RuntimeError(
                f"SPIR-V sanity check failed on {name}: malformed instruction at word {i} "
                f"(opcode {op}, word count {wc})"
            )
        if op == 22 and wc >= 3:  # OpTypeFloat <id> <width>
            if words[i + 2] == 16:
                float16_ids.add(words[i + 1])
        elif op == 25 and wc >= 3:  # OpTypeImage <id> <sampled type> ...
            images.append((words[i + 1], words[i + 2]))
        i += wc
    for img_id, sampled_ty in images:
        if sampled_ty in float16_ids:
            raise RuntimeError(
                f"SPIR-V sanity check failed on {name}: OpTypeImage %{img_id} uses a 16-bit float "
                f"sampled type %{sampled_ty} (guard half-typed textures with #ifdef __spirv__)"
            )


def _run_one(
    dxc: str,
    job: CompileJob,
    cache_dir: Path | None,
    job_cap: _WinJobCap | None = None,
) -> tuple[object, bytes, bool]:
    job.out.parent.mkdir(parents=True, exist_ok=True)
    ckey = _cache_key(dxc, job) if cache_dir is not None else None
    is_spirv = "-spirv" in job.args
    cache_file = (cache_dir / f"{ckey}{'.spv' if is_spirv else '.dxbc'}") if (cache_dir is not None and ckey) else None
    vega_mark = (cache_dir / f"{ckey}.vega_ok") if (cache_dir is not None and ckey and not is_spirv) else None
    verify_vega = job.verify_vega and not is_spirv

    if cache_file is not None and cache_file.is_file():
        blob = cache_file.read_bytes()
        if not job.out.is_file() or job.out.read_bytes() != blob:
            _atomic_write(job.out, blob)
        if is_spirv:
            _sanity_check_spirv(blob, job.label or job.src.name)
        elif verify_vega and not (vega_mark is not None and vega_mark.is_file()):
            _audit_vega_dxbc(dxc, job.out, job.label)
            if vega_mark is not None:
                _atomic_write(vega_mark, b"ok\n")
        return job.key, blob, True

    cmd = [dxc, str(job.src), *job.args, "-Fo", str(job.out)]
    rc, _stdout, stderr = _run_dxc_capped(cmd, job.label or job.src.name, job_cap=job_cap)
    if rc != 0:
        raise RuntimeError(
            f"dxc failed (rc={rc}) on {job.label or job.src.name}:\n"
            f"  cmd: {' '.join(cmd)}\n{stderr[-3000:]}"
        )
    blob = job.out.read_bytes()
    if is_spirv:
        _sanity_check_spirv(blob, job.label or job.src.name)
    elif verify_vega:
        _audit_vega_dxbc(dxc, job.out, job.label)
    if cache_file is not None:
        _atomic_write(cache_file, blob)
        if verify_vega and vega_mark is not None:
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
    # SPIR-V compiles invoke spirv-opt which is much more memory-hungry than
    # DXIL; cap default concurrency unless explicitly overridden.
    has_spirv = any("-spirv" in j.args for j in jobs)
    if has_spirv and workers > 2:
        workers = 2
    results: dict[object, bytes] = {}
    hits = 0
    compiled = 0

    per_mb = _env_int("FSR411_DXC_MAX_MEM_MB", _DEFAULT_MAX_MEM_MB)
    total_mb = _env_int("FSR411_DXC_MAX_TOTAL_MEM_MB", _DEFAULT_MAX_TOTAL_MEM_MB)
    job_cap = _WinJobCap(per_mb, total_mb)
    try:
        if workers <= 1 or len(jobs) == 1:
            for job in jobs:
                k, blob, hit = _run_one(dxc, job, cache_dir, job_cap=job_cap)
                results[k] = blob
                hits += int(hit)
                compiled += int(not hit)
            return results, hits, compiled

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one, dxc, job, cache_dir, job_cap): job for job in jobs}
            for fut in as_completed(futs):
                k, blob, hit = fut.result()
                results[k] = blob
                hits += int(hit)
                compiled += int(not hit)
        return results, hits, compiled
    finally:
        job_cap.close()
