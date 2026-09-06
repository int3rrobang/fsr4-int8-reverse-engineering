"""GPU arbiter lock helper — machine-wide TU117Bench GPU lock.

Primary: %LOCALAPPDATA%\\TU117Bench\\gpu.lock (msvcrt LK_NBLCK)
Legacy: bench/.gpu-benchmark.lock (kept for backwards compat)

Compilation does NOT need lock; any GPU launch DOES.
"""
from __future__ import annotations
import os
import pathlib
import time
import contextlib
import sys

LOCK_PATH = pathlib.Path("bench/.gpu-benchmark.lock")
GLOBAL_LOCK_PATH = pathlib.Path(os.environ.get("LOCALAPPDATA", str(pathlib.Path.home() / "AppData" / "Local"))) / "TU117Bench" / "gpu.lock"
NAMED_MUTEX = r"Local\TU117_FSR_GPU"

@contextlib.contextmanager
def gpu_lock(timeout: float = 60.0, poll: float = 0.2, label: str = "gpu"):
    """Acquire machine-wide GPU lock (and legacy). Waits with message, releases on exit."""
    try:
        GLOBAL_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        GLOBAL_LOCK_PATH.touch(exist_ok=True)
    except Exception:
        pass
    # Windows msvcrt
    try:
        import msvcrt
        fh_global = open(GLOBAL_LOCK_PATH, "r+b")
        fh_legacy = None
        try:
            LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
            LOCK_PATH.touch(exist_ok=True)
            fh_legacy = open(LOCK_PATH, "r+b")
        except Exception:
            fh_legacy = None
        start = time.time()
        locked_global = False
        locked_legacy = False
        waiting_printed = False
        while time.time() - start < timeout:
            try:
                if not locked_global:
                    msvcrt.locking(fh_global.fileno(), msvcrt.LK_NBLCK, 1)
                    locked_global = True
                if fh_legacy and not locked_legacy:
                    try:
                        msvcrt.locking(fh_legacy.fileno(), msvcrt.LK_NBLCK, 1)
                        locked_legacy = True
                    except OSError:
                        if locked_global:
                            try: msvcrt.locking(fh_global.fileno(), msvcrt.LK_UNLCK, 1)
                            except: pass
                            locked_global = False
                        raise
                if locked_global and (fh_legacy is None or locked_legacy):
                    break
            except OSError:
                if not waiting_printed:
                    print(f"[gpu-lock] waiting for GPU — held by another process ({label}) — global={GLOBAL_LOCK_PATH}", flush=True, file=sys.stderr)
                    waiting_printed = True
                time.sleep(poll)
        else:
            try: fh_global.close()
            except: pass
            if fh_legacy:
                try: fh_legacy.close()
                except: pass
            raise TimeoutError(f"could not acquire global GPU lock {GLOBAL_LOCK_PATH} in {timeout}s ({label})")
        if waiting_printed:
            print(f"[gpu-lock] acquired after {time.time()-start:.1f}s ({label})", flush=True, file=sys.stderr)
        try:
            yield
        finally:
            if locked_global:
                try: msvcrt.locking(fh_global.fileno(), msvcrt.LK_UNLCK, 1)
                except: pass
            if fh_legacy and locked_legacy:
                try: msvcrt.locking(fh_legacy.fileno(), msvcrt.LK_UNLCK, 1)
                except: pass
            try: fh_global.close()
            except: pass
            if fh_legacy:
                try: fh_legacy.close()
                except: pass
            time.sleep(0.05)
        return
    except ImportError:
        pass
    # Non-Windows fallback
    try:
        import fcntl
        GLOBAL_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        GLOBAL_LOCK_PATH.touch(exist_ok=True)
        fh = open(GLOBAL_LOCK_PATH, "a+b")
        start = time.time()
        waiting = False
        while time.time() - start < timeout:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                if waiting:
                    print(f"[gpu-lock] acquired after {time.time()-start:.1f}s ({label})", file=sys.stderr, flush=True)
                break
            except OSError:
                if not waiting:
                    print(f"[gpu-lock] waiting for GPU ({label})", file=sys.stderr, flush=True)
                    waiting = True
                time.sleep(poll)
        else:
            fh.close()
            raise TimeoutError("lock timeout")
        try:
            yield
        finally:
            try: fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except: pass
            fh.close()
            time.sleep(0.05)
        return
    except Exception:
        pass
    # Fallback no-op
    yield
