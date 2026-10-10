#!/usr/bin/env python3
"""Shared guard for the capture store.

The capture store holds your own capture files (PIX exports, PresentMon
logs). Its location comes from the `FSR4_CAPTURE_STORE` environment variable;
when that is unset it defaults to `cp_captures/` at the repo root.

If the store lives on external or removable storage (or behind a junction or
symlink), it can disappear when that storage is unplugged or asleep, and every
capture path then dangles. Downstream tools fail with cryptic file-not-found
errors. Import this module and validate capture inputs with `require_path()` /
`require_captures()` to fail early with an actionable message instead.
"""
from __future__ import annotations

import os
import pathlib

STORE_ENV_VAR = "FSR4_CAPTURE_STORE"
CAPTURE_DIR_NAME = "cp_captures"


class CaptureUnavailableError(FileNotFoundError):
    """Raised when a capture path is unreadable, likely external drive."""


def repo_root(start: pathlib.Path | str = __file__) -> pathlib.Path:
    current = pathlib.Path(start).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "bench").is_dir():
            return candidate
    return pathlib.Path.cwd()


def capture_root() -> pathlib.Path:
    configured = os.environ.get(STORE_ENV_VAR, "").strip()
    if configured:
        return pathlib.Path(configured).expanduser()
    return repo_root() / CAPTURE_DIR_NAME


def drive_hint() -> str:
    return (f"The capture store is missing or unreadable. If it lives on "
            f"external or removable storage (or behind a junction/symlink), "
            f"check that the storage is connected and mounted. Otherwise set "
            f"{STORE_ENV_VAR} to the directory that holds your captures "
            f"(default: {CAPTURE_DIR_NAME}/ at the repo root). Nothing in the "
            f"repo needs editing.")


def is_under_captures(path: pathlib.Path | str) -> bool:
    try:
        text = str(path).replace("\\", "/").lower()
    except Exception:
        return False
    if f"/{CAPTURE_DIR_NAME}/".lower() in text or text.endswith(
            f"/{CAPTURE_DIR_NAME}".lower()):
        return True
    try:
        pathlib.Path(path).resolve().relative_to(capture_root().resolve())
        return True
    except Exception:
        return False


def check_captures() -> tuple[bool, str]:
    root = capture_root()
    try:
        if root.is_dir():
            return True, f"capture store OK: {root}"
    except OSError:
        pass
    return False, f"capture store unavailable at {root}. {drive_hint()}"


def require_captures(context: str = "") -> pathlib.Path:
    ok, message = check_captures()
    if not ok:
        prefix = f"{context}: " if context else ""
        raise CaptureUnavailableError(prefix + message)
    return capture_root()


def require_path(path: pathlib.Path | str, label: str = "path") -> pathlib.Path:
    candidate = pathlib.Path(path)
    try:
        exists = candidate.exists()
    except OSError:
        exists = False
    if exists:
        return candidate
    if is_under_captures(candidate) or candidate.name == CAPTURE_DIR_NAME:
        raise CaptureUnavailableError(
            f"{label} not reachable: {candidate}. {drive_hint()}")
    raise FileNotFoundError(f"{label} not found: {candidate}")
