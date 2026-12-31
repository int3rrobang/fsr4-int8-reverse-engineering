#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Drive ffx_oracle.exe across a fixed GPU verification matrix.

Runs 14 synthetic correctness cases (and two per-pass GPU timing legs) against
an FFX-compatible upscaler provider DLL, optionally comparing every frame
against a reference DLL under the `exact` / `inexact` / `approximate` accuracy
tier. Prints a human-readable table and can emit a privacy-free JSON report
(basenames only, no local paths) suitable for attaching to a pull request or
issue.

Exit codes: 0 = all checks passed; 1 = verification failure; 2 = setup error.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[1]
PROVIDER_DIR = REPO_ROOT / "provider"
HOST_DIR = PROVIDER_DIR / "host"
VK_DIR = PROVIDER_DIR / "vk"
SCRIPTS_DIR = PROVIDER_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
EVAL_DIR = HERE.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from metrics import (  # noqa: E402
    compute_disocclusion_mask,
    compute_masked_flip,
    compute_pu21_stats,
    estimate_clip_hdr_exposures,
    flip_evaluate,
    hdr_flip_parameters,
    pu21_error_map,
    warp_bilinear,
)

SCHEMA = "fsr4_gpu_verify_v1"
REPORT_SCHEMA_VERSION = 1


def compute_suite_hash(cases: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over the ordered benchmark case list.

    Canonical payload is the JSON list of `{name, render, output, frames,
    flags}` objects in case order (keys sorted, compact separators), matching
    `validate_report.compute_suite_hash` and `run_report.ps1`.
    """
    canon = [
        {
            "name": c.get("name"),
            "render": c.get("render"),
            "output": c.get("output"),
            "frames": c.get("frames"),
            "flags": list(c.get("flags") or []),
        }
        for c in cases
        if isinstance(c, dict)
    ]
    payload = json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(payload).hexdigest()


def _default_git_sha() -> str:
    env = os.environ.get("GITHUB_SHA")
    if env:
        return env
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _default_release_tag() -> str | None:
    ref_name = os.environ.get("GITHUB_REF_NAME")
    ref_type = os.environ.get("GITHUB_REF_TYPE")
    if ref_name and (ref_type == "tag" or ref_name.startswith("v")):
        return ref_name
    return None


def _parse_dxc_version(banner: str | None) -> str | None:
    """Extract the a.b.c.d version from `dxc --version` output."""
    if not banner:
        return None
    m = re.search(r"\b(\d+\.\d+\.\d+\.\d+)\b", banner)
    return m.group(1) if m else banner.splitlines()[0].strip()


def collect_environment(dxc: str | None = None, runner: str | None = None,
                        warp: bool = False) -> dict[str, Any]:
    """Privacy-free host environment metadata for the JSON report."""
    dxc_version: str | None = None
    try:
        import dxc_cache  # provider/scripts; optional when imported standalone
        dxc_path = dxc_cache.find_dxc(dxc)
        if dxc_path:
            dxc_version = _parse_dxc_version(dxc_cache.dxc_version_id(dxc_path))
    except Exception:  # noqa: BLE001 - metadata must never fail a run
        dxc_version = None
    return {
        "os": f"{platform.system()} {platform.release()}".strip(),
        "os_version": platform.version(),
        "runtime": runner or ("warp" if warp else "native"),
        "dxc_version": dxc_version,
    }

# name, render, output, frames, extra oracle args
CASES: list[tuple[str, str, str, int, list[str]]] = [
    ("std_1080_q", "1280x720", "1920x1080", 2, []),
    ("up_1080", "640x360", "1920x1080", 2, []),
    ("std_720_q", "853x480", "1280x720", 2, []),
    ("up_720", "427x240", "1280x720", 2, []),
    ("std_1055_q", "1280x703", "1920x1055", 2, []),
    ("std_1080_naa", "1920x1080", "1920x1080", 2, []),
    ("std_2160_q", "1706x960", "2560x1440", 2, []),
    ("drs_1080", "1280x720", "1920x1080", 2, ["--drs"]),
    ("ae_1080", "1280x720", "1920x1080", 2, ["--ae"]),
    ("cs_nonlin", "1280x720", "1920x1080", 1, ["--colorspace", "1"]),
    ("cs_srgb", "1280x720", "1920x1080", 1, ["--colorspace", "2"]),
    ("cs_pq", "1280x720", "1920x1080", 1, ["--colorspace", "3"]),
    ("std_1080_rcas", "1280x720", "1920x1080", 2, ["--sharpen", "0.8"]),
    ("temporal_mv_1080", "1280x720", "1920x1080", 16, ["--mv", "4.5,-2.25"]),
]

SUITE_CHOICES = ("legacy", "dev", "heldout", "real", "all")
DEFAULT_CLIPS_REL = Path("downloads") / "vega_fast_v3_clips"
DEFAULT_FLIP_REL = Path("downloads") / "flip_pkg"


def dev_cases() -> list[tuple[str, str, str, int, list[str]]]:
    out: list[tuple[str, str, str, int, list[str]]] = []
    for i in range(6):
        extra = ["--archetype", str(i), "--seed", "0"]
        if i == 3:
            extra += ["--sharpen", "0.8"]
        elif i == 4:
            extra += ["--colorspace", "3"]
        out.append((f"dev_{i}", "1280x720", "1920x1080", 8, extra))
    return out


def heldout_cases() -> list[tuple[str, str, str, int, list[str]]]:
    return [
        (f"heldout_{seed}", "1280x720", "1920x1080", 8,
         ["--archetype", "random", "--seed", str(seed)])
        for seed in range(101, 111)
    ]


def real_cases(clips_dir: Path, runner: bool = False) -> list[tuple[str, str, str, int, list[str]]]:
    indices: list[int] = []
    if clips_dir.is_dir():
        for entry in clips_dir.iterdir():
            if entry.is_dir():
                m = re.match(r"^clip(\d+)$", entry.name)
                if m:
                    indices.append(int(m.group(1)))
    if not indices:
        indices = list(range(4))
    else:
        indices.sort()
    out: list[tuple[str, str, str, int, list[str]]] = []
    for i in indices:
        clip = clips_dir / f"clip{i}"
        path = _runner_path(clip) if runner else str(clip)
        out.append((f"real_{i}", "1280x720", "1920x1080", 8, ["--clip-dir", path]))
    return out


def suite_cases(suite: str, clips_dir: Path, runner: bool = False) -> list[tuple[str, str, str, int, list[str]]]:
    if suite == "legacy":
        return list(CASES)
    if suite == "dev":
        return dev_cases()
    if suite == "heldout":
        return heldout_cases()
    if suite == "real":
        return real_cases(clips_dir, runner)
    return list(CASES) + dev_cases() + heldout_cases() + real_cases(clips_dir, runner)


def load_flip_evaluator(flip_pkg: str | None):
    try:
        import flip_evaluator  # type: ignore
        return flip_evaluator
    except ImportError:
        pass
    candidates: list[Path] = []
    if flip_pkg:
        candidates.append(Path(flip_pkg))
    env_dir = os.environ.get("FLIP_PKG_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / DEFAULT_FLIP_REL)
    for cand in candidates:
        if cand.is_dir():
            sys.path.insert(0, str(cand))
            try:
                import flip_evaluator  # type: ignore
                return flip_evaluator
            except ImportError:
                sys.path.pop(0)
    return None

_FVVDP_HINT = (
    "[info] --fvvdp requested but pyfvvdp is not installed; "
    "skipping FovVideoVDP (install pyfvvdp + torch in a venv to enable)"
)
_CVVDP_HINT = (
    "[info] --cvvdp/--fvvdp requested but pycvvdp is not installed; "
    "skipping ColorVideoVDP (install pycvvdp + torch in a venv to enable)"
)
DEFAULT_REF_WHITE_NITS = 200.0


def _import_pyfvvdp():
    try:
        import pyfvvdp  # type: ignore
        return pyfvvdp
    except Exception:  # noqa: BLE001 - optional dependency must never fail a run
        return None


def _import_pycvvdp():
    try:
        import pycvvdp  # type: ignore
        return pycvvdp
    except Exception:  # noqa: BLE001 - optional dependency must never fail a run
        return None


def load_fvvdp_evaluator():
    """Lazily import optional pyfvvdp; never imported unless VDP is requested."""
    mod = _import_pyfvvdp()
    if mod is None:
        print(_FVVDP_HINT, file=sys.stderr)
    return mod


def load_cvvdp_evaluator():
    """Lazily import optional pycvvdp; never imported unless VDP is requested."""
    mod = _import_pycvvdp()
    if mod is None:
        print(_CVVDP_HINT, file=sys.stderr)
    return mod


def load_vdp_evaluator(prefer_cvvdp: bool = True):
    """Load the preferred video-quality backend, returning `(backend, module)`.

    Prefers ColorVideoVDP (`cvvdp` / `pycvvdp`) when installed and falls back
    to the legacy FovVideoVDP (`fvvdp` / `pyfvvdp`) backend.
    """
    order = ("cvvdp", "fvvdp") if prefer_cvvdp else ("fvvdp", "cvvdp")
    for backend in order:
        mod = _import_pycvvdp() if backend == "cvvdp" else _import_pyfvvdp()
        if mod is not None:
            return backend, mod
    print(_CVVDP_HINT, file=sys.stderr)
    print(_FVVDP_HINT, file=sys.stderr)
    return None, None


def _make_vdp_factory(mod: Any, ctor_name: str):
    ctor = getattr(mod, ctor_name)

    def _create(display: str):
        try:
            return ctor(display_name=display, heatmap=None)
        except Exception:  # noqa: BLE001 - older builds may not accept heatmap
            return ctor(display_name=display)

    return _create


def _predict_vdp_jod(create_metric, test_frames: list[np.ndarray],
                     ref_frames: list[np.ndarray], fps: float = 60.0,
                     ref_white_nits: float = DEFAULT_REF_WHITE_NITS) -> float | None:
    """Run a VDP predictor over stacked linear HDR RGB frames and return JOD.

    `standard_hdr_linear` expects **absolute cd/m^2 (nits)**, so scene-linear
    frames (1.0 == `ref_white_nits`) are scaled by `ref_white_nits` and negative
    values are clamped to 0. The non-HDR `standard_4k` fallback expects display
    values in `[0, 1]` and is clipped instead of multiplied by 200.
    """
    if create_metric is None or not test_frames or not ref_frames:
        return None
    if len(test_frames) != len(ref_frames):
        return None
    test_raw = np.maximum(
        np.stack([np.asarray(f, dtype=np.float32) for f in test_frames], axis=0),
        0.0,
    )
    ref_raw = np.maximum(
        np.stack([np.asarray(f, dtype=np.float32) for f in ref_frames], axis=0),
        0.0,
    )
    metric = None
    display_used: str | None = None
    last_exc: Exception | None = None
    for display in ("standard_hdr_linear", "standard_4k"):
        try:
            metric = create_metric(display)
            display_used = display
            break
        except Exception as exc:  # noqa: BLE001 - try the next standard display
            last_exc = exc
    if metric is None:
        if last_exc is not None:
            raise last_exc
        return None
    if display_used == "standard_hdr_linear":
        scale = np.float32(ref_white_nits)
        test_vid = (test_raw * scale).astype(np.float32)
        ref_vid = (ref_raw * scale).astype(np.float32)
    else:
        test_vid = np.clip(test_raw, 0.0, 1.0).astype(np.float32)
        ref_vid = np.clip(ref_raw, 0.0, 1.0).astype(np.float32)
    q_jod, _ = metric.predict(
        test_vid, ref_vid, dim_order="FHWC", frames_per_second=fps
    )
    if q_jod is None:
        return None
    if hasattr(q_jod, "item"):
        q_jod = q_jod.item()
    return float(q_jod)


def compute_fvvdp_jod(fvvdp_mod, test_frames: list[np.ndarray],
                      ref_frames: list[np.ndarray], fps: float = 60.0,
                      ref_white_nits: float = DEFAULT_REF_WHITE_NITS) -> float | None:
    """Run FovVideoVDP (legacy backend) over stacked RGB frames; return JOD."""
    if fvvdp_mod is None:
        return None
    return _predict_vdp_jod(
        _make_vdp_factory(fvvdp_mod, "fvvdp"),
        test_frames, ref_frames, fps=fps, ref_white_nits=ref_white_nits,
    )


def compute_cvvdp_jod(cvvdp_mod, test_frames: list[np.ndarray],
                      ref_frames: list[np.ndarray], fps: float = 60.0,
                      ref_white_nits: float = DEFAULT_REF_WHITE_NITS) -> float | None:
    """Run ColorVideoVDP over stacked RGB frames; return JOD."""
    if cvvdp_mod is None:
        return None
    return _predict_vdp_jod(
        _make_vdp_factory(cvvdp_mod, "cvvdp"),
        test_frames, ref_frames, fps=fps, ref_white_nits=ref_white_nits,
    )


def _decode_r11g11b10_component(bits: np.ndarray, m: int) -> np.ndarray:
    exp = bits >> np.uint32(m)
    mant = bits & np.uint32((1 << m) - 1)
    scale = np.float32(1.0 / (1 << m))
    out = np.zeros(bits.shape, dtype=np.float32)
    sub = exp == 0
    norm = (exp != 0) & (exp != 31)
    if np.any(sub):
        out[sub] = (mant[sub].astype(np.float32) * scale) * np.float32(2.0 ** -14)
    if np.any(norm):
        frac = np.float32(1.0) + mant[norm].astype(np.float32) * scale
        out[norm] = np.ldexp(frac, exp[norm].astype(np.int32) - 15).astype(np.float32)
    return out


def decode_r11g11b10(buf: bytes, ow: int, oh: int) -> np.ndarray:
    arr = np.frombuffer(buf, dtype="<u4")
    if arr.size < ow * oh:
        raise ValueError("short frame buffer")
    arr = arr[: ow * oh].reshape(oh, ow).astype(np.uint32)
    r = _decode_r11g11b10_component(arr & np.uint32(0x7FF), 6)
    g = _decode_r11g11b10_component((arr >> np.uint32(11)) & np.uint32(0x7FF), 6)
    b = _decode_r11g11b10_component((arr >> np.uint32(22)) & np.uint32(0x3FF), 5)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def _apply_mulaw_eval(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.1174 * np.log1p(150.0 * np.maximum(x, 0.0)), 0.0).astype(np.float32)


def load_hdr_frame(path: Path, ow: int, oh: int) -> np.ndarray:
    """Load a linear HDR RGB float32 frame `(oh, ow, 3)` from .bin/.npy/.npz/.png.

    Raw `.bin` formats are detected by exact byte size:
      - 4 B/px:  DXGI_FORMAT_R11G11B10_FLOAT
      - 6 B/px:  RGB16F
      - 8 B/px:  RGBA16F (first 3 channels)
      - 12 B/px: RGB32F
      - 16 B/px: RGBA32F (first 3 channels)
    """
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".bin":
        raw = p.read_bytes()
        n = ow * oh
        if len(raw) == n * 4:
            return decode_r11g11b10(raw, ow, oh)
        if len(raw) == n * 6:
            return np.frombuffer(raw, dtype="<f2").reshape(oh, ow, 3).astype(np.float32)
        if len(raw) == n * 8:
            return np.frombuffer(raw, dtype="<f2").reshape(oh, ow, 4)[..., :3].astype(np.float32)
        if len(raw) == n * 12:
            return np.frombuffer(raw, dtype="<f4").reshape(oh, ow, 3).copy()
        if len(raw) == n * 16:
            return np.frombuffer(raw, dtype="<f4").reshape(oh, ow, 4)[..., :3].copy()
        raise ValueError(f"{p.name}: unsupported raw size {len(raw)} for {ow}x{oh}")
    if suf == ".npy":
        arr = np.load(p).astype(np.float32)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            return arr[..., :3].copy()
        raise ValueError(f"{p.name}: unexpected npy shape {arr.shape}")
    if suf == ".npz":
        z = np.load(p)
        for key in ("gt_color", "color", "rgb", "image", "primary"):
            if key in z:
                arr = z[key].astype(np.float32)
                return arr[..., :3].copy()
        for key in z.files:
            arr = z[key]
            if arr.ndim == 3 and arr.shape[-1] >= 3:
                return arr[..., :3].astype(np.float32)
        raise ValueError(f"{p.name}: no RGB array in npz")
    if suf in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        from PIL import Image  # optional dependency
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        # Inverse sRGB -> linear
        return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4).astype(np.float32)
    raise ValueError(f"{p.name}: unsupported frame format '{suf}'")


def find_sequence_frame(base_dir: Path, case_name: str, clip_name: str,
                        frame_idx: int, stems: tuple[str, ...]) -> Path | None:
    """Locate frame `frame_idx` under `<base>/<clip>/`, `<base>/<case>/`, or `<base>/`."""
    exts = (".bin", ".npy", ".npz", ".png")
    subdirs = [base_dir / clip_name, base_dir / case_name, base_dir]
    for sd in subdirs:
        if not sd.is_dir():
            continue
        for stem_tpl in stems:
            stem = stem_tpl.format(fi=frame_idx)
            for ext in exts:
                cand = sd / f"{stem}{ext}"
                if cand.is_file():
                    return cand
    return None


_PU21_METRIC_KEYS = (
    "pu21_psnr_db", "pu21_mae", "pu21_bias_mean", "pu21_bias_p95",
    "pu21_bias_abs_p95", "chroma_bias_rg", "chroma_bias_yb",
)


def evaluate_frames_vs_reference(
    test_frames: list[np.ndarray],
    ref_frames: list[np.ndarray],
    clip_dir: Path | None,
    rw: int,
    rh: int,
    ow: int,
    oh: int,
    flip_mod: Any,
    fvvdp_mod: Any,
    cvvdp_mod: Any = None,
    vdp_backend: str | None = None,
    ref_white_nits: float = DEFAULT_REF_WHITE_NITS,
) -> dict[str, Any]:
    """Compute HDR-FLIP, attribution masks, PU21 stats, warped t_mae, PSNR, and VDP JOD.

    HDR-FLIP exposure stops are estimated once from the whole reference clip
    and reused for every frame so exposure cannot drift frame-to-frame.
    """
    flip_means: list[float] = []
    flip_p99s: list[float] = []
    flip_statics: list[float | None] = []
    flip_motions: list[float | None] = []
    flip_disoccs: list[float | None] = []
    flip_depth_edges: list[float | None] = []
    flip_highlights: list[float | None] = []
    t_maes: list[float | None] = []
    t_rmses: list[float | None] = []
    psnr_dbs: list[float] = []
    mulaw_psnr_dbs: list[float] = []
    rmses: list[float] = []
    max_abs_diffs: list[float] = []
    pu21_keys = _PU21_METRIC_KEYS
    pu21_frames: dict[str, list[float]] = {k: [] for k in pu21_keys}

    hdr_exposure_range = estimate_clip_hdr_exposures(ref_frames)
    flip_params = hdr_flip_parameters(hdr_exposure_range)

    prev_test_rgb: np.ndarray | None = None
    prev_ref_rgb: np.ndarray | None = None
    prev_depth_up: np.ndarray | None = None

    for fi, (test_rgb, ref_rgb) in enumerate(zip(test_frames, ref_frames)):
        diff = np.abs(test_rgb - ref_rgb)
        mse = float(np.mean(diff * diff))
        rmse = float(np.sqrt(mse))
        psnr = 99.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))
        mu_diff = _apply_mulaw_eval(test_rgb) - _apply_mulaw_eval(ref_rgb)
        mu_mse = float(np.mean(mu_diff * mu_diff))
        mu_psnr = 99.0 if mu_mse < 1e-12 else float(10.0 * np.log10(1.0 / mu_mse))
        rmses.append(rmse)
        psnr_dbs.append(psnr)
        mulaw_psnr_dbs.append(mu_psnr)
        max_abs_diffs.append(float(diff.max()))

        pu21_stats = compute_pu21_stats(
            test_rgb, ref_rgb, ref_white_nits=ref_white_nits
        )
        for key in pu21_keys:
            pu21_frames[key].append(float(pu21_stats[key]))

        err_map: np.ndarray | None = None
        if flip_mod is not None:
            err_map, mean_err, _params = flip_evaluate(
                flip_mod, ref_rgb, test_rgb, "HDR", parameters=flip_params,
            )
            flip_means.append(float(mean_err))
            flip_p99s.append(float(np.percentile(err_map, 99)))

        diag_ok = False
        depth_up: np.ndarray | None = None
        if clip_dir is not None:
            try:
                mv_uv, depth_curr = load_clip_mv_depth(clip_dir, fi, rw, rh)
            except Exception:  # noqa: BLE001
                mv_uv, depth_curr = None, None
            if mv_uv is not None and depth_curr is not None:
                try:
                    mv_up = upsample_bilinear_2d(mv_uv, oh, ow)
                    depth_up = upsample_bilinear_2d(depth_curr, oh, ow)
                    attr_err = err_map
                    if attr_err is None:
                        attr_err = pu21_error_map(
                            test_rgb, ref_rgb, ref_white_nits=ref_white_nits
                        )
                    masked = compute_masked_flip(
                        attr_err, mv_up, depth_up, prev_depth_up, ref_rgb=ref_rgb,
                    )
                except Exception:  # noqa: BLE001
                    depth_up = None
                    masked = None
                if masked is not None:
                    tma: float | None = None
                    trm: float | None = None
                    if fi >= 1 and prev_test_rgb is not None and prev_ref_rgb is not None:
                        try:
                            tma, trm = compute_temporal_residual(
                                test_rgb, prev_test_rgb,
                                ref_rgb, prev_ref_rgb,
                                mv_up, depth_up, prev_depth_up,
                            )
                        except Exception:  # noqa: BLE001
                            tma, trm = None, None
                    flip_statics.append(masked["flip_static"])
                    flip_motions.append(masked["flip_motion"])
                    flip_disoccs.append(masked["flip_disocc"])
                    flip_depth_edges.append(masked["flip_depth_edge"])
                    flip_highlights.append(masked["flip_highlight"])
                    t_maes.append(tma)
                    t_rmses.append(trm)
                    diag_ok = True
        if not diag_ok:
            flip_statics.append(None)
            flip_motions.append(None)
            flip_disoccs.append(None)
            flip_depth_edges.append(None)
            flip_highlights.append(None)
            t_maes.append(None)
            t_rmses.append(None)
        prev_test_rgb = test_rgb
        prev_ref_rgb = ref_rgb
        prev_depth_up = depth_up

    backend = vdp_backend
    if backend is None:
        if cvvdp_mod is not None:
            backend = "cvvdp"
        elif fvvdp_mod is not None:
            backend = "fvvdp"
    fvvdp_jod: float | None = None
    cvvdp_jod: float | None = None
    if backend == "cvvdp" and cvvdp_mod is not None:
        if test_frames:
            try:
                cvvdp_jod = compute_cvvdp_jod(
                    cvvdp_mod, test_frames, ref_frames,
                    ref_white_nits=ref_white_nits,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] ColorVideoVDP evaluation failed: {exc}", file=sys.stderr)
    elif backend == "fvvdp" and fvvdp_mod is not None:
        if test_frames:
            try:
                fvvdp_jod = compute_fvvdp_jod(
                    fvvdp_mod, test_frames, ref_frames,
                    ref_white_nits=ref_white_nits,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] FovVideoVDP evaluation failed: {exc}", file=sys.stderr)

    result: dict[str, Any] = {
        "flip_mean": flip_means,
        "flip_p99": flip_p99s,
        "flip_static": flip_statics,
        "flip_motion": flip_motions,
        "flip_disocc": flip_disoccs,
        "flip_depth_edge": flip_depth_edges,
        "flip_highlight": flip_highlights,
        "t_mae": t_maes,
        "t_rmse": t_rmses,
        "psnr_db": psnr_dbs,
        "mulaw_psnr_db": mulaw_psnr_dbs,
        "rmse": rmses,
        "max_abs_diff": max_abs_diffs,
        "fvvdp_jod": fvvdp_jod,
        "cvvdp_jod": cvvdp_jod,
        "vdp_backend": backend,
        "hdr_exposure_range": [hdr_exposure_range[0], hdr_exposure_range[1]],
        "ref_white_nits": float(ref_white_nits),
    }
    for key in pu21_keys:
        result[key] = pu21_frames[key]
    return result


def summarize_gt_metrics(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate ground-truth comparison metrics across cases that have `gt_metrics`."""
    gt_cases = [c["gt_metrics"] for c in cases if isinstance(c.get("gt_metrics"), dict)]
    if not gt_cases:
        return {}
    flip_means = [v for g in gt_cases for v in (g.get("flip_mean") or []) if isinstance(v, (int, float))]
    flip_p99s = [v for g in gt_cases for v in (g.get("flip_p99") or []) if isinstance(v, (int, float))]
    flip_st = [v for g in gt_cases for v in (g.get("flip_static") or []) if isinstance(v, (int, float))]
    flip_mo = [v for g in gt_cases for v in (g.get("flip_motion") or []) if isinstance(v, (int, float))]
    flip_di = [v for g in gt_cases for v in (g.get("flip_disocc") or []) if isinstance(v, (int, float))]
    t_maes = [v for g in gt_cases for v in (g.get("t_mae") or []) if isinstance(v, (int, float))]
    psnrs = [v for g in gt_cases for v in (g.get("psnr_db") or []) if isinstance(v, (int, float))]
    mu_psnrs = [v for g in gt_cases for v in (g.get("mulaw_psnr_db") or []) if isinstance(v, (int, float))]
    flip_de = [v for g in gt_cases for v in (g.get("flip_depth_edge") or []) if isinstance(v, (int, float))]
    flip_hi = [v for g in gt_cases for v in (g.get("flip_highlight") or []) if isinstance(v, (int, float))]
    jods = [float(g["fvvdp_jod"]) for g in gt_cases if isinstance(g.get("fvvdp_jod"), (int, float))]
    cvjods = [float(g["cvvdp_jod"]) for g in gt_cases if isinstance(g.get("cvvdp_jod"), (int, float))]

    def _pu21_vals(key: str) -> list[float]:
        return [
            float(v)
            for g in gt_cases
            for v in (g.get(key) or [])
            if isinstance(v, (int, float))
        ]

    pu21_psnrs = _pu21_vals("pu21_psnr_db")
    pu21_maes = _pu21_vals("pu21_mae")
    # Worst-clip |mean PU21 bias|: average per clip first, then take abs/max.
    clip_bias: list[float] = []
    for g in gt_cases:
        vals = [float(v) for v in (g.get("pu21_bias_mean") or []) if isinstance(v, (int, float))]
        if vals:
            clip_bias.append(float(np.mean(vals)))
    chroma_rg = _pu21_vals("chroma_bias_rg")
    chroma_yb = _pu21_vals("chroma_bias_yb")
    return {
        "mean_flip": float(np.mean(flip_means)) if flip_means else None,
        "max_flip_mean": max(flip_means) if flip_means else None,
        "max_flip_p99": max(flip_p99s) if flip_p99s else None,
        "mean_flip_static": float(np.mean(flip_st)) if flip_st else None,
        "mean_flip_motion": float(np.mean(flip_mo)) if flip_mo else None,
        "mean_flip_disocc": float(np.mean(flip_di)) if flip_di else None,
        "mean_flip_depth_edge": float(np.mean(flip_de)) if flip_de else None,
        "max_flip_depth_edge": max(flip_de) if flip_de else None,
        "mean_flip_highlight": float(np.mean(flip_hi)) if flip_hi else None,
        "max_flip_highlight": max(flip_hi) if flip_hi else None,
        "mean_t_mae": float(np.mean(t_maes)) if t_maes else None,
        "max_t_mae": max(t_maes) if t_maes else None,
        "mean_psnr_db": float(np.mean(psnrs)) if psnrs else None,
        "mean_mulaw_psnr_db": float(np.mean(mu_psnrs)) if mu_psnrs else None,
        "mean_fvvdp_jod": float(np.mean(jods)) if jods else None,
        "min_fvvdp_jod": min(jods) if jods else None,
        "mean_cvvdp_jod": float(np.mean(cvjods)) if cvjods else None,
        "min_cvvdp_jod": min(cvjods) if cvjods else None,
        "mean_pu21_psnr_db": float(np.mean(pu21_psnrs)) if pu21_psnrs else None,
        "mean_pu21_mae": float(np.mean(pu21_maes)) if pu21_maes else None,
        "max_pu21_bias_abs": max(abs(v) for v in clip_bias) if clip_bias else None,
        "mean_chroma_bias_rg": float(np.mean(chroma_rg)) if chroma_rg else None,
        "mean_chroma_bias_yb": float(np.mean(chroma_yb)) if chroma_yb else None,
    }


def print_gt_table(label: str, cases: list[dict[str, Any]]) -> None:
    gt_rows = [(c["name"], c["gt_metrics"]) for c in cases if isinstance(c.get("gt_metrics"), dict)]
    if not gt_rows:
        return
    print()
    print(f"== Ground-Truth comparison ({label}) ==")
    have_flip = any(g.get("flip_mean") for _, g in gt_rows)
    have_jod = any(isinstance(g.get("fvvdp_jod"), (int, float)) for _, g in gt_rows)
    hdr = f"{'case':<12} {'psnr_lin':>8} {'psnr_mu':>8}"
    if have_flip:
        hdr += f"  {'flip_avg':>8} {'flip_max':>8} {'flip_st':>8} {'flip_mo':>8} {'flip_di':>8}"
    hdr += f"  {'t_mae':>8}"
    if have_jod:
        hdr += f"  {'fvvdp':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, g in gt_rows:
        ps = _num_list(g.get("psnr_db"))
        mp = _num_list(g.get("mulaw_psnr_db"))
        row = f"{name:<12} {(f'{np.mean(ps):.2f}' if ps else '-'):>8} {(f'{np.mean(mp):.2f}' if mp else '-'):>8}"
        if have_flip:
            fm = _num_list(g.get("flip_mean"))
            fs = _num_list(g.get("flip_static"))
            fmo = _num_list(g.get("flip_motion"))
            fdi = _num_list(g.get("flip_disocc"))
            row += (
                f"  {(f'{np.mean(fm):.4f}' if fm else '-'):>8}"
                f" {(f'{max(fm):.4f}' if fm else '-'):>8}"
                f" {(f'{np.mean(fs):.4f}' if fs else '-'):>8}"
                f" {(f'{np.mean(fmo):.4f}' if fmo else '-'):>8}"
                f" {(f'{np.mean(fdi):.4f}' if fdi else '-'):>8}"
            )
        tm = _num_list(g.get("t_mae"))
        row += f"  {(f'{np.mean(tm):.4f}' if tm else '-'):>8}"
        if have_jod:
            j = g.get("fvvdp_jod")
            row += f"  {(f'{float(j):.2f}' if isinstance(j, (int, float)) else '-'):>7}"
        print(row)


def load_clip_mv_depth(clip_dir: Path, frame_idx: int, rw: int, rh: int
                       ) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Read f{idx:02d}_mv.bin (float16 rhxrwx2) and _depth.bin (float32 rhxrw)."""
    mv_path = Path(clip_dir) / f"f{frame_idx:02d}_mv.bin"
    depth_path = Path(clip_dir) / f"f{frame_idx:02d}_depth.bin"
    if not mv_path.is_file() or not depth_path.is_file():
        return None, None
    mv = np.frombuffer(mv_path.read_bytes(), dtype="<f2")
    depth = np.frombuffer(depth_path.read_bytes(), dtype="<f4")
    if mv.size != rw * rh * 2 or depth.size != rw * rh:
        return None, None
    return (
        mv.reshape(rh, rw, 2).astype(np.float32),
        depth.reshape(rh, rw).astype(np.float32),
    )


def upsample_bilinear_2d(arr: np.ndarray, oh: int, ow: int) -> np.ndarray:
    """Bilinear resample (rh, rw[, C]) -> (oh, ow[, C]) with pixel centers."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim not in (2, 3):
        raise ValueError("expected a 2D or 3D array")
    rh, rw = a.shape[:2]
    if oh <= 0 or ow <= 0:
        raise ValueError("output dimensions must be positive")
    xs = (
        ((np.arange(ow, dtype=np.float32) + np.float32(0.5)) * np.float32(rw))
        / np.float32(ow) - np.float32(0.5)
    )
    ys = (
        ((np.arange(oh, dtype=np.float32) + np.float32(0.5)) * np.float32(rh))
        / np.float32(oh) - np.float32(0.5)
    )
    xs = np.clip(xs, np.float32(0.0), np.float32(rw - 1))
    ys = np.clip(ys, np.float32(0.0), np.float32(rh - 1))
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = np.minimum(x0 + 1, rw - 1)
    y1 = np.minimum(y0 + 1, rh - 1)
    wx = xs - x0.astype(np.float32)
    wy = ys - y0.astype(np.float32)
    if a.ndim == 3:
        wx = wx[None, :, None]
        wy = wy[:, None, None]
    else:
        wx = wx[None, :]
        wy = wy[:, None]
    tl = a[y0[:, None], x0[None, :]]
    tr = a[y0[:, None], x1[None, :]]
    bl = a[y1[:, None], x0[None, :]]
    br = a[y1[:, None], x1[None, :]]
    out = (
        (np.float32(1.0) - wy) * ((np.float32(1.0) - wx) * tl + wx * tr)
        + wy * ((np.float32(1.0) - wx) * bl + wx * br)
    )
    return out.astype(np.float32, copy=False)


def compute_temporal_residual(cand_curr: np.ndarray, cand_prev: np.ndarray,
                              ref_curr: np.ndarray, ref_prev: np.ndarray,
                              mv_uv: np.ndarray,
                              depth_curr: np.ndarray | None = None,
                              depth_prev: np.ndarray | None = None,
                              depth_thr: float = 0.05
                              ) -> tuple[float | None, float | None]:
    """Temporal residual between candidate and reference frame deltas."""
    mv = np.asarray(mv_uv, dtype=np.float32)
    warp_cand, in_bounds = warp_bilinear(cand_prev, mv)
    warp_ref, _ = warp_bilinear(ref_prev, mv)
    if depth_curr is not None:
        disocc, in_bounds = compute_disocclusion_mask(
            depth_curr, depth_prev, mv, depth_thr
        )
    else:
        disocc = ~in_bounds
    cc = np.asarray(cand_curr, dtype=np.float32)
    rc = np.asarray(ref_curr, dtype=np.float32)
    err = (cc - warp_cand) - (rc - warp_ref)
    valid = in_bounds & (~disocc)
    finite = (
        np.isfinite(cc) & np.isfinite(warp_cand)
        & np.isfinite(rc) & np.isfinite(warp_ref)
    )
    if finite.ndim > 2:
        finite = np.all(finite, axis=-1)
    valid = valid & finite
    if not np.any(valid):
        return None, None
    errs = err[valid]
    t_mae = float(np.mean(np.abs(errs)))
    t_rmse = float(np.sqrt(np.mean(errs ** 2)))
    return t_mae, t_rmse


# name, render, output, frames
TIMING_LEGS: list[tuple[str, str, str, int]] = [
    ("1080p_q", "1280x720", "1920x1080", 3),
    ("720p_q", "853x480", "1280x720", 3),
]


class FileLock:
    """Cross-process retry lock (msvcrt.locking on Windows, flock elsewhere)."""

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
                        raise TimeoutError(
                            f"timed out waiting for lock after {self.timeout_s}s"
                        )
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


def default_gpu_lock_path() -> Path:
    """Machine-wide GPU lock shared by every checkout (see AGENTS.md GPU arbiter).

    Resolution: `FSR411_GPU_LOCK` env var if set, else `%TEMP%/fsr4-gpu-benchmark.lock`
    (the OS temp dir is identical from every checkout on the machine). Pass
    `--lock-file` explicitly to pin a project-specific shared path.
    """
    env = os.environ.get("FSR411_GPU_LOCK")
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "fsr4-gpu-benchmark.lock"


def _runner_path(p: str | Path) -> str:
    """Translate an absolute POSIX path to Wine's Z:\\ mapping."""
    if os.name == "nt":
        return str(p)
    return "Z:" + os.path.abspath(str(p)).replace("/", "\\")


def _runner_prefix(runner: str | None) -> list[str]:
    if runner:
        return shlex.split(runner)
    if os.name != "nt":
        wine = shutil.which("wine") or shutil.which("wine64")
        if wine:
            return [wine]
    return []


def find_oracle(explicit: str | None, dll: Path) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"oracle executable not found: {p.name}")
        return p
    if dll.name.lower().endswith("_vk.dll"):
        vk_next = dll.resolve().parent / "ffx_vk_oracle.exe"
        if vk_next.is_file():
            return vk_next
        vk_patterns = [
            str(VK_DIR / "build*" / "Release" / "ffx_vk_oracle.exe"),
            str(VK_DIR / "build*" / "ffx_vk_oracle.exe"),
        ]
        vk_candidates: list[Path] = []
        for pat in vk_patterns:
            vk_candidates.extend(Path(p) for p in glob.glob(pat) if Path(p).is_file())
        if vk_candidates:
            vk_candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return vk_candidates[0]
    next_to_dll = dll.resolve().parent / "ffx_oracle.exe"
    if next_to_dll.is_file():
        return next_to_dll
    patterns = [
        str(HOST_DIR / "build*" / "Release" / "ffx_oracle.exe"),
        str(HOST_DIR / "build*" / "ffx_oracle.exe"),
    ]
    candidates: list[Path] = []
    for pat in patterns:
        candidates.extend(Path(p) for p in glob.glob(pat) if Path(p).is_file())
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]
    raise FileNotFoundError("ffx_oracle.exe not found (use --oracle)")


def run_oracle(
    oracle: Path,
    dll: Path,
    render: str,
    output: str,
    frames: int,
    extra: list[str],
    ref: Path | None,
    adapter: str | None,
    report_diff: bool = False,
    runner: list[str] | None = None,
    warp: bool = False,
    stable_power: bool = False,
    warmup: int = 0,
) -> dict[str, Any]:
    if runner:
        oracle_s = _runner_path(oracle)
        dll_s = _runner_path(dll)
        ref_s = _runner_path(ref) if ref is not None else None
    else:
        oracle_s = str(oracle)
        dll_s = str(dll)
        ref_s = str(ref) if ref is not None else None
    cmd = [
        oracle_s,
        "--dll",
        dll_s,
        "--render",
        render,
        "--output",
        output,
        "--frames",
        str(frames),
        "--json",
    ]
    if ref_s is not None:
        cmd += ["--ref", ref_s]
    if adapter:
        cmd += ["--adapter", adapter]
    if warp:
        cmd.append("--warp")
    if report_diff:
        cmd.append("--report-diff")
    if stable_power:
        cmd.append("--stable-power")
    if warmup > 0:
        cmd += ["--warmup", str(warmup)]
    cmd += extra
    if runner:
        cmd = list(runner) + cmd
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        return {"exit_code": -1, "data": None, "error": "oracle timed out"}
    except OSError as exc:
        return {"exit_code": -1, "data": None, "error": f"oracle launch failed: {exc.strerror}"}
    data = None
    error = None
    stdout = proc.stdout.strip()
    if stdout:
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError:
            error = "invalid JSON from oracle"
    else:
        error = "empty oracle output"
    if error is None and not isinstance(data, dict):
        error = "unexpected oracle output"
    if error is None and data.get("schema") != "ffx_oracle_v1":
        error = "unsupported oracle schema"
    return {"exit_code": proc.returncode, "data": data, "error": error}


_REF_METRIC_KEYS = (
    "mismatch_bytes", "max_abs_diff", "rmse", "psnr_db", "signed_bias",
    "p999_abs_diff", "q_corr", "q_resid", "border_max_abs_diff",
    "border_p99_rel", "border_p99_mulaw", "border_rmse", "interior_rmse",
    "border_max_rel", "nan_inf_count",
)


def _finite_or_zero(v: float) -> float:
    return v if math.isfinite(v) else 0.0


def _default_ref_frame_cmp(mismatch_bytes: int = 0) -> dict[str, Any]:
    return {
        "mismatch_bytes": int(mismatch_bytes),
        "exact": False,
        "max_abs_diff": 0.0,
        "rmse": 0.0,
        "psnr_db": 999.0,
        "signed_bias": 0.0,
        "p999_abs_diff": 0.0,
        "q_corr": 1.0,
        "q_resid": 0.0,
        "border_max_abs_diff": 0.0,
        "border_p99_rel": 0.0,
        "border_p99_mulaw": 0.0,
        "border_rmse": 0.0,
        "interior_rmse": 0.0,
        "border_max_rel": 0.0,
        "nan_inf_count": 0,
    }


def compute_ref_frame_cmp(a_bytes: bytes, b_bytes: bytes, ow: int, oh: int) -> dict[str, Any]:
    """Compare two raw R11G11B10_FLOAT frames, matching oracle.cpp's RefFrameCmp."""
    len_a = len(a_bytes)
    len_b = len(b_bytes)
    common = min(len_a, len_b)
    mism = abs(len_a - len_b)
    if common > 0:
        ba = np.frombuffer(a_bytes, dtype=np.uint8, count=common)
        bb = np.frombuffer(b_bytes, dtype=np.uint8, count=common)
        mism += int(np.count_nonzero(ba != bb))
    exact = mism == 0 and len_a == len_b

    npix = common // 4
    if npix == 0 or ow <= 0 or oh <= 0:
        out = _default_ref_frame_cmp(mism)
        out["exact"] = exact
        return out

    full_bytes = ow * oh * 4
    if len_a >= full_bytes and len_b >= full_bytes and npix == ow * oh:
        ca = decode_r11g11b10(a_bytes, ow, oh).reshape(npix, 3).astype(np.float64)
        cb = decode_r11g11b10(b_bytes, ow, oh).reshape(npix, 3).astype(np.float64)
    elif common < full_bytes:
        pad_n = full_bytes - common
        pa = a_bytes[:common] + b"\x00" * pad_n
        pb = b_bytes[:common] + b"\x00" * pad_n
        ca = decode_r11g11b10(pa, ow, oh).reshape(-1, 3)[:npix].astype(np.float64)
        cb = decode_r11g11b10(pb, ow, oh).reshape(-1, 3)[:npix].astype(np.float64)
    else:
        npix = ow * oh
        ca = decode_r11g11b10(a_bytes[:full_bytes], ow, oh).reshape(npix, 3).astype(np.float64)
        cb = decode_r11g11b10(b_bytes[:full_bytes], ow, oh).reshape(npix, 3).astype(np.float64)

    wa = np.frombuffer(a_bytes, dtype="<u4", count=npix)
    wb = np.frombuffer(b_bytes, dtype="<u4", count=npix)
    nonfin_a = np.stack([
        ((wa & np.uint32(0x7C0)) == np.uint32(0x7C0)),
        (((wa >> np.uint32(11)) & np.uint32(0x7C0)) == np.uint32(0x7C0)),
        (((wa >> np.uint32(22)) & np.uint32(0x3E0)) == np.uint32(0x3E0)),
    ], axis=-1)
    nonfin_b = np.stack([
        ((wb & np.uint32(0x7C0)) == np.uint32(0x7C0)),
        (((wb >> np.uint32(11)) & np.uint32(0x7C0)) == np.uint32(0x7C0)),
        (((wb >> np.uint32(22)) & np.uint32(0x3E0)) == np.uint32(0x3E0)),
    ], axis=-1)
    nan_inf_count = int(np.count_nonzero(nonfin_a) + np.count_nonzero(nonfin_b))
    fin_a = ~nonfin_a
    fin_b = ~nonfin_b
    fin_pair = fin_a & fin_b

    ca_fin = np.where(fin_a, ca, 0.0)
    cb_fin = np.where(fin_b, cb, 0.0)
    lum_a = 0.2126 * ca_fin[:, 0] + 0.7152 * ca_fin[:, 1] + 0.0722 * ca_fin[:, 2]
    lum_b = 0.2126 * cb_fin[:, 0] + 0.7152 * cb_fin[:, 1] + 0.0722 * cb_fin[:, 2]
    ref_peak = max(0.0, float(np.max(cb_fin)))
    channel_count = npix * 3

    raw_diff = ca - cb
    abs_ch = np.where(fin_pair & np.isfinite(raw_diff), np.abs(raw_diff), 1e30)
    signed_ch = np.where(fin_pair & np.isfinite(raw_diff), raw_diff, 1e30)
    d2_ch = abs_ch * abs_ch
    d2_pix = np.sum(d2_ch, axis=1)

    rel_raw = np.abs(raw_diff) / (np.abs(cb) + 0.25)
    rel_ch = np.where(fin_pair & np.isfinite(raw_diff) & np.isfinite(rel_raw), rel_raw, 1e30)
    rel_pix = np.max(rel_ch, axis=1)
    rel_pix = np.where(np.isfinite(rel_pix), rel_pix, 1e30)

    mulaw_denom = math.log1p(150.0 * 4.0)
    mu_a = np.log1p(150.0 * np.clip(ca_fin, 0.0, 10.0)) / mulaw_denom
    mu_b = np.log1p(150.0 * np.clip(cb_fin, 0.0, 10.0)) / mulaw_denom
    mrel_pix = np.max(np.abs(mu_a - mu_b), axis=1)
    mrel_pix = np.where(np.isfinite(mrel_pix), mrel_pix, 1e30)

    diff_mask = wa != wb
    dp_all = np.max(abs_ch, axis=1)
    dp = np.where(diff_mask, dp_all, 0.0)

    max_abs_diff = float(np.max(dp))
    max_abs_diff = max_abs_diff if math.isfinite(max_abs_diff) else 1e30
    sq = float(np.sum(d2_ch[diff_mask])) if np.any(diff_mask) else 0.0
    signed_sum = float(np.sum(signed_ch[diff_mask])) if np.any(diff_mask) else 0.0
    rmse = math.sqrt(sq / float(channel_count)) if channel_count else 0.0
    psnr_db = (
        20.0 * math.log10(max(1.0, ref_peak) / rmse)
        if (rmse > 0.0 and math.isfinite(rmse))
        else 999.0
    )
    signed_bias = signed_sum / float(channel_count) if channel_count else 0.0

    j = np.arange(npix, dtype=np.int64)
    x = j % ow
    y = j // ow
    is_border = (x < 4) | (x + 4 >= ow) | (y < 4) | (y + 4 >= oh)
    is_interior = ~is_border
    border_n = int(np.count_nonzero(is_border))
    interior_n = int(np.count_nonzero(is_interior))
    border_sq = float(np.sum(d2_pix[is_border])) if border_n else 0.0
    interior_sq = float(np.sum(d2_pix[is_interior])) if interior_n else 0.0
    border_rmse = math.sqrt(border_sq / (3.0 * float(border_n))) if border_n else 0.0
    interior_rmse = math.sqrt(interior_sq / (3.0 * float(interior_n))) if interior_n else 0.0
    border_max_abs_diff = float(np.max(dp[is_border])) if border_n else 0.0
    border_max_rel = float(np.max(rel_pix[is_border])) if border_n else 0.0
    border_max_rel = border_max_rel if math.isfinite(border_max_rel) else 1e30

    border_p99_rel = 0.0
    border_p99_mulaw = 0.0
    if border_n:
        border_rel = np.sort(rel_ch[is_border].reshape(-1))
        idx = min(int(math.floor(0.99 * float(border_rel.size - 1))), border_rel.size - 1)
        border_p99_rel = float(border_rel[idx])
        border_mulaw = np.sort(mrel_pix[is_border])
        idx = min(int(math.floor(0.99 * float(border_mulaw.size - 1))), border_mulaw.size - 1)
        border_p99_mulaw = float(border_mulaw[idx])

    abs_diffs = np.sort(dp)
    idx = min(int(math.floor(0.999 * float(abs_diffs.size - 1))), abs_diffs.size - 1)
    p999_abs_diff = float(abs_diffs[idx])

    lum_a_s = np.sort(lum_a)
    lum_b_s = np.sort(lum_b)
    q = 64
    last = lum_a_s.size - 1
    q_idx = np.minimum(
        np.floor(np.arange(q, dtype=np.float64) * float(last) / float(q - 1) + 0.5).astype(np.int64),
        last,
    )
    qc = lum_a_s[q_idx]
    qr = lum_b_s[q_idx]
    mc = float(np.mean(qc))
    mr = float(np.mean(qr))
    xc = qc - mc
    yr = qr - mr
    cov = float(np.sum(xc * yr))
    vc = float(np.sum(xc * xc))
    vr = float(np.sum(yr * yr))
    if vc <= 0.0 or vr <= 0.0:
        q_corr = 1.0 if (vc <= 0.0 and vr <= 0.0 and abs(mc - mr) <= 1e-12) else 0.0
    else:
        q_corr = cov / math.sqrt(vc * vr)
    rel_q = np.sort(np.abs(qc - qr) / np.maximum(np.abs(qr), 1e-4))
    q_resid = 0.5 * float(rel_q[q // 2 - 1] + rel_q[q // 2])

    return {
        "mismatch_bytes": int(mism),
        "exact": exact,
        "max_abs_diff": _finite_or_zero(max_abs_diff),
        "rmse": _finite_or_zero(rmse),
        "psnr_db": _finite_or_zero(psnr_db),
        "signed_bias": _finite_or_zero(signed_bias),
        "p999_abs_diff": _finite_or_zero(p999_abs_diff),
        "q_corr": _finite_or_zero(q_corr),
        "q_resid": _finite_or_zero(q_resid),
        "border_max_abs_diff": _finite_or_zero(border_max_abs_diff),
        "border_p99_rel": _finite_or_zero(border_p99_rel),
        "border_p99_mulaw": _finite_or_zero(border_p99_mulaw),
        "border_rmse": _finite_or_zero(border_rmse),
        "interior_rmse": _finite_or_zero(interior_rmse),
        "border_max_rel": _finite_or_zero(border_max_rel),
        "nan_inf_count": nan_inf_count,
    }


def _split_dump_dir(extra: list[str], runner: list[str] | None = None) -> tuple[list[str], Path | None]:
    cleaned: list[str] = []
    dump_dir: Path | None = None
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok == "--dump-dir" and i + 1 < len(extra):
            raw_dir = extra[i + 1]
            i += 2
        elif tok.startswith("--dump-dir="):
            raw_dir = tok.split("=", 1)[1]
            i += 1
        else:
            cleaned.append(tok)
            i += 1
            continue
        if (
            runner
            and os.name != "nt"
            and len(raw_dir) >= 2
            and raw_dir[1] == ":"
            and raw_dir[0].lower() == "z"
        ):
            dump_dir = Path(raw_dir[2:].replace("\\", "/"))
        else:
            dump_dir = Path(raw_dir)
    return cleaned, dump_dir


def _oracle_run_ok(data: dict[str, Any], expected_frames: int) -> bool:
    if not bool(data.get("ok")):
        return False
    if int(data.get("create_rc", -1)) != 0:
        return False
    fl = data.get("frames") or []
    if len(fl) != expected_frames:
        return False
    return all(
        f.get("rc") == 0 and f.get("removed") == 0 and f.get("badexp") == 0
        for f in fl
    )


def run_oracle_cross_backend(
    oracle: Path,
    dll: Path,
    ref_oracle: Path,
    ref: Path,
    render: str,
    output: str,
    frames: int,
    extra: list[str],
    adapter: str | None,
    report_diff: bool = False,
    runner: list[str] | None = None,
    warp: bool = False,
    stable_power: bool = False,
    warmup: int = 0,
) -> dict[str, Any]:
    """Run primary and ref on separate oracle executables and synthesize oracle's ref block."""
    base_extra, caller_dump_dir = _split_dump_dir(extra, runner=runner)
    with tempfile.TemporaryDirectory(prefix="fsr4_xback_") as td:
        td_path = Path(td)
        pdir = td_path / "primary"
        rdir = td_path / "ref"
        pdir.mkdir(parents=True, exist_ok=True)
        rdir.mkdir(parents=True, exist_ok=True)
        pdir_arg = _runner_path(pdir) if runner else str(pdir)
        rdir_arg = _runner_path(rdir) if runner else str(rdir)

        primary_run = run_oracle(
            oracle, dll, render, output, frames,
            base_extra + ["--dump-dir", pdir_arg], None,
            adapter, report_diff=False, runner=runner,
            warp=warp, stable_power=stable_power, warmup=warmup,
        )
        if primary_run.get("data") is None:
            return primary_run

        ref_run = run_oracle(
            ref_oracle, ref, render, output, frames,
            base_extra + ["--dump-dir", rdir_arg], None,
            adapter, report_diff=False, runner=runner,
            warp=warp, stable_power=stable_power, warmup=warmup,
        )
        if ref_run.get("data") is None:
            primary_data = dict(primary_run["data"])
            primary_data["ok"] = False
            rc = ref_run["exit_code"]
            return {
                "exit_code": rc if rc != 0 else 2,
                "data": primary_data,
                "error": f"ref oracle failed: {ref_run.get('error') or f'exit code {rc}'}",
            }

        primary_data = dict(primary_run["data"])
        ref_data = ref_run["data"]
        ow, oh = (int(v) for v in output.split("x"))
        p_frames = primary_data.get("frames") or []
        r_frames = ref_data.get("frames") or []
        n_cmp = max(len(p_frames), len(r_frames))

        if caller_dump_dir is not None:
            caller_dump_dir.mkdir(parents=True, exist_ok=True)

        ref_frame_entries: list[dict[str, Any]] = []
        for i in range(n_cmp):
            p_bin = pdir / f"primary_f{i:02d}.bin"
            r_bin = rdir / f"primary_f{i:02d}.bin"
            have_a = p_bin.is_file()
            have_b = r_bin.is_file()
            if caller_dump_dir is not None:
                if have_a:
                    shutil.copy2(p_bin, caller_dump_dir / f"primary_f{i:02d}.bin")
                if have_b:
                    shutil.copy2(r_bin, caller_dump_dir / f"ref_f{i:02d}.bin")
            if have_a and have_b:
                cmp_metrics = compute_ref_frame_cmp(p_bin.read_bytes(), r_bin.read_bytes(), ow, oh)
            else:
                cmp_metrics = _default_ref_frame_cmp(p_bin.stat().st_size if have_a else 0)
            rf = r_frames[i] if i < len(r_frames) else {}
            ref_frame_entries.append({
                "frame": i,
                "rc": rf.get("rc", 0),
                "removed": rf.get("removed", 0),
                "fnv": rf.get("fnv", "0000000000000000"),
                "badexp": rf.get("badexp", 0),
                **cmp_metrics,
            })

        primary_ok = primary_run["exit_code"] == 0 and _oracle_run_ok(primary_data, frames)
        ref_ok = ref_run["exit_code"] == 0 and _oracle_run_ok(ref_data, frames)
        exact_ok = len(ref_frame_entries) == frames and all(
            bool(entry["exact"]) for entry in ref_frame_entries
        )
        ok = primary_ok and ref_ok and len(ref_frame_entries) == frames
        if not report_diff and not exact_ok:
            ok = False

        primary_data["ref"] = {
            "dll": ref_data.get("dll") or ref.name,
            "provider_version": ref_data.get("provider_version") or "",
            "create_rc": ref_data.get("create_rc", 0),
            "ok": ref_ok,
            "frames": ref_frame_entries,
        }
        primary_data["ok"] = ok
        return {
            "exit_code": 0 if ok else 1,
            "data": primary_data,
            "error": primary_run.get("error"),
        }


def summarize_case(name: str, render: str, output: str, frames: int,
                   extra: list[str], run: dict[str, Any],
                   tier: str = "exact",
                   flip_means: list[float] | None = None,
                   flip_p99s: list[float] | None = None,
                   flip_error: str | None = None,
                   t_mae: list[float | None] | None = None,
                   t_rmse: list[float | None] | None = None,
                   flip_static: list[float | None] | None = None,
                   flip_motion: list[float | None] | None = None,
                   flip_disocc: list[float | None] | None = None,
                   flip_depth_edge: list[float | None] | None = None,
                   flip_highlight: list[float | None] | None = None,
                   fvvdp_jod: float | None = None,
                   cvvdp_jod: float | None = None,
                   vdp_backend: str | None = None,
                   hdr_exposure_range: list[float] | None = None,
                   pu21_metrics: dict[str, list[float]] | None = None) -> dict[str, Any]:
    data = run.get("data")
    exit_code = run["exit_code"]
    error = run.get("error")
    if data is None:
        result: dict[str, Any] = {
            "name": name,
            "render": render,
            "output": output,
            "frames": frames,
            "flags": list(extra),
            "passed": False,
            "exit_code": exit_code,
            "fnv": [],
            "badexp": [],
            "removed": [],
            "nz_ratio": [],
            "d_temp": [],
            "exact": False,
            "tier": tier,
            "flip_mean": list(flip_means) if flip_means is not None else [],
            "flip_p99": list(flip_p99s) if flip_p99s is not None else [],
            "flip_static": list(flip_static) if flip_static is not None else [],
            "flip_motion": list(flip_motion) if flip_motion is not None else [],
            "flip_disocc": list(flip_disocc) if flip_disocc is not None else [],
            "t_mae": list(t_mae) if t_mae is not None else [],
            "t_rmse": list(t_rmse) if t_rmse is not None else [],
            "flip_depth_edge": list(flip_depth_edge) if flip_depth_edge is not None else [],
            "flip_highlight": list(flip_highlight) if flip_highlight is not None else [],
            "fvvdp_jod": float(fvvdp_jod) if fvvdp_jod is not None else None,
            "cvvdp_jod": float(cvvdp_jod) if cvvdp_jod is not None else None,
            "vdp_backend": vdp_backend,
            "hdr_exposure_range": list(hdr_exposure_range) if hdr_exposure_range is not None else None,
            "sanity_passed": False,
            "target_passed": False,
            "sanity_error": error or f"oracle exit code {exit_code}",
            "target_error": None,
            "error": error or f"oracle exit code {exit_code}",
        }
        for key in _REF_METRIC_KEYS:
            result[key] = []
        for key in _PU21_METRIC_KEYS:
            result[key] = []
        return result
    frame_list = data.get("frames") or []
    ref = data.get("ref")
    ref_frames = (ref or {}).get("frames") or []
    have_ref = ref is not None
    exact = True
    if have_ref:
        exact = all(bool(f.get("exact")) for f in ref_frames) and len(ref_frames) == len(frame_list)

    hard_ok = (
        exit_code == 0
        and bool(data.get("ok"))
        and len(frame_list) == frames
        and all(
            f.get("rc") == 0 and f.get("removed") == 0 and f.get("badexp") == 0
            for f in frame_list
        )
    )

    sanity_ok = True
    sanity_error: str | None = None
    target_ok = True
    target_error: str | None = None
    if tier == "exact":
        if not exact:
            sanity_ok, sanity_error = False, "reference mismatch"
            target_ok, target_error = False, "reference mismatch"
    elif not have_ref or len(ref_frames) != len(frame_list):
        msg = f"{tier} tier requires --ref with matching frames"
        sanity_ok, sanity_error = False, msg
        target_ok, target_error = False, msg
    else:
        for f in ref_frames:
            psnr = f.get("psnr_db")
            bias = f.get("signed_bias")
            q_corr = f.get("q_corr")
            if tier == "inexact":
                if psnr is None or psnr < 48.0:
                    sanity_ok, sanity_error = False, "psnr_db < 48.0"
                elif bias is None or abs(bias) > 0.005:
                    sanity_ok, sanity_error = False, "|signed_bias| > 0.005"
                elif q_corr is None or q_corr < 0.9999:
                    sanity_ok, sanity_error = False, "q_corr < 0.9999"
                elif f.get("p999_abs_diff") is None or f["p999_abs_diff"] > 0.02:
                    sanity_ok, sanity_error = False, "p999_abs_diff > 0.02"
                elif f.get("border_max_abs_diff") is None or f["border_max_abs_diff"] > 0.05:
                    sanity_ok, sanity_error = False, "border_max_abs_diff > 0.05"
            else:  # approximate
                if psnr is None or psnr < 38.0:
                    sanity_ok, sanity_error = False, "psnr_db < 38.0"
                elif bias is None or abs(bias) > 0.02:
                    sanity_ok, sanity_error = False, "|signed_bias| > 0.02"
                elif q_corr is None or q_corr < 0.995:
                    sanity_ok, sanity_error = False, "q_corr < 0.995"
                elif f.get("q_resid") is None or f["q_resid"] > 0.03:
                    sanity_ok, sanity_error = False, "q_resid > 0.03"
                elif (
                    f.get("border_rmse") is None
                    or f.get("interior_rmse") is None
                    or f["border_rmse"] > max(2.5 * f["interior_rmse"], 0.015)
                ):
                    sanity_ok, sanity_error = False, "border_rmse > max(2.5*interior_rmse, 0.015)"
                elif f.get("border_p99_mulaw") is None or f["border_p99_mulaw"] > 0.08:
                    sanity_ok, sanity_error = False, "border_p99_mulaw > 0.08"
                elif f.get("nan_inf_count") is None or f["nan_inf_count"] != 0:
                    sanity_ok, sanity_error = False, "nan_inf_count != 0"
            if not sanity_ok:
                break
        if sanity_ok and tier == "inexact":
            pass
        if sanity_ok and tier == "inexact" and name == "temporal_mv_1080":
            rmse = [f.get("rmse") for f in ref_frames]
            if len(rmse) >= 2 and isinstance(rmse[1], (int, float)) and isinstance(rmse[-1], (int, float)):
                if rmse[-1] > max(1.5 * rmse[1], 1e-4):
                    sanity_ok, sanity_error = False, "temporal error amplification"
            else:
                sanity_ok, sanity_error = False, "temporal metrics missing"
        elif sanity_ok and tier == "approximate" and frames >= 4:
            rmse = [f.get("rmse") for f in ref_frames]
            if len(rmse) >= 2 and isinstance(rmse[1], (int, float)) and isinstance(rmse[-1], (int, float)):
                if rmse[-1] > max(2.0 * rmse[1], 5e-4):
                    sanity_ok, sanity_error = False, "temporal error amplification"
            else:
                sanity_ok, sanity_error = False, "temporal metrics missing"
    if sanity_ok and flip_error:
        sanity_ok, sanity_error = False, flip_error
    if flip_means is not None:
        if sanity_ok and len(flip_means) >= 2 and flip_means[-1] > max(2.0 * flip_means[1], 0.005):
            sanity_ok, sanity_error = False, "HDR-FLIP temporal growth"
        if tier == "approximate":
            flip_mean_max, flip_p99_max = 0.065, 0.20
        else:
            flip_mean_max, flip_p99_max = 0.035, 0.12
        if target_ok and any(m > flip_mean_max for m in flip_means):
            target_ok, target_error = False, f"HDR-FLIP mean > {flip_mean_max:.3f}"
        if target_ok and flip_p99s is not None and any(p > flip_p99_max for p in flip_p99s):
            target_ok, target_error = False, f"HDR-FLIP p99 > {flip_p99_max:.2f}"

    sanity_ok = sanity_ok and hard_ok
    passed = sanity_ok and target_ok
    tier_error = sanity_error or target_error
    result = {
        "name": name,
        "render": render,
        "output": output,
        "frames": frames,
        "flags": list(extra),
        "passed": passed,
        "exit_code": exit_code,
        "fnv": [f.get("fnv") for f in frame_list],
        "badexp": [f.get("badexp") for f in frame_list],
        "removed": [f.get("removed") for f in frame_list],
        "nz_ratio": [f.get("nz_ratio") for f in frame_list],
        "d_temp": [f.get("d_temp") for f in frame_list],
        "exact": exact,
        "tier": tier,
        "flip_mean": list(flip_means) if flip_means is not None else [],
        "flip_p99": list(flip_p99s) if flip_p99s is not None else [],
        "flip_static": list(flip_static) if flip_static is not None else [],
        "flip_motion": list(flip_motion) if flip_motion is not None else [],
        "flip_disocc": list(flip_disocc) if flip_disocc is not None else [],
        "t_mae": list(t_mae) if t_mae is not None else [],
        "t_rmse": list(t_rmse) if t_rmse is not None else [],
        "flip_depth_edge": list(flip_depth_edge) if flip_depth_edge is not None else [],
        "flip_highlight": list(flip_highlight) if flip_highlight is not None else [],
        "fvvdp_jod": float(fvvdp_jod) if fvvdp_jod is not None else None,
        "cvvdp_jod": float(cvvdp_jod) if cvvdp_jod is not None else None,
        "vdp_backend": vdp_backend,
        "hdr_exposure_range": list(hdr_exposure_range) if hdr_exposure_range is not None else None,
        "sanity_passed": sanity_ok,
        "target_passed": target_ok,
        "sanity_error": sanity_error,
        "target_error": target_error,
        "error": error if error else tier_error,
    }
    for key in _PU21_METRIC_KEYS:
        result[key] = list(pu21_metrics.get(key, [])) if pu21_metrics else []
    for key in _REF_METRIC_KEYS:
        result[key] = [f.get(key) for f in ref_frames]
    return result


def _num_list(vals: Any) -> list[float]:
    return [float(v) for v in (vals or []) if isinstance(v, (int, float))]


def regression_check(case: dict[str, Any], base: dict[str, Any]) -> tuple[bool, str | None]:
    """No-regression verdict against a recorded baseline case."""
    if base.get("passed") and not case.get("sanity_passed"):
        return False, "baseline passed, candidate fails sanity"
    c_psnr = _num_list(case.get("psnr_db"))
    b_psnr = _num_list(base.get("psnr_db"))
    if c_psnr and b_psnr and min(c_psnr) < min(b_psnr) - 0.25:
        return False, f"psnr_db {min(c_psnr):.2f} < baseline {min(b_psnr):.2f} - 0.25"
    for key, rel, abs_tol in (
        ("border_p99_mulaw", 1.15, 0.002),
        ("flip_mean", 1.15, 0.002),
        ("flip_p99", 1.15, 0.005),
        ("border_rmse", 1.25, 0.002),
    ):
        c = _num_list(case.get(key))
        b = _num_list(base.get(key))
        if c and b and max(c) > rel * max(b) + abs_tol:
            return False, f"{key} {max(c):.4g} > {rel}x baseline {max(b):.4g} + {abs_tol}"
    return True, None


def summarize_timing(name: str, render: str, output: str, frames: int,
                     run: dict[str, Any]) -> dict[str, Any]:
    data = run.get("data")
    exit_code = run["exit_code"]
    if data is None:
        return {
            "name": name,
            "render": render,
            "output": output,
            "frames": frames,
            "passed": False,
            "exit_code": exit_code,
            "passes_ms": [],
            "total_ms": None,
            "error": run.get("error") or f"oracle exit code {exit_code}",
        }
    frame_list = data.get("frames") or []
    passes_us: list[float] = []
    if frame_list:
        passes_us = [float(v) for v in (frame_list[-1].get("passes_us") or [])]
    passes_ms = [v / 1000.0 for v in passes_us]
    passed = exit_code == 0 and bool(data.get("ok")) and len(frame_list) == frames
    return {
        "name": name,
        "render": render,
        "output": output,
        "frames": frames,
        "passed": passed,
        "exit_code": exit_code,
        "passes_ms": [round(v, 4) for v in passes_ms],
        "total_ms": round(sum(passes_ms), 4) if passes_ms else None,
        "error": None,
    }


def summarize_metrics(cases: list[dict[str, Any]]) -> dict[str, Any]:
    psnrs = [v for c in cases for v in c.get("psnr_db", []) if isinstance(v, (int, float))]
    absdiffs = [v for c in cases for v in c.get("max_abs_diff", []) if isinstance(v, (int, float))]
    biases = [abs(v) for c in cases for v in c.get("signed_bias", []) if isinstance(v, (int, float))]
    qcorrs = [v for c in cases for v in c.get("q_corr", []) if isinstance(v, (int, float))]
    bp99s = [v for c in cases for v in c.get("border_p99_rel", []) if isinstance(v, (int, float))]
    bp99m = [v for c in cases for v in c.get("border_p99_mulaw", []) if isinstance(v, (int, float))]
    brmse = [v for c in cases for v in c.get("border_rmse", []) if isinstance(v, (int, float))]
    flip_means = [v for c in cases for v in c.get("flip_mean", []) if isinstance(v, (int, float))]
    flip_p99s = [v for c in cases for v in c.get("flip_p99", []) if isinstance(v, (int, float))]
    t_maes = [v for c in cases for v in (c.get("t_mae") or []) if isinstance(v, (int, float))]
    t_rmses = [v for c in cases for v in (c.get("t_rmse") or []) if isinstance(v, (int, float))]
    flip_statics = [v for c in cases for v in (c.get("flip_static") or []) if isinstance(v, (int, float))]
    flip_motions = [v for c in cases for v in (c.get("flip_motion") or []) if isinstance(v, (int, float))]
    flip_disoccs = [v for c in cases for v in (c.get("flip_disocc") or []) if isinstance(v, (int, float))]
    flip_des = [v for c in cases for v in (c.get("flip_depth_edge") or []) if isinstance(v, (int, float))]
    flip_his = [v for c in cases for v in (c.get("flip_highlight") or []) if isinstance(v, (int, float))]
    fvvdp_jods = [
        float(c["fvvdp_jod"]) for c in cases
        if isinstance(c.get("fvvdp_jod"), (int, float))
    ]
    cvvdp_jods = [
        float(c["cvvdp_jod"]) for c in cases
        if isinstance(c.get("cvvdp_jod"), (int, float))
    ]
    pu21_biases: list[float] = []
    for c in cases:
        vals = [float(v) for v in (c.get("pu21_bias_mean") or []) if isinstance(v, (int, float))]
        if vals:
            pu21_biases.append(float(np.mean(vals)))
    growth: float | None = None
    temporal = next((c for c in cases if c["name"] == "temporal_mv_1080"), None)
    if temporal is not None:
        rmse = temporal.get("rmse") or []
        if (len(rmse) >= 2 and isinstance(rmse[1], (int, float))
                and isinstance(rmse[-1], (int, float))):
            growth = rmse[-1] / max(rmse[1], 1e-9)
    return {
        "min_psnr_db": min(psnrs) if psnrs else None,
        "max_abs_diff": max(absdiffs) if absdiffs else None,
        "max_signed_bias": max(biases) if biases else None,
        "min_q_corr": min(qcorrs) if qcorrs else None,
        "max_border_p99_rel": max(bp99s) if bp99s else None,
        "max_border_p99_mulaw": max(bp99m) if bp99m else None,
        "max_border_rmse": max(brmse) if brmse else None,
        "max_flip_mean": max(flip_means) if flip_means else None,
        "max_flip_p99": max(flip_p99s) if flip_p99s else None,
        "max_t_mae": max(t_maes) if t_maes else None,
        "max_t_rmse": max(t_rmses) if t_rmses else None,
        "max_flip_static": max(flip_statics) if flip_statics else None,
        "max_flip_motion": max(flip_motions) if flip_motions else None,
        "max_flip_disocc": max(flip_disoccs) if flip_disoccs else None,
        "max_flip_depth_edge": max(flip_des) if flip_des else None,
        "max_flip_highlight": max(flip_his) if flip_his else None,
        "min_fvvdp_jod": min(fvvdp_jods) if fvvdp_jods else None,
        "min_cvvdp_jod": min(cvvdp_jods) if cvvdp_jods else None,
        "max_pu21_bias_abs": max(abs(v) for v in pu21_biases) if pu21_biases else None,
        "temporal_growth_ratio": growth,
    }


def print_table(adapter: str, provider_version: str, dll_name: str,
                cases: list[dict[str, Any]], timings: list[dict[str, Any]],
                ref_name: str | None, have_ref: bool,
                tier: str = "exact", pci_id: str = "",
                driver_version: str = "") -> None:
    print("== FSR4 provider GPU verification ==")
    print(f"adapter:  {adapter or '(unknown)'}")
    if pci_id or driver_version:
        print(f"pci_id:   {pci_id or '(unknown)'}  driver: {driver_version or '(unknown)'}")
    print(f"provider: {dll_name}  version={provider_version or '(unknown)'}")
    print(f"tier:     {tier}")
    if have_ref:
        print(f"reference: {ref_name}")
    print()
    have_flip = any(c.get("flip_mean") for c in cases)

    def _has_numeric(vals: Any) -> bool:
        return any(isinstance(v, (int, float)) for v in (vals or []))

    have_flip_diag = any(
        _has_numeric(c.get("flip_static"))
        or _has_numeric(c.get("flip_motion"))
        or _has_numeric(c.get("flip_disocc"))
        for c in cases
    )
    have_t_diag = any(_has_numeric(c.get("t_mae")) for c in cases)
    have_fvvdp = any(isinstance(c.get("fvvdp_jod"), (int, float)) for c in cases)
    header = f"{'case':<14} {'geometry':<27} {'frames':>6}  {'result':<6} {'fnv[0]':<17} {'badexp':>6} {'removed':>7}"
    if have_flip:
        header += f"  {'flip_mean':>9} {'flip_p99':>8}"
    if have_flip_diag:
        header += f"  {'flip_st':>8} {'flip_mo':>8} {'flip_di':>8}"
    if have_t_diag:
        header += f"  {'t_mae':>8}"
    if have_fvvdp:
        header += f"  {'fvvdp':>7}"
    if have_ref:
        if tier == "approximate":
            header += f"  {'min_psnr':>8} {'b99_mu':>8} {'b_rmse':>8} {'ratio':>6}"
        else:
            header += f"  {'ref':<10} {'mismatch':>8}"
    print(header)
    print("-" * len(header))
    for c in cases:
        geom = f"{c['render']} -> {c['output']}"
        result = "PASS" if c["passed"] else "FAIL"
        fnv0 = c["fnv"][0] if c["fnv"] else "-"
        badexp = sum(int(v or 0) for v in c["badexp"])
        removed = any(int(v or 0) != 0 for v in c["removed"])
        row = f"{c['name']:<14} {geom:<27} {c['frames']:>6}  {result:<6} {fnv0:<17} {badexp:>6} {'yes' if removed else 'no':>7}"
        if have_flip:
            fmeans = [v for v in c.get("flip_mean", []) if isinstance(v, (int, float))]
            fp99s = [v for v in c.get("flip_p99", []) if isinstance(v, (int, float))]
            fm = f"{max(fmeans):.4f}" if fmeans else "-"
            fp = f"{max(fp99s):.4f}" if fp99s else "-"
            row += f"  {fm:>9} {fp:>8}"
        if have_flip_diag:
            fst = [v for v in (c.get("flip_static") or []) if isinstance(v, (int, float))]
            fmo = [v for v in (c.get("flip_motion") or []) if isinstance(v, (int, float))]
            fdi = [v for v in (c.get("flip_disocc") or []) if isinstance(v, (int, float))]
            fs = f"{max(fst):.4f}" if fst else "-"
            fms = f"{max(fmo):.4f}" if fmo else "-"
            fds = f"{max(fdi):.4f}" if fdi else "-"
            row += f"  {fs:>8} {fms:>8} {fds:>8}"
        if have_t_diag:
            tma = [v for v in (c.get("t_mae") or []) if isinstance(v, (int, float))]
            ts = f"{max(tma):.4f}" if tma else "-"
            row += f"  {ts:>8}"
        if have_fvvdp:
            fj = c.get("fvvdp_jod")
            fvs = f"{fj:.2f}" if isinstance(fj, (int, float)) else "-"
            row += f"  {fvs:>7}"
        if have_ref:
            mism = sum(int(v or 0) for v in c["mismatch_bytes"])
            if tier == "exact":
                row += f"  {'exact' if c['exact'] else 'DIFF':<10} {mism:>8}"
            elif tier == "inexact":
                psnrs = [v for v in c.get("psnr_db", []) if isinstance(v, (int, float))]
                tag = f"{min(psnrs):.1f}dB" if psnrs else "-"
                row += f"  {tag:<10} {mism:>8}"
            else:
                psnrs = [v for v in c.get("psnr_db", []) if isinstance(v, (int, float))]
                bp99s = [v for v in c.get("border_p99_mulaw", []) if isinstance(v, (int, float))]
                brm = [v for v in c.get("border_rmse", []) if isinstance(v, (int, float))]
                ratios = [
                    b / max(2.5 * i, 0.015)
                    for b, i in zip(c.get("border_rmse", []), c.get("interior_rmse", []))
                    if isinstance(b, (int, float)) and isinstance(i, (int, float))
                ]
                psnr_s = f"{min(psnrs):.2f}" if psnrs else "-"
                bp_s = f"{max(bp99s):.4f}" if bp99s else "-"
                br_s = f"{max(brm):.4f}" if brm else "-"
                r_s = f"{max(ratios):.2f}" if ratios else "-"
                row += f"  {psnr_s:>8} {bp_s:>8} {br_s:>8} {r_s:>6}"
        print(row)
        if c.get("error"):
            print(f"    error: {c['error']}")
    if timings:
        print()
        print("per-pass GPU timings (last frame, ms):")
        for t in timings:
            if t["passes_ms"]:
                per_pass = " ".join(f"p{i}={v:.3f}" for i, v in enumerate(t["passes_ms"]))
                print(f"  {t['name']:<8} total={t['total_ms']:.3f}ms  {per_pass}")
            else:
                status = "ok" if t["passed"] else "FAIL"
                detail = f" ({t['error']})" if t.get("error") else " (no timestamps)"
                print(f"  {t['name']:<8} {status}{detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify an FFX-compatible upscaler provider DLL on synthetic GPU inputs."
    )
    parser.add_argument("--dll", default=None, help="provider DLL to test (omit when using --primary-dumps)")
    parser.add_argument("--ref", default=None, help="reference provider DLL for byte comparison")
    parser.add_argument("--primary-dumps", default=None,
                        help="offline directory of pre-rendered upscaler frames (clipN/fNN.{bin,npy,npz,png} or "
                             "real_N/primary_fNN.bin) for cross-upscaler evaluation (HelixSR, FSR2/3, XeSS, DLSS) "
                             "without requiring --dll or ffx_oracle")
    parser.add_argument("--gt-dir", default=None,
                        help="directory of native ground-truth frames (clipN/fNN_gt.{bin,npy,npz,png} or fNN.*) "
                             "for unbiased ground-truth HDR-FLIP / FVVDP / temporal evaluation")
    parser.add_argument("--compare-gt", action="store_true",
                        help="evaluate against native ground-truth frames stored alongside clips in --clips-dir "
                             "(alias for --gt-dir <clips-dir>)")
    parser.add_argument("--dump-out", default=None,
                        help="optional directory to save rendered real-clip outputs (clipN/fNN.bin) for later "
                             "offline cross-upscaler comparisons")
    parser.add_argument("--label", default=None,
                        help="display label for the evaluated upscaler (default: DLL name or primary-dumps folder)")
    parser.add_argument("--oracle", default=None, help="path to ffx_oracle.exe (auto-located if omitted)")
    parser.add_argument(
        "--ref-oracle",
        default=None,
        help="Optional separate oracle executable for --ref (defaults to --oracle; enables cross-backend Vulkan vs D3D12 comparison)",
    )
    parser.add_argument("--adapter", default=None, help="adapter description substring")
    parser.add_argument("--dxc", default=None,
                        help="path to dxc for the report's dxc_version metadata (default: auto-detect)")
    parser.add_argument("--warp", action="store_true", help="run on Microsoft WARP software D3D12 adapter")
    parser.add_argument("--cases", default=None, help="comma-separated subset of matrix case names to run")
    parser.add_argument(
        "--runner",
        default=None,
        help="command prefix to invoke Windows binaries under Wine/Proton (e.g. wine or \"proton run\")",
    )
    parser.add_argument(
        "--lock-file",
        default=None,
        help="cross-process GPU lock file (default: autoresearch/.gpu.lock)",
    )
    parser.add_argument("--skip-timings", action="store_true", help="run the correctness matrix only")
    parser.add_argument("--tier", choices=("exact", "inexact", "approximate"), default="exact",
                        help="accuracy tier gate (default: exact)")
    parser.add_argument("--target", default=None,
                        help="target id recorded in the report (default: provider version)")
    parser.add_argument("--stable-power", action="store_true",
                        help="request SetStablePowerState(TRUE) in ffx_oracle (needs Windows Developer Mode; warns if unavailable)")
    parser.add_argument("--warmup-frames", type=int, default=0,
                        help="unmeasured warmup dispatches per oracle case (default 0)")
    parser.add_argument("--git-sha", default=None,
                        help="git SHA recorded in the report (default: $GITHUB_SHA or git rev-parse --short HEAD)")
    parser.add_argument("--release-tag", default=None,
                        help="release tag recorded in the report (default: $GITHUB_REF_NAME when it is a tag)")
    parser.add_argument("--suite", choices=SUITE_CHOICES, default="legacy",
                        help="case suite to run (default: legacy)")
    parser.add_argument("--clips-dir", default=None,
                        help="directory containing clip0..clip3 for the real suite "
                             "(default: $FSR411_CLIPS_DIR or downloads/vega_fast_v3_clips)")
    parser.add_argument("--flip-pkg", default=None,
                        help="directory containing flip_evaluator.py for the real suite")
    parser.add_argument("--fvvdp", action="store_true",
                        help="also compute video-quality JOD on real clips (legacy flag; prefers ColorVideoVDP when installed)")
    parser.add_argument("--cvvdp", action="store_true",
                        help="also compute ColorVideoVDP JOD on real clips (requires optional pycvvdp; falls back to pyfvvdp)")
    parser.add_argument("--baseline", default=None,
                        help="baseline verify JSON for the no-regression gate (per-case metric envelope)")
    parser.add_argument("--json-out", default=None, help="write a privacy-free JSON report")
    args = parser.parse_args(argv)

    primary_dumps = Path(args.primary_dumps) if args.primary_dumps else None
    if primary_dumps is not None and not primary_dumps.is_dir():
        print(f"[fatal] --primary-dumps directory not found: {primary_dumps.name}", file=sys.stderr)
        return 2
    dll = Path(args.dll) if args.dll else None
    if dll is None and primary_dumps is None:
        print("[fatal] either --dll or --primary-dumps is required", file=sys.stderr)
        return 2
    if dll is not None and not dll.is_file():
        print(f"[fatal] provider DLL not found: {dll.name}", file=sys.stderr)
        return 2
    ref = Path(args.ref) if args.ref else None
    if ref is not None and not ref.is_file():
        print(f"[fatal] reference DLL not found: {ref.name}", file=sys.stderr)
        return 2
    oracle: Path | None = None
    if dll is not None:
        try:
            oracle = find_oracle(args.oracle, dll)
        except FileNotFoundError as exc:
            print(f"[fatal] {exc}", file=sys.stderr)
            return 2
    ref_oracle: Path | None = None
    if ref is not None and oracle is not None:
        if args.ref_oracle:
            try:
                ref_oracle = find_oracle(args.ref_oracle, ref)
            except FileNotFoundError as exc:
                print(f"[fatal] {exc}", file=sys.stderr)
                return 2
        else:
            ref_oracle = oracle
    cross_backend = (
        ref is not None
        and oracle is not None
        and ref_oracle is not None
        and ref_oracle.resolve() != oracle.resolve()
    )
    dump_out = Path(args.dump_out) if args.dump_out else None
    if dump_out is not None:
        dump_out.mkdir(parents=True, exist_ok=True)
    run_label = args.label or (dll.name if dll is not None else primary_dumps.name)
    runner = _runner_prefix(args.runner) or None
    clips_dir = (
        Path(args.clips_dir)
        if args.clips_dir
        else Path(os.environ["FSR411_CLIPS_DIR"])
        if os.environ.get("FSR411_CLIPS_DIR")
        else REPO_ROOT / DEFAULT_CLIPS_REL
    )
    gt_dir: Path | None = Path(args.gt_dir) if args.gt_dir else (clips_dir if args.compare_gt else None)
    if gt_dir is not None and not gt_dir.is_dir():
        print(f"[fatal] --gt-dir directory not found: {gt_dir.name}", file=sys.stderr)
        return 2
    if primary_dumps is not None and gt_dir is None:
        print("[fatal] --primary-dumps requires --gt-dir (or --compare-gt)", file=sys.stderr)
        return 2
    selected_cases = suite_cases(args.suite, clips_dir, runner=bool(runner))
    has_real = any(name.startswith("real_") for name, *_ in selected_cases)
    flip_mod = load_flip_evaluator(args.flip_pkg) if (has_real or gt_dir is not None) else None
    vdp_backend: str | None = None
    fvvdp_mod = None
    cvvdp_mod = None
    if (has_real or gt_dir is not None) and (args.fvvdp or args.cvvdp):
        vdp_backend, vdp_mod = load_vdp_evaluator(prefer_cvvdp=True)
        if vdp_backend == "cvvdp":
            cvvdp_mod = vdp_mod
        elif vdp_backend == "fvvdp":
            fvvdp_mod = vdp_mod
    clips_ok = clips_dir.is_dir()

    lock_path = (
        Path(args.lock_file)
        if args.lock_file
        else REPO_ROOT / "autoresearch" / ".gpu.lock"
    )

    cases: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    adapter = ""
    pci_id = ""
    driver_version = ""
    provider_version = ""
    provider_version_id: int | None = None
    ref_version: str | None = None
    vram_mb = 0
    uma = False
    stable_power_active = False
    warmup_frames = max(0, int(args.warmup_frames))
    env_info = collect_environment(
        args.dxc, " ".join(runner) if runner else None, args.warp
    )

    try:
        with FileLock(lock_path):
            if args.cases:
                wanted = [s.strip() for s in args.cases.split(",") if s.strip()]
                known = {c[0] for c in selected_cases}
                unknown = [w for w in wanted if w not in known]
                if unknown:
                    print(f"[fatal] unknown --cases: {', '.join(unknown)}", file=sys.stderr)
                    return 2
                selected_cases = [c for c in selected_cases if c[0] in set(wanted)]
            for name, render, output, frames, extra in selected_cases:
                is_real = name.startswith("real_")
                flip_means: list[float] | None = None
                flip_p99s: list[float] | None = None
                flip_error: str | None = None
                t_maes: list[float | None] = []
                t_rmses: list[float | None] = []
                flip_statics: list[float | None] = []
                flip_motions: list[float | None] = []
                flip_disoccs: list[float | None] = []
                flip_depth_edges: list[float | None] = []
                flip_highlights: list[float | None] = []
                fvvdp_jod: float | None = None
                cvvdp_jod: float | None = None
                pu21_metrics: dict[str, list[float]] | None = None
                hdr_exposure_range: list[float] | None = None
                gt_metrics: dict[str, Any] | None = None
                if is_real and primary_dumps is None and not clips_ok:
                    run = {"exit_code": -1, "data": None, "error": "clips dir not found"}
                    cases.append(summarize_case(name, render, output, frames, extra, run,
                                                tier=args.tier))
                    continue
                if is_real and ref is not None and flip_mod is None:
                    run = {"exit_code": -1, "data": None,
                           "error": "flip_evaluator not available"}
                    cases.append(summarize_case(name, render, output, frames, extra, run,
                                                tier=args.tier))
                    continue
                if is_real:
                    rw, rh = (int(v) for v in render.split("x"))
                    ow, oh = (int(v) for v in output.split("x"))
                    idx_m = re.match(r"real_(\d+)$", name)
                    clip_name = f"clip{idx_m.group(1)}" if idx_m else name
                    clip_dir: Path | None = None
                    for ei, tok in enumerate(extra):
                        if tok == "--clip-dir" and ei + 1 < len(extra):
                            clip_dir = Path(extra[ei + 1])
                            break
                        if tok.startswith("--clip-dir="):
                            clip_dir = Path(tok.split("=", 1)[1])
                            break
                    if clip_dir is None or not clip_dir.is_dir():
                        cand_cd = clips_dir / clip_name
                        clip_dir = cand_cd if cand_cd.is_dir() else None

                    if primary_dumps is not None:
                        # Offline cross-upscaler evaluation (no DLL/oracle needed)
                        try:
                            test_frames_list: list[np.ndarray] = []
                            gt_frames_list: list[np.ndarray] = []
                            for fi in range(frames):
                                tp = find_sequence_frame(
                                    primary_dumps, name, clip_name, fi,
                                    ("f{fi:02d}", "primary_f{fi:02d}", "f{fi:02d}_out", "frame_{fi:04d}"),
                                )
                                gp = find_sequence_frame(
                                    gt_dir, name, clip_name, fi,  # type: ignore[arg-type]
                                    ("f{fi:02d}_gt", "gt_f{fi:02d}", "f{fi:02d}", "frame_{fi:04d}"),
                                )
                                if tp is None:
                                    raise FileNotFoundError(f"primary dump missing for {clip_name} f{fi:02d}")
                                if gp is None:
                                    raise FileNotFoundError(f"GT frame missing for {clip_name} f{fi:02d}")
                                test_frames_list.append(load_hdr_frame(tp, ow, oh))
                                gt_frames_list.append(load_hdr_frame(gp, ow, oh))
                            gt_metrics = evaluate_frames_vs_reference(
                                test_frames_list, gt_frames_list, clip_dir,
                                rw, rh, ow, oh, flip_mod, fvvdp_mod,
                                cvvdp_mod=cvvdp_mod, vdp_backend=vdp_backend,
                            )
                            run = {
                                "exit_code": 0,
                                "data": {
                                    "schema": "ffx_oracle_v1",
                                    "ok": True,
                                    "create_rc": 0,
                                    "adapter": "offline-dumps",
                                    "provider_version": run_label,
                                    "frames": [
                                        {"frame": fi, "rc": 0, "removed": 0, "badexp": 0,
                                         "nz_ratio": 1.0, "d_temp": None, "fnv": "offline"}
                                        for fi in range(frames)
                                    ],
                                },
                                "error": None,
                            }
                        except Exception as exc:
                            run = {"exit_code": -1, "data": None, "error": f"offline GT eval failed: {exc}"}
                    else:
                        tmpdir = tempfile.mkdtemp(prefix="fsr4_flip_")
                        try:
                            dump_arg = _runner_path(tmpdir) if runner else tmpdir
                            assert oracle is not None and dll is not None
                            if cross_backend:
                                assert ref_oracle is not None and ref is not None
                                run = run_oracle_cross_backend(
                                    oracle, dll, ref_oracle, ref, render, output, frames,
                                    list(extra) + ["--dump-dir", dump_arg],
                                    args.adapter, report_diff=args.tier != "exact", runner=runner,
                                    warp=args.warp, stable_power=args.stable_power,
                                    warmup=warmup_frames,
                                )
                            else:
                                run = run_oracle(
                                    oracle, dll, render, output, frames,
                                    list(extra) + ["--dump-dir", dump_arg], ref,
                                    args.adapter, report_diff=args.tier != "exact", runner=runner,
                                    warp=args.warp, stable_power=args.stable_power,
                                    warmup=warmup_frames,
                                )
                            if run.get("data") is not None:
                                test_frames_list = []
                                ref_frames_list = []
                                try:
                                    for fi in range(frames):
                                        primary_p = Path(tmpdir) / f"primary_f{fi:02d}.bin"
                                        if not primary_p.is_file():
                                            raise FileNotFoundError("dumped primary frame missing")
                                        if dump_out is not None:
                                            out_cdir = dump_out / clip_name
                                            out_cdir.mkdir(parents=True, exist_ok=True)
                                            shutil.copy2(primary_p, out_cdir / f"f{fi:02d}.bin")
                                        test_frames_list.append(decode_r11g11b10(primary_p.read_bytes(), ow, oh))
                                        if ref is not None:
                                            ref_p = Path(tmpdir) / f"ref_f{fi:02d}.bin"
                                            if not ref_p.is_file():
                                                raise FileNotFoundError("dumped ref frame missing")
                                            ref_frames_list.append(decode_r11g11b10(ref_p.read_bytes(), ow, oh))

                                    if ref is not None and ref_frames_list:
                                        ev = evaluate_frames_vs_reference(
                                            test_frames_list, ref_frames_list, clip_dir,
                                            rw, rh, ow, oh, flip_mod, fvvdp_mod,
                                            cvvdp_mod=cvvdp_mod, vdp_backend=vdp_backend,
                                        )
                                        flip_means = ev["flip_mean"]
                                        flip_p99s = ev["flip_p99"]
                                        flip_statics = ev["flip_static"]
                                        flip_motions = ev["flip_motion"]
                                        flip_disoccs = ev["flip_disocc"]
                                        flip_depth_edges = ev["flip_depth_edge"]
                                        flip_highlights = ev["flip_highlight"]
                                        t_maes = ev["t_mae"]
                                        t_rmses = ev["t_rmse"]
                                        fvvdp_jod = ev["fvvdp_jod"]
                                        cvvdp_jod = ev["cvvdp_jod"]
                                        pu21_metrics = {
                                            k: ev[k] for k in _PU21_METRIC_KEYS
                                            if isinstance(ev.get(k), list)
                                        }
                                        hdr_exposure_range = ev["hdr_exposure_range"]

                                    if gt_dir is not None:
                                        gt_frames_list = []
                                        gt_ok = True
                                        for fi in range(frames):
                                            gp = find_sequence_frame(
                                                gt_dir, name, clip_name, fi,
                                                ("f{fi:02d}_gt", "gt_f{fi:02d}", "f{fi:02d}", "frame_{fi:04d}"),
                                            )
                                            if gp is None:
                                                gt_ok = False
                                                break
                                            gt_frames_list.append(load_hdr_frame(gp, ow, oh))
                                        if gt_ok and gt_frames_list:
                                            gt_metrics = evaluate_frames_vs_reference(
                                                test_frames_list, gt_frames_list, clip_dir,
                                                rw, rh, ow, oh, flip_mod, fvvdp_mod,
                                                cvvdp_mod=cvvdp_mod, vdp_backend=vdp_backend,
                                            )
                                except Exception as exc:
                                    flip_error = f"HDR-FLIP evaluation failed: {exc}"
                        finally:
                            shutil.rmtree(tmpdir, ignore_errors=True)
                else:
                    if primary_dumps is not None:
                        continue
                    assert oracle is not None and dll is not None
                    if cross_backend:
                        assert ref_oracle is not None and ref is not None
                        run = run_oracle_cross_backend(
                            oracle, dll, ref_oracle, ref, render, output, frames, extra,
                            args.adapter, report_diff=args.tier != "exact", runner=runner,
                            warp=args.warp, stable_power=args.stable_power,
                            warmup=warmup_frames,
                        )
                    else:
                        run = run_oracle(oracle, dll, render, output, frames, extra, ref,
                                         args.adapter, report_diff=args.tier != "exact", runner=runner,
                                         warp=args.warp, stable_power=args.stable_power,
                                         warmup=warmup_frames)
                case = summarize_case(
                    name, render, output, frames, extra, run, tier=args.tier,
                    flip_means=flip_means, flip_p99s=flip_p99s, flip_error=flip_error,
                    t_mae=t_maes, t_rmse=t_rmses,
                    flip_static=flip_statics, flip_motion=flip_motions,
                    flip_disocc=flip_disoccs,
                    flip_depth_edge=flip_depth_edges, flip_highlight=flip_highlights,
                    fvvdp_jod=fvvdp_jod, cvvdp_jod=cvvdp_jod,
                    vdp_backend=vdp_backend, hdr_exposure_range=hdr_exposure_range,
                    pu21_metrics=pu21_metrics,
                )
                if gt_metrics is not None:
                    case["gt_metrics"] = gt_metrics
                cases.append(case)
                data = run.get("data")
                if isinstance(data, dict):
                    if not adapter and data.get("adapter"):
                        adapter = str(data["adapter"])
                    if not pci_id and data.get("pci_id"):
                        pci_id = str(data["pci_id"])
                    if not driver_version and data.get("driver_version"):
                        driver_version = str(data["driver_version"])
                    if not provider_version and data.get("provider_version"):
                        provider_version = str(data["provider_version"])
                    if provider_version_id is None and data.get("provider_version_id") is not None:
                        provider_version_id = int(data["provider_version_id"])
                    if data.get("vram_mb") is not None:
                        vram_mb = max(vram_mb, int(data.get("vram_mb") or 0))
                    if data.get("uma"):
                        uma = True
                    if data.get("stable_power_active"):
                        stable_power_active = True
                    if data.get("warmup_frames") is not None:
                        warmup_frames = int(data["warmup_frames"])
                    ref_info = data.get("ref")
                    if ref is not None and ref_version is None and isinstance(ref_info, dict):
                        if ref_info.get("provider_version"):
                            ref_version = str(ref_info["provider_version"])

            if not args.skip_timings and dll is not None and oracle is not None:
                timing_ref = None if cross_backend else ref
                for name, render, output, frames in TIMING_LEGS:
                    run = run_oracle(
                        oracle, dll, render, output, frames, ["--stages"], timing_ref, args.adapter,
                        report_diff=args.tier != "exact", runner=runner, warp=args.warp,
                        stable_power=args.stable_power, warmup=warmup_frames,
                    )
                    timings.append(summarize_timing(name, render, output, frames, run))
                    data = run.get("data")
                    if isinstance(data, dict):
                        if not adapter and data.get("adapter"):
                            adapter = str(data["adapter"])
                        if not pci_id and data.get("pci_id"):
                            pci_id = str(data["pci_id"])
                        if not driver_version and data.get("driver_version"):
                            driver_version = str(data["driver_version"])
                        if not provider_version and data.get("provider_version"):
                            provider_version = str(data["provider_version"])
                        if provider_version_id is None and data.get("provider_version_id") is not None:
                            provider_version_id = int(data["provider_version_id"])
    except TimeoutError as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        return 2

    if args.stable_power and not stable_power_active:
        print(
            "[warn] --stable-power requested but unavailable (Developer Mode off?); "
            "clocks unlocked, expect higher variance",
            file=sys.stderr,
        )

    baseline_cases: dict[str, Any] = {}
    if args.baseline:
        try:
            base_doc = json.loads(Path(args.baseline).read_text(encoding="utf8"))
            for bc in base_doc.get("cases", []):
                if isinstance(bc, dict) and bc.get("name"):
                    baseline_cases[str(bc["name"])] = bc
        except Exception as exc:
            print(f"[fatal] baseline JSON unreadable: {exc}", file=sys.stderr)
            return 2
    if baseline_cases:
        for c in cases:
            bc = baseline_cases.get(c["name"])
            if bc is None:
                c["regression_passed"] = True
                c["regression_error"] = None
                c["passed"] = bool(c.get("sanity_passed"))
            else:
                ok, rerr = regression_check(c, bc)
                c["regression_passed"] = ok
                c["regression_error"] = rerr
                c["passed"] = bool(c.get("sanity_passed")) and ok
        target_ok = all(bool(c.get("target_passed")) for c in cases)
        regression_ok = all(bool(c.get("regression_passed")) for c in cases)
        matrix_ok = all(c["passed"] for c in cases) and len(cases) == len(selected_cases)
        timings_ok = all(t["passed"] for t in timings)
        all_passed = matrix_ok and timings_ok
    else:
        target_ok = all(bool(c.get("target_passed")) for c in cases)
        regression_ok = None
        matrix_ok = all(c["passed"] for c in cases) and len(cases) == len(selected_cases)
        timings_ok = all(t["passed"] for t in timings)
        all_passed = matrix_ok and timings_ok

    print_table(
        adapter,
        provider_version,
        run_label,
        cases,
        timings,
        ref.name if ref is not None else None,
        ref is not None,
        tier=args.tier,
        pci_id=pci_id,
        driver_version=driver_version,
    )
    print_gt_table(run_label, cases)
    if args.tier == "approximate":
        print()
        print("NOTE: approximate targets additionally require visual side-by-side / "
              "real-scene verification (P4) in PRs.")
    print()
    print(f"matrix: {sum(1 for c in cases if c['passed'])}/{len(cases)} passed")
    print(f"target (absolute bar): {sum(1 for c in cases if c.get('target_passed'))}/{len(cases)} passed")
    if regression_ok is not None:
        print(f"no-regression vs baseline: {sum(1 for c in cases if c.get('regression_passed'))}/{len(cases)} passed")
    if timings:
        print(f"timings: {sum(1 for t in timings if t['passed'])}/{len(timings)} passed")
    print(f"overall: {'PASS' if all_passed else 'FAIL'}")

    if args.json_out:
        # measured_frames = total frames actually measured (readback) across the
        # correctness cases; warmup_frames = per-case unmeasured warmup count.
        measured_frames = sum(len(c.get("fnv") or []) for c in cases)
        git_sha = args.git_sha if args.git_sha is not None else _default_git_sha()
        release_tag = (
            args.release_tag if args.release_tag is not None else _default_release_tag()
        )
        report = {
            "report_schema_version": REPORT_SCHEMA_VERSION,
            "schema": SCHEMA,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": git_sha,
            "release_tag": release_tag,
            "target_id": args.target or provider_version or "",
            "adapter": adapter,
            "pci_id": pci_id,
            "driver_version": driver_version,
            "vram_mb": vram_mb,
            "uma": uma,
            "stable_power_active": stable_power_active,
            "warmup_frames": warmup_frames,
            "measured_frames": measured_frames,
            "suite_hash": compute_suite_hash(cases),
            "environment": env_info,
            "provider": {
                "dll": run_label,
                "version": provider_version,
                "version_id": provider_version_id,
            },
            "ref": (
                {"dll": ref.name, "version": ref_version}
                if ref is not None
                else None
            ),
            "gt_dir": gt_dir.name if gt_dir is not None else None,
            "suite": args.suite,
            "tier": args.tier,
            "all_passed": all_passed,
            "matrix_passed": matrix_ok,
            "timings_passed": timings_ok,
            "target_passed": target_ok,
            "regression_passed": regression_ok,
            "baseline": Path(args.baseline).name if args.baseline else None,
            "vdp_backend": vdp_backend,
            "summary": summarize_metrics(cases),
            "gt_summary": summarize_gt_metrics(cases) or None,
            "cases": cases,
            "timings": {t["name"]: t for t in timings},
        }
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print(f"report: {out_path.name}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
