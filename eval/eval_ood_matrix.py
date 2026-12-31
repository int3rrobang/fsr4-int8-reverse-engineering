#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Evaluate provider DLLs across the locked multi-mode + cross-engine OOD matrix on GPU.

Runs `ref_fp32` ONCE per matrix case (no redundant reference dispatches), evaluates every
candidate DLL under the cross-process GPU lock, and scores each case in its physically
correct color domain:
  - Linear HDR (`colorspace=0`): HDR-FLIP (`applyMagma=False`), MuLaw PSNR, Laplacian HF ratio
  - SDR sRGB (`colorspace=2`):   LDR-FLIP (`applyMagma=False`), sRGB PSNR, Laplacian HF ratio
  - HDR10 PQ (`colorspace=3`):   PQ-decoded Linear HDR-FLIP, PQ PSNR, Laplacian HF ratio
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRAINING_DIR = THIS_DIR.parent / "training"
for p in (THIS_DIR, TRAINING_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lite_numpy_ref import unpack_r11g11b10f  # noqa: E402
import verify_dll  # noqa: E402
import metrics as eval_metrics  # noqa: E402

METRIC_SCHEMA_VER = 4
REF_WHITE_NITS = 200.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _quick_file_sig(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    st = path.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode("ascii"))
    with path.open("rb") as f:
        h.update(f.read(65536))
    return f"{st.st_size}:{h.hexdigest()[:16]}"


def _leg_identity(dll: str, env_overrides: Dict[str, str], sha_memo: Dict[str, str]) -> Dict[str, Any]:
    p = str(Path(dll).resolve())
    if p not in sha_memo:
        sha_memo[p] = _sha256_file(Path(p))
    return {
        "dll_sha256": sha_memo[p],
        "env": {k: env_overrides[k] for k in sorted(env_overrides)},
    }


def _case_signature(
    cname: str,
    render: str,
    output: str,
    flags: List[str],
    n_frames: int,
    flip_idxs: List[int],
    cdir: Path,
    gt_dir: Optional[Path],
) -> str:
    payload = {
        "name": cname,
        "render": render,
        "output": output,
        "flags": flags,
        "frames": n_frames,
        "flip_frames": flip_idxs,
        "c_f00_col": _quick_file_sig(cdir / "f00_color.bin"),
        "c_f00_dep": _quick_file_sig(cdir / "f00_depth.bin"),
        "c_params": _quick_file_sig(cdir / "frame_params.txt"),
        "gt_f00": _quick_file_sig(gt_dir / "f00_gt.bin") if gt_dir is not None else None,
        "metric_ver": METRIC_SCHEMA_VER,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _make_key(obj: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_cache(cache_path: Optional[Path]) -> Dict[str, Any]:
    if cache_path is None or not cache_path.is_file():
        return {"schema": "fsr4_ood_eval_cache_v1", "metric_schema_ver": METRIC_SCHEMA_VER, "refs": {}, "legs": {}}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == "fsr4_ood_eval_cache_v1":
            data.setdefault("refs", {})
            data.setdefault("legs", {})
            return data
    except Exception:
        pass
    return {"schema": "fsr4_ood_eval_cache_v1", "metric_schema_ver": METRIC_SCHEMA_VER, "refs": {}, "legs": {}}


def _mulaw(x: np.ndarray) -> np.ndarray:
    return 0.1174 * np.log1p(150.0 * np.maximum(x, 0.0))


def _pq_to_linear(pq: np.ndarray, ref_white_nits: float = 200.0) -> np.ndarray:
    """Invert ST.2084 PQ [0, 1] -> scene-referred linear HDR (1.0 = ref_white_nits)."""
    v = np.clip(pq, 0.0, 1.0)
    m1 = 0.1593017578125
    m2 = 78.84375
    c1 = 0.8359375
    c2 = 18.8515625
    c3 = 18.6875
    vp = np.power(v, 1.0 / m2)
    num = np.maximum(vp - c1, 0.0)
    den = np.maximum(c2 - c3 * vp, 1e-8)
    y = np.power(num / den, 1.0 / m1)
    return (y * (10000.0 / ref_white_nits)).astype(np.float32)


def _lap_hf_mean(img: np.ndarray, is_linear: bool) -> float:
    m = _mulaw(img) if is_linear else np.clip(img, 0.0, 1.0)
    y = 0.299 * m[..., 0] + 0.587 * m[..., 1] + 0.114 * m[..., 2]
    lap = np.abs(4.0 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:])
    return float(lap.mean())


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))


def _acquire_lock(lock_file: Path, timeout_s: float = 3600.0):
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_file.open("a+b")
    if os.name == "nt":
        import msvcrt
        # LK_LOCK gives up after ~10 s (OSError EDEADLK) when another process
        # (e.g. verify_dll.py, which holds the lock for a whole suite) is
        # holding the GPU; retry with LK_NBLCK like verify_dll.FileLock.
        deadline = time.monotonic() + timeout_s
        while True:
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    fh.close()
                    raise TimeoutError(f"timed out waiting for GPU lock after {timeout_s}s")
                time.sleep(0.25)
    else:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    return fh


def _release_lock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def _parse_leg(spec: str) -> Tuple[str, str, Dict[str, str]]:
    name, rest = spec.split("=", 1)
    env_map: Dict[str, str] = {}
    if "::" in rest:
        dll, kv = rest.split("::", 1)
        for item in kv.split(","):
            item = item.strip()
            if "=" in item:
                k, v = item.split("=", 1)
                env_map[k.strip()] = v.strip()
    else:
        dll = rest
    return name.strip(), dll.strip(), env_map


def _run_oracle_dump(
    oracle: Path,
    dll: str,
    env_overrides: Dict[str, str],
    clip_dir: Path,
    render: str,
    output: str,
    frames: int,
    extra_flags: List[str],
    dump_dir: Path,
    lock_file: Path,
) -> dict:
    cmd = [
        str(oracle),
        "--dll", dll,
        "--render", render,
        "--output", output,
        "--frames", str(frames),
        "--clip-dir", str(clip_dir),
        "--dump-dir", str(dump_dir),
        "--json",
        *extra_flags,
    ]
    env = os.environ.copy()
    for k in ("FSR411_NEURAL_GRID", "FSR411_GHOST_GUARD"):
        env.pop(k, None)
    env.update(env_overrides)
    fh = _acquire_lock(lock_file)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    finally:
        _release_lock(fh)
    if proc.returncode != 0:
        raise RuntimeError(f"oracle failed rc={proc.returncode}: {proc.stderr or proc.stdout}")
    return json.loads(proc.stdout)


def _load_dump_frames(dump_dir: Path, ow: int, oh: int, frames: int) -> List[np.ndarray]:
    out = []
    for f in range(frames):
        p = dump_dir / f"primary_f{f:02d}.bin"
        if not p.is_file():
            p = dump_dir / f"f{f:02d}.bin"
        raw = np.fromfile(p, dtype=np.uint32).reshape(oh, ow)
        out.append(unpack_r11g11b10f(raw).astype(np.float32))
    return out


def _flip_stats(err_map: np.ndarray) -> Tuple[float, float, float]:
    """Return (mean, p99, p99.5) over the finite entries of a FLIP error map."""
    arr = np.asarray(err_map, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return (0.0, 0.0, 0.0)
    return (
        float(finite.mean()),
        float(np.percentile(finite, 99)),
        float(np.percentile(finite, 99.5)),
    )


def _srgb_to_linear(img: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    return np.where(
        v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4
    ).astype(np.float32)


def _to_scene_linear(img: np.ndarray, cs: int) -> np.ndarray:
    """Convert a case-domain frame to scene-linear RGB (1.0 == REF_WHITE_NITS)."""
    if cs == 2:
        return _srgb_to_linear(img)
    if cs == 3:
        return _pq_to_linear(img)
    return np.maximum(np.asarray(img, dtype=np.float32), 0.0)


def _exposure_inputs(frames: List[np.ndarray], cs: int):
    """Generator of linear HDR frames for clip exposure locking (None for LDR)."""
    if cs == 2:
        return None
    if cs == 3:
        return (_pq_to_linear(f) for f in frames)
    return (np.maximum(f, 0.0) for f in frames)


def _eval_pair_flip_full(
    fe, ref_img: np.ndarray, cand_img: np.ndarray, cs: int,
    parameters: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, float, float, float]:
    """Return (err_map, mean_flip, p99, p99.5) with optional locked exposures."""
    if cs == 2:
        err_map, m, _ = eval_metrics.flip_evaluate(
            fe, np.clip(ref_img, 0.0, 1.0), np.clip(cand_img, 0.0, 1.0), "LDR"
        )
    elif cs == 3:
        err_map, m, _ = eval_metrics.flip_evaluate(
            fe, _pq_to_linear(ref_img), _pq_to_linear(cand_img), "HDR",
            parameters=parameters,
        )
    else:
        err_map, m, _ = eval_metrics.flip_evaluate(
            fe, np.maximum(ref_img, 0.0), np.maximum(cand_img, 0.0), "HDR",
            parameters=parameters,
        )
    _, p99, p995 = _flip_stats(err_map)
    return err_map, float(m), p99, p995


def _eval_pair_flip(
    fe, ref_img: np.ndarray, cand_img: np.ndarray, cs: int,
    parameters: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, float]:
    """Return (mean_flip, p99, p99.5) for a candidate/ref pair in the case colorspace."""
    _err_map, m, p99, p995 = _eval_pair_flip_full(fe, ref_img, cand_img, cs, parameters)
    return m, p99, p995


def _attribution_buckets(
    err_map: np.ndarray,
    mv_up: Optional[np.ndarray],
    depth_up: Optional[np.ndarray],
    prev_depth_up: Optional[np.ndarray],
    ref_img: np.ndarray,
    cs: int,
) -> Dict[str, Optional[float]]:
    """Split an error map into static/motion/disocc/depth_edge/highlight buckets."""
    masks = eval_metrics.compute_attribution_masks(
        err_map,
        mv_up=mv_up,
        depth_up=depth_up,
        prev_depth_up=prev_depth_up,
        ref_rgb=_to_scene_linear(ref_img, cs),
        highlight_luma=1.0,
    )
    return eval_metrics.bucket_error_map(err_map, masks)


def _pu21_clip_stats(
    cand_frames: List[np.ndarray],
    ref_frames: List[np.ndarray],
    cs: int,
    ref_white_nits: float = REF_WHITE_NITS,
) -> Dict[str, float]:
    """Mean PU21 statistics over a clip's frames (scene-linearised per case)."""
    acc: Dict[str, List[float]] = {}
    for cf, rf in zip(cand_frames, ref_frames):
        st = eval_metrics.compute_pu21_stats(
            _to_scene_linear(cf, cs), _to_scene_linear(rf, cs),
            ref_white_nits=ref_white_nits,
        )
        for k, v in st.items():
            acc.setdefault(k, []).append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def _mean_valid(vals: List[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if isinstance(v, (int, float)) and np.isfinite(float(v))]
    return float(np.mean(xs)) if xs else None


def _round_opt(v: Optional[float], nd: int = 4) -> Optional[float]:
    if v is None or not isinstance(v, (int, float)) or not np.isfinite(float(v)):
        return None
    return round(float(v), nd)


def _load_clip_mv_depth_upsampled(
    cdir: Path, n_frames: int, rw: int, rh: int, ow: int, oh: int
) -> Tuple[Optional[List[np.ndarray]], Optional[List[np.ndarray]]]:
    """Load + upsample per-frame clip MVs and depth to output resolution."""
    mvs: List[np.ndarray] = []
    depths: List[np.ndarray] = []
    for f in range(n_frames):
        try:
            mv, depth = verify_dll.load_clip_mv_depth(cdir, f, rw, rh)
        except Exception:
            return None, None
        if mv is None or depth is None:
            return None, None
        mvs.append(verify_dll.upsample_bilinear_2d(mv, oh, ow).astype(np.float32, copy=False))
        depths.append(verify_dll.upsample_bilinear_2d(depth, oh, ow).astype(np.float32, copy=False))
    return mvs, depths


def _load_clip_mv_upsampled(
    cdir: Path, n_frames: int, rw: int, rh: int, ow: int, oh: int
) -> Optional[List[np.ndarray]]:
    """Load + upsample per-frame clip motion vectors to output resolution; None if unavailable."""
    mvs, _depths = _load_clip_mv_depth_upsampled(cdir, n_frames, rw, rh, ow, oh)
    return mvs


def _paired_vs_stock_summary(
    results: Dict[str, Any],
    baseline: str = "stock",
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Paired bootstrap summaries of every leg against `baseline`, split vs_gt / vs_ref."""
    cases = results.get("cases") or {}
    leg_names: List[str] = []
    for crec in cases.values():
        for lname in (crec.get("legs") or {}):
            if lname not in leg_names:
                leg_names.append(lname)
    if baseline not in leg_names:
        return {}
    metric_specs: Dict[str, Tuple[Tuple[str, bool], ...]] = {
        "vs_gt": (
            ("vs_gt_flip_mean", False),
            ("vs_gt_flip_p99", False),
            ("vs_gt_flip_disocc", False),
            ("vs_gt_flip_depth_edge", False),
            ("vs_gt_flip_highlight", False),
            ("vs_gt_psnr_db", True),
            ("pu21_psnr_vs_gt_db", True),
            ("pu21_bias_abs_vs_gt", False),
        ),
        "vs_ref": (
            ("vs_ref_flip_mean", False),
            ("vs_ref_flip_p99", False),
            ("vs_ref_flip_disocc", False),
            ("vs_ref_flip_depth_edge", False),
            ("vs_ref_flip_highlight", False),
            ("vs_ref_psnr_db", True),
            ("pu21_psnr_vs_ref_db", True),
            ("pu21_bias_abs_vs_ref", False),
        ),
    }
    out: Dict[str, Any] = {}
    for lname in leg_names:
        if lname == baseline:
            continue
        leg_out: Dict[str, Any] = {}
        for domain, specs in metric_specs.items():
            dom_out: Dict[str, Any] = {}
            for metric, higher in specs:
                cand_vals: List[float] = []
                base_vals: List[float] = []
                for cname in sorted(cases):
                    legs = cases[cname].get("legs") or {}
                    if lname not in legs or baseline not in legs:
                        continue
                    cv = (legs[lname] or {}).get(metric)
                    bv = (legs[baseline] or {}).get(metric)
                    if isinstance(cv, (int, float)) and isinstance(bv, (int, float)):
                        cand_vals.append(float(cv))
                        base_vals.append(float(bv))
                if len(cand_vals) >= 2:
                    dom_out[metric] = eval_metrics.paired_bootstrap_delta(
                        cand_vals, base_vals,
                        higher_is_better=higher, n_boot=n_boot, seed=seed,
                    )
            if dom_out:
                leg_out[domain] = dom_out
        if leg_out:
            out[lname] = leg_out
    return out


def _compute_temporal_outliers(
    dom_frames: List[np.ndarray],
    mv_frames: Optional[List[np.ndarray]],
    start_f: Optional[int] = None,
) -> Dict[str, Optional[float]]:
    """Compute settled-window temporal stability + outlier metrics (unwarped and motion-compensated)."""
    keys = (
        "d_temp_settled", "d_temp_p99",
        "alt_strobe_mean", "alt_strobe_p99",
        "t_mae_mean", "t_mae_p99",
        "alt_strobe_warped_mean", "alt_strobe_warped_p99",
    )
    out: Dict[str, Optional[float]] = {k: None for k in keys}
    n = len(dom_frames)
    if n < 3:
        return out
    if start_f is None:
        start_f = max(4, 2) if n >= 5 else max(2, 1)

    dt_vals: List[float] = []
    dt_p99_vals: List[float] = []
    alt_vals: List[float] = []
    alt_p99_vals: List[float] = []
    for f in range(start_f, n):
        if f < 1:
            continue
        d = np.abs(dom_frames[f] - dom_frames[f - 1])
        dt_vals.append(float(d.mean()))
        dt_p99_vals.append(float(np.percentile(d.mean(axis=-1), 99)))
        if f >= 2:
            alt = 0.5 * np.abs(dom_frames[f] - 2.0 * dom_frames[f - 1] + dom_frames[f - 2])
            alt_vals.append(float(alt.mean()))
            alt_p99_vals.append(float(np.percentile(alt.mean(axis=-1), 99)))

    t_mae_vals: List[float] = []
    t_mae_p99_vals: List[float] = []
    alt_w_vals: List[float] = []
    alt_w_p99_vals: List[float] = []
    if mv_frames is not None:
        for f in range(start_f, n):
            if f < 2:
                continue
            p1, v1 = verify_dll.warp_bilinear(dom_frames[f - 1], mv_frames[f])
            p0_tmp, v0a = verify_dll.warp_bilinear(dom_frames[f - 2], mv_frames[f - 1])
            p0, v0b = verify_dll.warp_bilinear(p0_tmp, mv_frames[f])
            v0a_w, _ = verify_dll.warp_bilinear(v0a.astype(np.float32), mv_frames[f])
            valid = v1 & v0b & (v0a_w > 0.99)
            if np.any(v1):
                dt_w = np.abs(dom_frames[f] - p1).mean(axis=-1)
                t_mae_vals.append(float(dt_w[v1].mean()))
                t_mae_p99_vals.append(float(np.percentile(dt_w[v1], 99)))
            if np.any(valid):
                alt_w = (0.5 * np.abs(dom_frames[f] - 2.0 * p1 + p0)).mean(axis=-1)
                alt_w_vals.append(float(alt_w[valid].mean()))
                alt_w_p99_vals.append(float(np.percentile(alt_w[valid], 99)))

    def _mean(xs: List[float]) -> Optional[float]:
        return round(float(np.mean(xs)), 6) if xs else None

    out["d_temp_settled"] = _mean(dt_vals)
    out["d_temp_p99"] = _mean(dt_p99_vals)
    out["alt_strobe_mean"] = _mean(alt_vals)
    out["alt_strobe_p99"] = _mean(alt_p99_vals)
    out["t_mae_mean"] = _mean(t_mae_vals)
    out["t_mae_p99"] = _mean(t_mae_p99_vals)
    out["alt_strobe_warped_mean"] = _mean(alt_w_vals)
    out["alt_strobe_warped_p99"] = _mean(alt_w_p99_vals)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate provider DLLs across the locked multi-mode OOD matrix.")
    ap.add_argument("--matrix", type=Path, default=Path("D:/fsr_work/ood_matrix_v1/matrix.json"))
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument(
        "--ref-oracle",
        type=Path,
        default=None,
        help="Optional separate oracle executable for --ref (defaults to --oracle; enables scoring Vulkan legs against a D3D12 reference DLL on cache misses)",
    )
    ap.add_argument("--ref", required=True, help="Reference DLL spec: name=path[::K=V,...]")
    ap.add_argument("--leg", action="append", required=True, help="Candidate leg spec: name=path[::K=V,...]")
    ap.add_argument("--flip-pkg", type=Path, default=Path("downloads/flip_pkg"))
    ap.add_argument("--flip-frames", default="all", help="Comma-separated frame indices for FLIP (default 'all' for 0..N-1)")
    ap.add_argument("--no-gt-flip", action="store_true",
                    help="Skip the vs-GT FLIP evaluations (the dominant CPU cost; vs_gt PSNR is still computed). Cached under a separate key.")
    ap.add_argument("--no-temporal", action="store_true",
                    help="Skip the motion-compensated temporal outlier metrics (alt_strobe/t_mae/warped). Cached under a separate key.")
    ap.add_argument("--lock-file", type=Path, default=verify_dll.default_gpu_lock_path(),
                    help="GPU lock held around each oracle run (default: FSR411_GPU_LOCK or %%TEMP%%/fsr4-gpu-benchmark.lock; pass an absolute shared path to serialize across checkouts)")
    ap.add_argument("--cache", type=Path, default=Path("D:/fsr_work/eval_reports/ood_eval_cache.json"),
                    help="Persistent content-addressed metric cache JSON (auto-skips already evaluated (case, ref, leg) pairs)")
    ap.add_argument("--cache-mirror", type=Path, default=None,
                    help="Optional secondary path to mirror --cache on writes (e.g. on Google Drive)")
    ap.add_argument("--no-cache", action="store_true", help="Disable reading/writing metric cache")
    ap.add_argument("--refresh-cache", action="store_true", help="Re-evaluate even if present in cache, overwriting cache entries")
    ap.add_argument("--ref-dump-cache", type=Path, default=None,
                    help="Optional directory to persist ref_fp32 raw R11G11B10 frame dumps across runs (e.g. on Google Drive)")
    ap.add_argument("--backfill-from", type=Path, default=None,
                    help="Ingest an existing eval_ood_matrix JSON report into --cache using the current --ref/--leg/--matrix identities and exit")
    ap.add_argument("--stock-leg", default="stock",
                    help="Baseline leg name for the paired bootstrap summary (default: stock)")
    ap.add_argument("--json-out", type=Path, required=False, default=None)
    args = ap.parse_args()
    if args.backfill_from is None and args.json_out is None:
        ap.error("--json-out is required unless --backfill-from is used")

    if str(args.flip_pkg) not in sys.path:
        sys.path.insert(0, str(args.flip_pkg))
    import flip_evaluator as fe  # type: ignore

    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    mat_root = args.matrix.parent
    n_frames = int(matrix["frames"])
    if args.flip_frames.strip().lower() == "all":
        flip_idxs = list(range(n_frames))
    else:
        flip_idxs = [int(x) for x in args.flip_frames.split(",") if x.strip()]

    ref_name, ref_dll, ref_env = _parse_leg(args.ref)
    ref_oracle = args.ref_oracle or args.oracle
    legs = [_parse_leg(s) for s in args.leg]

    sha_memo: Dict[str, str] = {}
    ref_id = _leg_identity(ref_dll, ref_env, sha_memo)
    leg_ids = {lname: _leg_identity(ldll, lenv, sha_memo) for lname, ldll, lenv in legs}

    opts_tag = ""
    if args.no_gt_flip or args.no_temporal:
        opts_tag = f"gt_flip={int(not args.no_gt_flip)},temporal={int(not args.no_temporal)}"

    def _key(csig: str, leg: Optional[Dict[str, Any]] = None) -> str:
        payload: Dict[str, Any] = {"case_sig": csig, "ref": ref_id}
        if leg is not None:
            payload["leg"] = leg
        if opts_tag:
            payload["opts"] = opts_tag
        return _make_key(payload)

    cache_path = None if args.no_cache else args.cache
    cache_mirror = None if args.no_cache else args.cache_mirror
    cache = _load_cache(cache_path)
    if cache_path is not None and not cache["legs"] and cache_mirror is not None and cache_mirror.is_file():
        cache = _load_cache(cache_mirror)

    def _save_cache() -> None:
        if cache_path is not None:
            _atomic_write_json(cache_path, cache)
        if cache_mirror is not None:
            _atomic_write_json(cache_mirror, cache)

    if args.backfill_from is not None:
        src_rep = json.loads(args.backfill_from.read_text(encoding="utf-8"))
        src_flip = list(src_rep.get("flip_frames", flip_idxs))
        added_refs = 0
        added_legs = 0
        for case in matrix["cases"]:
            cname = case["name"]
            crec = (src_rep.get("cases") or {}).get(cname)
            if not crec:
                continue
            cdir = Path(case["dir"])
            if not cdir.is_absolute():
                cdir = mat_root / cdir
            gt_spec = case.get("gt_dir")
            gt_dir = (Path(gt_spec) if Path(gt_spec).is_absolute() else (mat_root / gt_spec)) if gt_spec else None
            flags = list(case.get("flags") or [])
            csig = _case_signature(cname, case["render"], case["output"], flags, n_frames, src_flip, cdir, gt_dir)
            rkey = _make_key({"case_sig": csig, "ref": ref_id})
            if rkey not in cache["refs"]:
                cache["refs"][rkey] = {
                    "case_name": cname,
                    "ref_name": ref_name,
                    "ref_id": ref_id,
                    "ref_badexp": crec.get("ref_badexp", 0),
                    "ref_hf": crec.get("ref_hf"),
                    "ref_d_temp_settled": crec.get("ref_d_temp_settled"),
                    "ref_d_temp_p99": crec.get("ref_d_temp_p99"),
                    "ref_alt_strobe_p99": crec.get("ref_alt_strobe_p99"),
                    "ref_t_mae_p99": crec.get("ref_t_mae_p99"),
                    "ref_alt_strobe_warped_p99": crec.get("ref_alt_strobe_warped_p99"),
                    "ref_vs_gt_flip": crec.get("ref_vs_gt_flip"),
                    "ref_vs_gt_flip_p99": crec.get("ref_vs_gt_flip_p99"),
                    "ref_vs_gt_flip_p995": crec.get("ref_vs_gt_flip_p995"),
                    "ref_vs_gt_psnr_db": crec.get("ref_vs_gt_psnr_db"),
                    "ref_vs_gt_pu21_psnr_db": crec.get("ref_vs_gt_pu21_psnr_db"),
                    "ref_vs_gt_pu21_bias": crec.get("ref_vs_gt_pu21_bias"),
                    "ref_vs_gt_flip_disocc": crec.get("ref_vs_gt_flip_disocc"),
                    "ref_vs_gt_flip_depth_edge": crec.get("ref_vs_gt_flip_depth_edge"),
                    "ref_vs_gt_flip_highlight": crec.get("ref_vs_gt_flip_highlight"),
                    "ref_hdr_exposure_range": crec.get(
                        "ref_hdr_exposure_range", crec.get("hdr_exposure_range")
                    ),
                    "gt_hdr_exposure_range": crec.get("gt_hdr_exposure_range"),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "source_report": str(args.backfill_from),
                }
                added_refs += 1
            for lname, lmetrics in (crec.get("legs") or {}).items():
                if lname not in leg_ids:
                    continue
                lkey = _make_key({"case_sig": csig, "ref": ref_id, "leg": leg_ids[lname]})
                if lkey not in cache["legs"]:
                    cache["legs"][lkey] = {
                        "case_name": cname,
                        "leg_name": lname,
                        "leg_id": leg_ids[lname],
                        "ref_id": ref_id,
                        "metrics": lmetrics,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "source_report": str(args.backfill_from),
                    }
                    added_legs += 1
        _save_cache()
        print(f"Backfilled {added_refs} ref entries and {added_legs} leg entries from {args.backfill_from} -> {cache_path}", flush=True)
        return 0

    results: Dict[str, Any] = {
        "schema": "fsr4_ood_matrix_eval_v1",
        "metric_schema_ver": METRIC_SCHEMA_VER,
        "matrix": str(args.matrix),
        "flip_frames": flip_idxs,
        "ref": ref_name,
        "ref_id": ref_id,
        "leg_ids": leg_ids,
        "ref_white_nits": REF_WHITE_NITS,
        "cases": {},
        "paired_vs_stock": {},
    }

    for case in matrix["cases"]:
        cname = case["name"]
        cdir = Path(case["dir"])
        if not cdir.is_absolute():
            cdir = mat_root / cdir
        gt_spec = case.get("gt_dir")
        gt_dir: Optional[Path] = None
        if gt_spec:
            gp = Path(gt_spec)
            gt_dir = gp if gp.is_absolute() else (mat_root / gp)
        ow, oh = (int(v) for v in case["output"].split("x"))
        flags = list(case.get("flags") or [])
        cs = 0
        for i, tok in enumerate(flags):
            if tok == "--colorspace" and i + 1 < len(flags):
                cs = int(flags[i + 1])
        is_linear = (cs == 0)
        csig = _case_signature(cname, case["render"], case["output"], flags, n_frames, flip_idxs, cdir, gt_dir)
        rkey = _key(csig)

        cached_ref = None if (args.no_cache or args.refresh_cache) else cache["refs"].get(rkey)
        missing_legs: List[Tuple[str, str, Dict[str, str]]] = []
        cached_legs: Dict[str, Dict[str, Any]] = {}
        for lname, ldll, lenv in legs:
            lkey = _key(csig, leg_ids[lname])
            cent = None if (args.no_cache or args.refresh_cache) else cache["legs"].get(lkey)
            if cent is not None:
                cached_legs[lname] = cent["metrics"]
            else:
                missing_legs.append((lname, ldll, lenv))

        print(f"\n=== Case: {cname} ({case['render']} -> {case['output']}, flags={flags}) ===", flush=True)

        # Fast path: everything for this case is already cached — zero GPU dispatches!
        if cached_ref is not None and not missing_legs:
            case_rec: Dict[str, Any] = {
                "render": case["render"],
                "output": case["output"],
                "flags": flags,
                "colorspace": cs,
                "case_sig": csig,
                "ref_badexp": cached_ref.get("ref_badexp", 0),
                "ref_hf": cached_ref.get("ref_hf"),
                "ref_d_temp_settled": cached_ref.get("ref_d_temp_settled"),
                "ref_d_temp_p99": cached_ref.get("ref_d_temp_p99"),
                "ref_alt_strobe_p99": cached_ref.get("ref_alt_strobe_p99"),
                "ref_t_mae_p99": cached_ref.get("ref_t_mae_p99"),
                "ref_alt_strobe_warped_p99": cached_ref.get("ref_alt_strobe_warped_p99"),
                "ref_vs_gt_flip_p99": cached_ref.get("ref_vs_gt_flip_p99"),
                "ref_vs_gt_flip_p995": cached_ref.get("ref_vs_gt_flip_p995"),
                "ref_vs_gt_flip": cached_ref.get("ref_vs_gt_flip"),
                "ref_vs_gt_psnr_db": cached_ref.get("ref_vs_gt_psnr_db"),
                "ref_vs_gt_pu21_psnr_db": cached_ref.get("ref_vs_gt_pu21_psnr_db"),
                "ref_vs_gt_pu21_bias": cached_ref.get("ref_vs_gt_pu21_bias"),
                "ref_vs_gt_flip_disocc": cached_ref.get("ref_vs_gt_flip_disocc"),
                "ref_vs_gt_flip_depth_edge": cached_ref.get("ref_vs_gt_flip_depth_edge"),
                "ref_vs_gt_flip_highlight": cached_ref.get("ref_vs_gt_flip_highlight"),
                "hdr_exposure_range": cached_ref.get("ref_hdr_exposure_range"),
                "ref_hdr_exposure_range": cached_ref.get("ref_hdr_exposure_range"),
                "gt_hdr_exposure_range": cached_ref.get("gt_hdr_exposure_range"),
                "legs": {},
            }
            if case_rec["ref_vs_gt_flip"] is not None:
                ref_p99_s = f", p99={float(case_rec['ref_vs_gt_flip_p99']):.4f}" if case_rec.get("ref_vs_gt_flip_p99") is not None else ""
                print(
                    f"  {ref_name:14s} | vs_ref=0.0000 | vs_gt={case_rec['ref_vs_gt_flip']:.4f}{ref_p99_s} | "
                    f"hf={case_rec['ref_hf']:.5f} | badexp={case_rec['ref_badexp']} [cached]",
                    flush=True,
                )
            for lname, _, _ in legs:
                m = cached_legs[lname]
                case_rec["legs"][lname] = m
                gt_str = f"vs_gt={m['vs_gt_flip_mean']:.4f} ({m['vs_gt_psnr_db']:.2f}dB)" if m.get("vs_gt_flip_mean") is not None else "vs_gt=n/a"
                p99_s = f", p99={float(m['vs_ref_flip_p99']):.4f}" if m.get("vs_ref_flip_p99") is not None else ""
                print(
                    f"  {lname:14s} | vs_ref={m['vs_ref_flip_mean']:.4f} (max={m['vs_ref_flip_max']:.4f}{p99_s}, {m['vs_ref_psnr_db']:.2f}dB) | "
                    f"hf_rat={m['hf_ratio_vs_ref']:.3f} | {gt_str} | badexp={m['badexp']} [cached]",
                    flush=True,
                )
            results["cases"][cname] = case_rec
            _atomic_write_json(args.json_out, results)
            continue

        with tempfile.TemporaryDirectory(prefix=f"ood_{cname}_") as td:
            td_p = Path(td)
            ref_dump_persist = (args.ref_dump_cache / f"{cname}_{csig[:12]}_{ref_id['dll_sha256'][:12]}") if args.ref_dump_cache else None
            ref_meta_path = (ref_dump_persist / "ref_meta.json") if ref_dump_persist else None
            if ref_dump_persist is not None and ref_meta_path is not None and ref_meta_path.is_file() and (ref_dump_persist / f"primary_f{n_frames - 1:02d}.bin").is_file() and not args.refresh_cache:
                ref_run = json.loads(ref_meta_path.read_text(encoding="utf-8"))
                ref_frames = _load_dump_frames(ref_dump_persist, ow, oh, n_frames)
                ref_from_disk = True
            else:
                ref_dump = td_p / "ref"
                ref_run = _run_oracle_dump(
                    ref_oracle, ref_dll, ref_env, cdir, case["render"], case["output"], n_frames, flags, ref_dump, args.lock_file
                )
                ref_frames = _load_dump_frames(ref_dump, ow, oh, n_frames)
                ref_from_disk = False
                if ref_dump_persist is not None:
                    ref_dump_persist.mkdir(parents=True, exist_ok=True)
                    for f in range(n_frames):
                        src_f = ref_dump / f"primary_f{f:02d}.bin"
                        if not src_f.is_file():
                            src_f = ref_dump / f"f{f:02d}.bin"
                        shutil.copy2(src_f, ref_dump_persist / f"primary_f{f:02d}.bin")
                    _atomic_write_json(ref_meta_path, ref_run)

            ref_hfs = [_lap_hf_mean(ref_frames[f], is_linear) for f in range(n_frames)]
            ref_hf_settled = float(np.mean(ref_hfs[2:]))
            r_dom = [_mulaw(ref_frames[f]) if is_linear else np.clip(ref_frames[f], 0.0, 1.0) for f in range(n_frames)]
            ref_d_temp = float(np.mean([np.abs(r_dom[f] - r_dom[f - 1]).mean() for f in range(max(4, 1), n_frames)]))
            rw, rh = (int(v) for v in case["render"].split("x"))
            if cs != 2:
                ref_exp: Optional[Tuple[float, float]] = eval_metrics.estimate_clip_hdr_exposures(
                    _exposure_inputs(ref_frames, cs)
                )
            else:
                ref_exp = None
            ref_flip_params = eval_metrics.hdr_flip_parameters(ref_exp)
            clip_mv_frames: Optional[List[np.ndarray]] = None
            clip_depth_frames: Optional[List[np.ndarray]] = None
            if cdir.is_dir():
                clip_mv_frames, clip_depth_frames = _load_clip_mv_depth_upsampled(
                    cdir, n_frames, rw, rh, ow, oh
                )
            if args.no_temporal:
                ref_out = {k: None for k in ("d_temp_p99", "alt_strobe_p99", "t_mae_p99", "alt_strobe_warped_p99")}
            elif cached_ref is not None and all(
                cached_ref.get(k) is not None
                for k in ("ref_d_temp_p99", "ref_alt_strobe_p99", "ref_t_mae_p99", "ref_alt_strobe_warped_p99")
            ):
                ref_out = {
                    "d_temp_p99": cached_ref["ref_d_temp_p99"],
                    "alt_strobe_p99": cached_ref["ref_alt_strobe_p99"],
                    "t_mae_p99": cached_ref["ref_t_mae_p99"],
                    "alt_strobe_warped_p99": cached_ref["ref_alt_strobe_warped_p99"],
                }
            else:
                ref_out = _compute_temporal_outliers(r_dom, clip_mv_frames, None)

            gt_frames: Optional[List[np.ndarray]] = None
            gt_exp: Optional[Tuple[float, float]] = None
            gt_flip_params: Optional[Dict[str, float]] = None
            ref_gt_flip_mean: Optional[float] = None
            ref_gt_flip_p99: Optional[float] = None
            ref_gt_flip_p995: Optional[float] = None
            ref_gt_psnr_mean: Optional[float] = None
            ref_gt_pu21_psnr: Optional[float] = None
            ref_gt_pu21_bias: Optional[float] = None
            ref_gt_flip_disocc: Optional[float] = None
            ref_gt_flip_depth_edge: Optional[float] = None
            ref_gt_flip_highlight: Optional[float] = None
            if gt_dir is not None and (gt_dir / "f00_gt.bin").is_file():
                gt_frames = [
                    np.fromfile(gt_dir / f"f{f:02d}_gt.bin", dtype=np.float16).reshape(oh, ow, 3).astype(np.float32)
                    for f in range(n_frames)
                ]
                if cs != 2:
                    gt_exp = eval_metrics.estimate_clip_hdr_exposures(
                        _exposure_inputs(gt_frames, cs)
                    )
                gt_flip_params = eval_metrics.hdr_flip_parameters(gt_exp)
                if (
                    cached_ref is not None
                    and cached_ref.get("ref_vs_gt_flip") is not None
                    and cached_ref.get("ref_vs_gt_psnr_db") is not None
                    and cached_ref.get("ref_vs_gt_flip_p99") is not None
                    and cached_ref.get("ref_vs_gt_flip_p995") is not None
                    and cached_ref.get("ref_vs_gt_pu21_psnr_db") is not None
                ):
                    ref_gt_flip_mean = float(cached_ref["ref_vs_gt_flip"])
                    ref_gt_flip_p99 = float(cached_ref["ref_vs_gt_flip_p99"])
                    ref_gt_flip_p995 = float(cached_ref["ref_vs_gt_flip_p995"])
                    ref_gt_psnr_mean = float(cached_ref["ref_vs_gt_psnr_db"])
                    ref_gt_pu21_psnr = float(cached_ref["ref_vs_gt_pu21_psnr_db"])
                    if cached_ref.get("ref_vs_gt_pu21_bias") is not None:
                        ref_gt_pu21_bias = float(cached_ref["ref_vs_gt_pu21_bias"])
                    ref_gt_flip_disocc = cached_ref.get("ref_vs_gt_flip_disocc")
                    ref_gt_flip_depth_edge = cached_ref.get("ref_vs_gt_flip_depth_edge")
                    ref_gt_flip_highlight = cached_ref.get("ref_vs_gt_flip_highlight")
                else:
                    ref_gt_stats = []
                    attr_ref_gt: Dict[str, List[Optional[float]]] = {
                        "disocc": [], "depth_edge": [], "highlight": []
                    }
                    for f in flip_idxs:
                        err_map, m_, p99_, p995_ = _eval_pair_flip_full(
                            fe, gt_frames[f], ref_frames[f], cs, parameters=gt_flip_params
                        )
                        ref_gt_stats.append((m_, p99_, p995_))
                        mv_f = clip_mv_frames[f] if clip_mv_frames is not None else None
                        d_f = clip_depth_frames[f] if clip_depth_frames is not None else None
                        d_prev = (
                            clip_depth_frames[f - 1]
                            if clip_depth_frames is not None and f >= 1 else None
                        )
                        buckets = _attribution_buckets(
                            err_map, mv_f, d_f, d_prev, gt_frames[f], cs
                        )
                        for k in attr_ref_gt:
                            attr_ref_gt[k].append(buckets.get(k))
                    ref_gt_flip_mean = float(np.mean([s[0] for s in ref_gt_stats]))
                    ref_gt_flip_p99 = float(np.mean([s[1] for s in ref_gt_stats]))
                    ref_gt_flip_p995 = float(np.mean([s[2] for s in ref_gt_stats]))
                    ref_gt_flip_disocc = _mean_valid(attr_ref_gt["disocc"])
                    ref_gt_flip_depth_edge = _mean_valid(attr_ref_gt["depth_edge"])
                    ref_gt_flip_highlight = _mean_valid(attr_ref_gt["highlight"])
                    ref_gt_psnrs = [
                        _psnr(r_dom[f], _mulaw(gt_frames[f]) if is_linear else np.clip(gt_frames[f], 0.0, 1.0))
                        for f in range(2, n_frames)
                    ]
                    ref_gt_psnr_mean = float(np.mean(ref_gt_psnrs))
                    ref_gt_pu21 = _pu21_clip_stats(ref_frames, gt_frames, cs)
                    ref_gt_pu21_psnr = ref_gt_pu21["pu21_psnr_db"]
                    ref_gt_pu21_bias = ref_gt_pu21["pu21_bias_mean"]

            case_rec = {
                "render": case["render"],
                "output": case["output"],
                "flags": flags,
                "colorspace": cs,
                "case_sig": csig,
                "ref_badexp": sum(int(fr.get("badexp", 0)) for fr in ref_run.get("frames", [])),
                "ref_hf": round(ref_hf_settled, 5),
                "ref_d_temp_settled": round(ref_d_temp, 6),
                "ref_d_temp_p99": ref_out["d_temp_p99"],
                "ref_alt_strobe_p99": ref_out["alt_strobe_p99"],
                "ref_t_mae_p99": ref_out["t_mae_p99"],
                "ref_alt_strobe_warped_p99": ref_out["alt_strobe_warped_p99"],
                "ref_vs_gt_flip": round(ref_gt_flip_mean, 4) if ref_gt_flip_mean is not None else None,
                "ref_vs_gt_flip_p99": round(ref_gt_flip_p99, 4) if ref_gt_flip_p99 is not None else None,
                "ref_vs_gt_flip_p995": round(ref_gt_flip_p995, 4) if ref_gt_flip_p995 is not None else None,
                "ref_vs_gt_psnr_db": round(ref_gt_psnr_mean, 3) if ref_gt_psnr_mean is not None else None,
                "ref_vs_gt_pu21_psnr_db": _round_opt(ref_gt_pu21_psnr, 3),
                "ref_vs_gt_pu21_bias": _round_opt(ref_gt_pu21_bias, 4),
                "ref_vs_gt_flip_disocc": _round_opt(ref_gt_flip_disocc, 4),
                "ref_vs_gt_flip_depth_edge": _round_opt(ref_gt_flip_depth_edge, 4),
                "ref_vs_gt_flip_highlight": _round_opt(ref_gt_flip_highlight, 4),
                "ref_hdr_exposure_range": (
                    [ref_exp[0], ref_exp[1]] if ref_exp is not None else None
                ),
                "hdr_exposure_range": (
                    [ref_exp[0], ref_exp[1]] if ref_exp is not None else None
                ),
                "ref_hdr_exposure_range": (
                    [ref_exp[0], ref_exp[1]] if ref_exp is not None else None
                ),
                "gt_hdr_exposure_range": (
                    [gt_exp[0], gt_exp[1]] if gt_exp is not None else None
                ),
                "legs": {},
            }
            if cache_path is not None:
                cache["refs"][rkey] = {
                    "case_name": cname,
                    "ref_name": ref_name,
                    "ref_id": ref_id,
                    "ref_badexp": case_rec["ref_badexp"],
                    "ref_hf": case_rec["ref_hf"],
                    "ref_d_temp_settled": case_rec["ref_d_temp_settled"],
                    "ref_d_temp_p99": case_rec["ref_d_temp_p99"],
                    "ref_alt_strobe_p99": case_rec["ref_alt_strobe_p99"],
                    "ref_t_mae_p99": case_rec["ref_t_mae_p99"],
                    "ref_alt_strobe_warped_p99": case_rec["ref_alt_strobe_warped_p99"],
                    "ref_vs_gt_flip": case_rec["ref_vs_gt_flip"],
                    "ref_vs_gt_flip_p99": case_rec["ref_vs_gt_flip_p99"],
                    "ref_vs_gt_flip_p995": case_rec["ref_vs_gt_flip_p995"],
                    "ref_vs_gt_psnr_db": case_rec["ref_vs_gt_psnr_db"],
                    "ref_vs_gt_pu21_psnr_db": case_rec["ref_vs_gt_pu21_psnr_db"],
                    "ref_vs_gt_pu21_bias": case_rec["ref_vs_gt_pu21_bias"],
                    "ref_vs_gt_flip_disocc": case_rec["ref_vs_gt_flip_disocc"],
                    "ref_vs_gt_flip_depth_edge": case_rec["ref_vs_gt_flip_depth_edge"],
                    "ref_vs_gt_flip_highlight": case_rec["ref_vs_gt_flip_highlight"],
                    "ref_hdr_exposure_range": case_rec["ref_hdr_exposure_range"],
                    "gt_hdr_exposure_range": case_rec["gt_hdr_exposure_range"],
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                _save_cache()
            if ref_gt_flip_mean is not None:
                tag = " [ref-dump-cached]" if ref_from_disk else ""
                ref_p99_s = f", p99={ref_gt_flip_p99:.4f}" if ref_gt_flip_p99 is not None else ""
                print(
                    f"  {ref_name:14s} | vs_ref=0.0000 | vs_gt={ref_gt_flip_mean:.4f}{ref_p99_s} ({ref_gt_psnr_mean:.2f}dB) | "
                    f"hf={ref_hf_settled:.5f} | badexp={case_rec['ref_badexp']}{tag}",
                    flush=True,
                )

            for lname, ldll, lenv in legs:
                if lname in cached_legs:
                    m = cached_legs[lname]
                    case_rec["legs"][lname] = m
                    gt_str = f"vs_gt={m['vs_gt_flip_mean']:.4f} ({m['vs_gt_psnr_db']:.2f}dB)" if m.get("vs_gt_flip_mean") is not None else "vs_gt=n/a"
                    p99_s = f", p99={float(m['vs_ref_flip_p99']):.4f}" if m.get("vs_ref_flip_p99") is not None else ""
                    print(
                        f"  {lname:14s} | vs_ref={m['vs_ref_flip_mean']:.4f} (max={m['vs_ref_flip_max']:.4f}{p99_s}, {m['vs_ref_psnr_db']:.2f}dB) | "
                        f"hf_rat={m['hf_ratio_vs_ref']:.3f} | {gt_str} | badexp={m['badexp']} [cached]",
                        flush=True,
                    )
                    continue

                ldump = td_p / lname
                lrun = _run_oracle_dump(
                    args.oracle, ldll, lenv, cdir, case["render"], case["output"], n_frames, flags, ldump, args.lock_file
                )
                lframes = _load_dump_frames(ldump, ow, oh, n_frames)
                badexp = sum(int(fr.get("badexp", 0)) for fr in lrun.get("frames", []))
                removed = any(int(fr.get("removed", 0)) != 0 for fr in lrun.get("frames", []))

                attr_keys = ("static", "motion", "disocc", "depth_edge", "highlight")
                flip_stats_ref = []
                attr_ref: Dict[str, List[Optional[float]]] = {k: [] for k in attr_keys}
                for f in flip_idxs:
                    err_map, m_, p99_, p995_ = _eval_pair_flip_full(
                        fe, ref_frames[f], lframes[f], cs, parameters=ref_flip_params
                    )
                    flip_stats_ref.append((m_, p99_, p995_))
                    mv_f = clip_mv_frames[f] if clip_mv_frames is not None else None
                    d_f = clip_depth_frames[f] if clip_depth_frames is not None else None
                    d_prev = (
                        clip_depth_frames[f - 1]
                        if clip_depth_frames is not None and f >= 1 else None
                    )
                    buckets = _attribution_buckets(
                        err_map, mv_f, d_f, d_prev, ref_frames[f], cs
                    )
                    for k in attr_keys:
                        attr_ref[k].append(buckets.get(k))
                flips_ref = [s[0] for s in flip_stats_ref]
                l_dom = [_mulaw(lframes[f]) if is_linear else np.clip(lframes[f], 0.0, 1.0) for f in range(n_frames)]
                if args.no_temporal:
                    l_out = {k: None for k in ("d_temp_p99", "alt_strobe_mean", "alt_strobe_p99", "t_mae_mean", "t_mae_p99", "alt_strobe_warped_mean", "alt_strobe_warped_p99")}
                else:
                    l_out = _compute_temporal_outliers(l_dom, clip_mv_frames, None)
                psnrs_ref = [_psnr(l_dom[f], r_dom[f]) for f in range(n_frames)]
                lhfs = [_lap_hf_mean(lframes[f], is_linear) for f in range(n_frames)]
                hf_ratio = float(np.mean(lhfs[2:])) / max(ref_hf_settled, 1e-8)
                d_temp_settled = float(np.mean([np.abs(l_dom[f] - l_dom[f - 1]).mean() for f in range(max(4, 1), n_frames)]))

                gt_flip_mean: Optional[float] = None
                gt_flip_p99: Optional[float] = None
                gt_flip_p995: Optional[float] = None
                gt_psnr_mean: Optional[float] = None
                attr_gt: Dict[str, List[Optional[float]]] = {k: [] for k in attr_keys}
                if gt_frames is not None:
                    if not args.no_gt_flip:
                        gt_stats = []
                        for f in flip_idxs:
                            err_map, m_, p99_, p995_ = _eval_pair_flip_full(
                                fe, gt_frames[f], lframes[f], cs, parameters=gt_flip_params
                            )
                            gt_stats.append((m_, p99_, p995_))
                            mv_f = clip_mv_frames[f] if clip_mv_frames is not None else None
                            d_f = clip_depth_frames[f] if clip_depth_frames is not None else None
                            d_prev = (
                                clip_depth_frames[f - 1]
                                if clip_depth_frames is not None and f >= 1 else None
                            )
                            buckets = _attribution_buckets(
                                err_map, mv_f, d_f, d_prev, gt_frames[f], cs
                            )
                            for k in attr_keys:
                                attr_gt[k].append(buckets.get(k))
                        gt_flip_mean = float(np.mean([s[0] for s in gt_stats]))
                        gt_flip_p99 = float(np.mean([s[1] for s in gt_stats]))
                        gt_flip_p995 = float(np.mean([s[2] for s in gt_stats]))
                    gt_psnrs = [
                        _psnr(l_dom[f], _mulaw(gt_frames[f]) if is_linear else np.clip(gt_frames[f], 0.0, 1.0))
                        for f in range(2, n_frames)
                    ]
                    gt_psnr_mean = float(np.mean(gt_psnrs))

                pu21_ref = _pu21_clip_stats(lframes, ref_frames, cs)
                pu21_gt = _pu21_clip_stats(lframes, gt_frames, cs) if gt_frames is not None else None
                has_gt_flip = gt_frames is not None and not args.no_gt_flip

                m = {
                    "badexp": badexp,
                    "removed": removed,
                    "vs_ref_flip_mean": round(float(np.mean(flips_ref)), 4),
                    "vs_ref_flip_max": round(float(max(flips_ref)), 4),
                    "vs_ref_flip_p99": round(float(np.mean([s[1] for s in flip_stats_ref])), 4),
                    "vs_ref_flip_p995": round(float(np.mean([s[2] for s in flip_stats_ref])), 4),
                    "vs_ref_flip_static": _round_opt(_mean_valid(attr_ref["static"]), 4),
                    "vs_ref_flip_motion": _round_opt(_mean_valid(attr_ref["motion"]), 4),
                    "vs_ref_flip_disocc": _round_opt(_mean_valid(attr_ref["disocc"]), 4),
                    "vs_ref_flip_depth_edge": _round_opt(_mean_valid(attr_ref["depth_edge"]), 4),
                    "vs_ref_flip_highlight": _round_opt(_mean_valid(attr_ref["highlight"]), 4),
                    "vs_ref_psnr_db": round(float(np.mean(psnrs_ref)), 3),
                    "pu21_psnr_vs_ref_db": _round_opt(pu21_ref["pu21_psnr_db"], 3),
                    "pu21_mae_vs_ref": _round_opt(pu21_ref["pu21_mae"], 4),
                    "pu21_bias_vs_ref": _round_opt(pu21_ref["pu21_bias_mean"], 4),
                    "pu21_bias_abs_vs_ref": _round_opt(abs(pu21_ref["pu21_bias_mean"]), 4),
                    "pu21_bias_p95_vs_ref": _round_opt(pu21_ref["pu21_bias_p95"], 4),
                    "chroma_bias_rg_vs_ref": _round_opt(pu21_ref["chroma_bias_rg"], 4),
                    "chroma_bias_yb_vs_ref": _round_opt(pu21_ref["chroma_bias_yb"], 4),
                    "hdr_exposure_range": (
                        [ref_exp[0], ref_exp[1]] if ref_exp is not None else None
                    ),
                    "hf_ratio_vs_ref": round(hf_ratio, 4),
                    "d_temp_settled": round(d_temp_settled, 6),
                    "d_temp_p99": l_out["d_temp_p99"],
                    "alt_strobe_mean": l_out["alt_strobe_mean"],
                    "alt_strobe_p99": l_out["alt_strobe_p99"],
                    "t_mae_mean": l_out["t_mae_mean"],
                    "t_mae_p99": l_out["t_mae_p99"],
                    "alt_strobe_warped_mean": l_out["alt_strobe_warped_mean"],
                    "alt_strobe_warped_p99": l_out["alt_strobe_warped_p99"],
                    "ref_d_temp_settled": round(ref_d_temp, 6),
                    "vs_gt_flip_mean": round(gt_flip_mean, 4) if gt_flip_mean is not None else None,
                    "vs_gt_flip_p99": round(gt_flip_p99, 4) if gt_flip_p99 is not None else None,
                    "vs_gt_flip_p995": round(gt_flip_p995, 4) if gt_flip_p995 is not None else None,
                    "vs_gt_flip_static": (
                        _round_opt(_mean_valid(attr_gt["static"]), 4) if has_gt_flip else None
                    ),
                    "vs_gt_flip_motion": (
                        _round_opt(_mean_valid(attr_gt["motion"]), 4) if has_gt_flip else None
                    ),
                    "vs_gt_flip_disocc": (
                        _round_opt(_mean_valid(attr_gt["disocc"]), 4) if has_gt_flip else None
                    ),
                    "vs_gt_flip_depth_edge": (
                        _round_opt(_mean_valid(attr_gt["depth_edge"]), 4) if has_gt_flip else None
                    ),
                    "vs_gt_flip_highlight": (
                        _round_opt(_mean_valid(attr_gt["highlight"]), 4) if has_gt_flip else None
                    ),
                    "vs_gt_psnr_db": round(gt_psnr_mean, 3) if gt_psnr_mean is not None else None,
                    "pu21_psnr_vs_gt_db": (
                        _round_opt(pu21_gt["pu21_psnr_db"], 3) if pu21_gt is not None else None
                    ),
                    "pu21_mae_vs_gt": (
                        _round_opt(pu21_gt["pu21_mae"], 4) if pu21_gt is not None else None
                    ),
                    "pu21_bias_vs_gt": (
                        _round_opt(pu21_gt["pu21_bias_mean"], 4) if pu21_gt is not None else None
                    ),
                    "pu21_bias_abs_vs_gt": (
                        _round_opt(abs(pu21_gt["pu21_bias_mean"]), 4) if pu21_gt is not None else None
                    ),
                    "pu21_bias_p95_vs_gt": (
                        _round_opt(pu21_gt["pu21_bias_p95"], 4) if pu21_gt is not None else None
                    ),
                    "chroma_bias_rg_vs_gt": (
                        _round_opt(pu21_gt["chroma_bias_rg"], 4) if pu21_gt is not None else None
                    ),
                    "chroma_bias_yb_vs_gt": (
                        _round_opt(pu21_gt["chroma_bias_yb"], 4) if pu21_gt is not None else None
                    ),
                    "vs_gt_hdr_exposure_range": (
                        [gt_exp[0], gt_exp[1]] if gt_exp is not None else None
                    ),
                }
                case_rec["legs"][lname] = m
                if cache_path is not None:
                    lkey = _key(csig, leg_ids[lname])
                    cache["legs"][lkey] = {
                        "case_name": cname,
                        "leg_name": lname,
                        "leg_id": leg_ids[lname],
                        "ref_id": ref_id,
                        "metrics": m,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    _save_cache()

                gt_str = f"vs_gt={gt_flip_mean:.4f} ({gt_psnr_mean:.2f}dB)" if gt_flip_mean is not None else "vs_gt=n/a"
                p99_s = f", p99={float(np.mean([s[1] for s in flip_stats_ref])):.4f}"
                print(
                    f"  {lname:14s} | vs_ref={float(np.mean(flips_ref)):.4f} (max={max(flips_ref):.4f}{p99_s}, {float(np.mean(psnrs_ref)):.2f}dB) | "
                    f"hf_rat={hf_ratio:.3f} | {gt_str} | badexp={badexp}",
                    flush=True,
                )
            results["cases"][cname] = case_rec
            _atomic_write_json(args.json_out, results)

    results["paired_vs_stock"] = _paired_vs_stock_summary(results, baseline=args.stock_leg)
    _atomic_write_json(args.json_out, results)
    print(f"\nWrote OOD matrix eval report -> {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
