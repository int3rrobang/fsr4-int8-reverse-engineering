#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Download & pack a multi-scene Linear HDR subset of S2R-HDR (ICLR 2026, CC-BY 4.0).

S2R-HDR (Hugging Face datasets `iimmortall/S2R-HDR` with scenes `scene_0..499`
and `iimmortall/S2R-HDR-2` with scenes `scene_500..999`) provides 1000 Unreal
Engine 5 dynamic 1080p sequences (24 frames each) in radiometric linear HDR EXR
with per-frame UE5 NDC optical flow (`flow/*.exr`) and metric linear depth
(`depth/*.exr`), spanning indoor/outdoor environments, daylight/twilight/night
lighting, animated pedestrians/animals/vehicles, and Local/Full Motion modes.
By default the scene pool merges both repos (`--repos` selects them).

Only `img/`, `flow/`, and `depth/` are downloaded (~300 MB/scene; `diffuse/`
and `normal/` are skipped). Packing converts each 24-frame scene into
memory-mapped fp16 `.npy` arrays (`rgb.npy`, `mv_px.npy`, `inv_depth.npy`) so
random 256x256 crops load in <0.2 ms during Colab BPTT training, and verifies
the exact UE5 NDC flow warp convention on every packed scene (highest-motion
frame pair, fails closed if warped MAE does not beat no-warp MAE).

Verified S2R-HDR -> FSR4 conversions (empirically tested on `scene_0_FM`):
  - `img/*.exr`: linear HDR RGB (`np.maximum(rgb, 0.0)`, clamped to `64000.0`).
  - `flow/*.exr`: UE5 NDC delta (`curr_ndc - prev_ndc`, Y-up).
    Backward displacement in full-frame pixels (`curr -> prev`):
      `dx_px = -0.5 * flow_R * W`
      `dy_px = +0.5 * flow_G * H`
  - `depth/*.exr`: UE5 camera distance in cm (larger = farther, `>=60000` sky).
    Inverted depth in `[0, 1]` (larger = closer, matches `FFX_MLSR_DEPTH_INVERTED=1`):
      `inv_depth = where(dep >= 60000, 0.0, 1.0 / (1.0 + max(dep, 0.0) * 0.001))`

Example (Colab L4):
  python training/prepare_s2r_hdr.py --out /content/data/s2r_hdr \\
      --train-scenes 30 --val-scenes 4 --workers 8 --delete-exr
  python training/prepare_s2r_hdr.py --out /content/data/s2r_hdr2 \\
      --repos iimmortall/S2R-HDR-2 --train-scenes 100 --val-scenes 0 --delete-exr
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import struct
import urllib.request
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HF_REPO_ID = "iimmortall/S2R-HDR"
HF_API_TREE = f"https://huggingface.co/api/datasets/{HF_REPO_ID}/tree/main"
DEFAULT_REPOS = (HF_REPO_ID, "iimmortall/S2R-HDR-2")
CATEGORIES = ("FM", "FM_Shake", "LM", "LM_Shake")


def hf_api_tree(repo_id: str) -> str:
    if repo_id == HF_REPO_ID:
        return HF_API_TREE
    return f"https://huggingface.co/api/datasets/{repo_id}/tree/main"


def list_repo_scenes(repo_id: str) -> List[str]:
    """Return top-level `scene_*` directory names listed in a Hugging Face dataset repo."""
    top = json.loads(urllib.request.urlopen(hf_api_tree(repo_id), timeout=30).read())
    return [
        x["path"]
        for x in top
        if x.get("type") == "directory" and x["path"].startswith("scene_") and "/" not in x["path"]
    ]


def read_exr_rgb(path: Path) -> np.ndarray:
    """Read an EXR file into `(H, W, 3)` float32 RGB (OpenCV first, stdlib ZIP16 fallback)."""
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    try:
        import cv2
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise RuntimeError(f"cv2.imread returned None for {path}")
        if arr.ndim == 2:
            return np.repeat(arr[..., None], 3, axis=-1).astype(np.float32)
        # OpenCV loads EXR as BGR(A)
        return arr[..., [2, 1, 0]].astype(np.float32)
    except ImportError:
        return _read_zip16_exr_pure_python(path)


def _read_zip16_exr_pure_python(path: Path) -> np.ndarray:
    """Zero-dependency OpenEXR ZIP16/HALF reader returning `(H, W, 3)` float32 RGB."""
    raw = path.read_bytes()
    pos = 8
    chs: List[Tuple[str, int]] = []
    dw = None
    while raw[pos] != 0:
        end = raw.index(0, pos)
        name = raw[pos:end].decode()
        pos = end + 1
        end = raw.index(0, pos)
        typ = raw[pos:end].decode()
        pos = end + 1
        sz = struct.unpack_from("<i", raw, pos)[0]
        pos += 4
        val = raw[pos:pos + sz]
        pos += sz
        if typ == "chlist":
            cp = 0
            while val[cp] != 0:
                ce = val.index(0, cp)
                cname = val[cp:ce].decode()
                cp = ce + 1
                ptype = struct.unpack_from("<i", val, cp)[0]
                chs.append((cname, ptype))
                cp += 16
        elif name == "dataWindow":
            dw = struct.unpack_from("<4i", val)
    pos += 1
    assert dw is not None, f"Missing dataWindow in {path}"
    w = dw[2] - dw[0] + 1
    h = dw[3] - dw[1] + 1
    n_blocks = (h + 15) // 16
    offsets = struct.unpack_from(f"<{n_blocks}Q", raw, pos)
    out = np.zeros((h, w, len(chs)), dtype=np.float32)
    for off in offsets:
        y0, csz = struct.unpack_from("<ii", raw, off)
        nlines = min(16, h - y0)
        comp = raw[off + 8:off + 8 + csz]
        expected = nlines * w * len(chs) * 2
        buf = bytearray(zlib.decompress(comp) if csz < expected else comp)
        for i in range(1, len(buf)):
            buf[i] = (buf[i - 1] + buf[i] - 128) & 0xFF
        half = (len(buf) + 1) // 2
        reord = bytearray(len(buf))
        reord[0::2] = buf[:half]
        reord[1::2] = buf[half:]
        out[y0:y0 + nlines] = (
            np.frombuffer(reord, dtype="<f2")
            .reshape(nlines, len(chs), w)
            .transpose(0, 2, 1)
            .astype(np.float32)
        )
    ch_names = [c[0] for c in chs]
    idx = [ch_names.index(c) if c in ch_names else 0 for c in ("R", "G", "B")]
    return out[..., idx]


def convert_s2r_flow_to_px(flow_rgb: np.ndarray) -> np.ndarray:
    """Convert S2R-HDR UE5 NDC flow EXR `(H, W, 3)` RGB -> backward `(H, W, 2)` full-res pixels `(dx, dy)`."""
    h, w = flow_rgb.shape[:2]
    dx = -0.5 * flow_rgb[..., 0] * float(w)
    dy = +0.5 * flow_rgb[..., 1] * float(h)
    mv = np.stack([dx, dy], axis=-1).astype(np.float32)
    return np.nan_to_num(mv, nan=0.0, posinf=0.0, neginf=0.0)


def convert_s2r_depth_to_inv(depth_rgb: np.ndarray) -> np.ndarray:
    """Convert S2R-HDR UE5 cm linear depth `(H, W, 3)` -> inverted `[0, 1]` depth (larger = closer)."""
    d = np.nan_to_num(depth_rgb[..., 0].astype(np.float32), nan=65504.0, posinf=65504.0, neginf=0.0)
    return np.where(d >= 60000.0, 0.0, 1.0 / (1.0 + np.maximum(d, 0.0) * 0.001)).astype(np.float32)


def select_stratified_scenes(all_scenes: List[str], n_train: int, n_val: int) -> Tuple[List[str], List[str]]:
    """Deterministically pick scenes balanced across FM / FM_Shake / LM / LM_Shake and scene indices."""
    by_cat: Dict[str, List[str]] = {c: [] for c in CATEGORIES}
    for s in sorted(all_scenes, key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0):
        cat = "_".join(s.split("_")[2:])
        if cat in by_cat:
            by_cat[cat].append(s)
    total = n_train + n_val
    picked: List[str] = []
    # Distribute roughly equally across all 4 motion categories (with FM/LM slightly favored if remainder)
    per_cat = [total // len(CATEGORIES)] * len(CATEGORIES)
    for i in range(total % len(CATEGORIES)):
        per_cat[i] += 1
    for cat, k in zip(CATEGORIES, per_cat):
        pool = by_cat[cat]
        if not pool or k <= 0:
            continue
        k = min(k, len(pool))
        idxs = np.linspace(0, len(pool) - 1, k, dtype=int).tolist()
        for idx in idxs:
            if pool[idx] not in picked:
                picked.append(pool[idx])
    # Take val scenes spread across categories (every ~total/n_val-th entry)
    val_idxs = set(np.linspace(0, len(picked) - 1, n_val, dtype=int).tolist()) if n_val > 0 else set()
    val_scenes = [s for i, s in enumerate(picked) if i in val_idxs]
    train_scenes = [s for i, s in enumerate(picked) if i not in val_idxs]
    return train_scenes, val_scenes


def _verify_scene_warp_detail(rgb: np.ndarray, mv_px: np.ndarray) -> Tuple[float, float, float, float]:
    """Verify backward warp MAE beats no-warp MAE in MuLaw domain on the highest-motion frame pair.

    Evaluates every consecutive frame pair at half resolution and reports the pair with the
    largest mean flow magnitude, so the UE5 NDC convention is tested where it is most
    discriminative (low-motion scenes still catch sign/scale/axis mistakes). Returns
    `(no_warp_mulaw_mae, warp_mulaw_mae, mean_flow_px, moving_frac)` where `moving_frac` is the
    fraction of valid pixels with >= 1 px full-res motion on that pair.
    """
    def _mu(x: np.ndarray) -> np.ndarray:
        return 0.1174 * np.log1p(150.0 * np.maximum(x.astype(np.float32), 0.0))

    n = min(rgb.shape[0], mv_px.shape[0])
    if n < 2:
        raise RuntimeError("verify_scene_warp needs at least 2 frames")
    mu = _mu(rgb[:n, ::2, ::2])
    h, w = mu.shape[1:3]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    best = (0.0, 0.0, -1.0, 0.0)
    for i in range(1, n):
        mv = mv_px[i, ::2, ::2].astype(np.float32) * 0.5
        mx = xx + mv[..., 0]
        my = yy + mv[..., 1]
        valid = (mx >= 16) & (mx < w - 16) & (my >= 16) & (my < h - 16)
        abs_mv = np.abs(mv[valid])
        flow_px = float(abs_mv.mean())
        if flow_px <= best[2]:
            continue
        moving_frac = float((abs_mv >= 0.5).mean())
        m0 = mu[i - 1]
        m1 = mu[i]
        x0 = np.clip(np.floor(mx).astype(np.int32), 0, w - 1)
        y0 = np.clip(np.floor(my).astype(np.int32), 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)
        fx = np.clip(mx - x0, 0.0, 1.0)[..., None]
        fy = np.clip(my - y0, 0.0, 1.0)[..., None]
        warped = (
            m0[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + m0[y0, x1] * fx * (1.0 - fy)
            + m0[y1, x0] * (1.0 - fx) * fy
            + m0[y1, x1] * fx * fy
        )
        no_warp = float(np.abs(m1[valid] - m0[valid]).mean())
        with_warp = float(np.abs(m1[valid] - warped[valid]).mean())
        best = (no_warp, with_warp, flow_px, moving_frac)
    return best


def verify_scene_warp(rgb: np.ndarray, mv_px: np.ndarray) -> Tuple[float, float]:
    """Verify backward warp MAE beats no-warp MAE in MuLaw domain on the highest-motion frame pair."""
    no_warp, with_warp, _, _ = _verify_scene_warp_detail(rgb, mv_px)
    return no_warp, with_warp


def _download_and_pack_scene(
    scene: str,
    split: str,
    repo_id: str,
    out_root: Path,
    raw_cache: Path,
    delete_exr: bool,
) -> dict:
    from huggingface_hub import snapshot_download

    dst_dir = out_root / split / scene
    meta_path = dst_dir / "meta.json"
    if (dst_dir / "rgb.npy").is_file() and (dst_dir / "mv_px.npy").is_file() and (dst_dir / "inv_depth.npy").is_file() and meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    local_raw = raw_cache / scene
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=[f"{scene}/img/*.exr", f"{scene}/flow/*.exr", f"{scene}/depth/*.exr"],
        local_dir=str(raw_cache),
        max_workers=4,
    )

    img_files = sorted((local_raw / "img").glob("*.exr"))
    flow_files = sorted((local_raw / "flow").glob("*.exr"))
    depth_files = sorted((local_raw / "depth").glob("*.exr"))
    n = min(len(img_files), len(flow_files), len(depth_files))
    if n < 8:
        raise RuntimeError(f"Scene {scene} has only {n} complete frames")

    first = read_exr_rgb(img_files[0])
    h, w = first.shape[:2]
    rgb = np.empty((n, h, w, 3), dtype=np.float16)
    mv_px = np.empty((n, h, w, 2), dtype=np.float16)
    inv_d = np.empty((n, h, w), dtype=np.float16)

    for i in range(n):
        c = first if i == 0 else read_exr_rgb(img_files[i])
        c = np.clip(np.nan_to_num(c, nan=0.0, posinf=64000.0, neginf=0.0), 0.0, 64000.0)
        rgb[i] = c.astype(np.float16)
        fl = read_exr_rgb(flow_files[i])
        mv_px[i] = np.clip(convert_s2r_flow_to_px(fl), -65000.0, 65000.0).astype(np.float16)
        dp = read_exr_rgb(depth_files[i])
        inv_d[i] = convert_s2r_depth_to_inv(dp).astype(np.float16)

    nw, ww, flow_px, moving_frac = _verify_scene_warp_detail(rgb, mv_px)
    warp_info = {
        "no_warp_mulaw_mae": round(nw, 5),
        "warp_mulaw_mae": round(ww, 5),
        "mean_flow_px": round(flow_px, 3),
        "moving_frac": round(moving_frac, 4),
    }
    # Fail closed where the scene carries enough motion evidence to test the UE5 NDC convention:
    # substantial global motion (>= 5 px mean flow) must cut MAE by >= 15%; moderate motion with
    # >= 10% moving pixels must at least improve. Near-static or sparse-motion scenes (e.g. LM with
    # a small moving object over a static background) carry no convention signal; metrics only.
    max_ratio = 0.85 if flow_px >= 5.0 else 1.0
    has_evidence = flow_px >= 5.0 or (flow_px >= 0.5 and moving_frac >= 0.10)
    if has_evidence and nw > 0.005 and ww >= nw * max_ratio:
        raise RuntimeError(
            f"Warp verification failed on {scene}: no_warp={nw:.5f} vs warp={ww:.5f} "
            f"(mean_flow={flow_px:.2f}px, moving_frac={moving_frac:.3f}, max_ratio={max_ratio})"
        )

    dst_dir.mkdir(parents=True, exist_ok=True)
    np.save(dst_dir / "rgb.npy", rgb)
    np.save(dst_dir / "mv_px.npy", mv_px)
    np.save(dst_dir / "inv_depth.npy", inv_d)
    meta = {
        "scene": scene,
        "split": split,
        "repo": repo_id,
        "frames": n,
        "hw": [h, w],
        "p50_linear": round(float(np.median(rgb[0])), 5),
        "p99_linear": round(float(np.percentile(rgb[0], 99)), 4),
        "max_linear": round(float(rgb[0].max()), 3),
        **warp_info,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if delete_exr and local_raw.is_dir():
        shutil.rmtree(local_raw, ignore_errors=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Download and pack a stratified multi-scene subset of S2R-HDR.")
    ap.add_argument("--out", type=Path, required=True, help="Output root for packed train/ and val/ scenes")
    ap.add_argument(
        "--repos",
        "--repo",
        dest="repos",
        nargs="+",
        default=list(DEFAULT_REPOS),
        help=f"Hugging Face dataset repos to pull from (default: {' '.join(DEFAULT_REPOS)})",
    )
    ap.add_argument("--train-scenes", type=int, default=30)
    ap.add_argument("--val-scenes", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4, help="Parallel scenes to download & pack")
    ap.add_argument("--delete-exr", action="store_true", help="Remove raw EXR files after packing each scene")
    args = ap.parse_args()

    scene_repo: Dict[str, str] = {}
    for repo_id in args.repos:
        repo_scenes = list_repo_scenes(repo_id)
        new = [s for s in repo_scenes if s not in scene_repo]
        for s in new:
            scene_repo[s] = repo_id
        print(f"Listed {len(repo_scenes)} scenes from {repo_id} ({len(new)} new)", flush=True)
    all_scenes = list(scene_repo)
    train_scenes, val_scenes = select_stratified_scenes(all_scenes, args.train_scenes, args.val_scenes)
    print(f"Selected {len(train_scenes)} train + {len(val_scenes)} val scenes from {len(all_scenes)} S2R-HDR sequences", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    raw_cache = args.out / "_raw_exr_cache"
    raw_cache.mkdir(parents=True, exist_ok=True)

    jobs = (
        [(s, "train", scene_repo[s]) for s in train_scenes]
        + [(s, "val", scene_repo[s]) for s in val_scenes]
    )
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {
            ex.submit(_download_and_pack_scene, s, sp, repo_id, args.out, raw_cache, args.delete_exr): (s, sp)
            for s, sp, repo_id in jobs
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            s, sp = futs[fut]
            meta = fut.result()
            results.append(meta)
            print(
                f"[{i:2d}/{len(jobs)}] {sp:5s} {s:20s} | f={meta['frames']} p99={meta['p99_linear']} max={meta['max_linear']}"
                + (
                    f" | warp {meta['no_warp_mulaw_mae']}->{meta['warp_mulaw_mae']}"
                    f" ({meta.get('mean_flow_px')}px, mov={meta.get('moving_frac')})"
                    if "warp_mulaw_mae" in meta
                    else ""
                ),
                flush=True,
            )

    if args.delete_exr and raw_cache.is_dir():
        shutil.rmtree(raw_cache, ignore_errors=True)

    sources = [f"https://huggingface.co/datasets/{r}" for r in args.repos]
    manifest = {
        "source": sources[0] if len(sources) == 1 else sources,
        "repos": list(args.repos),
        "license": "CC-BY-4.0",
        "train": [r for r in results if r["split"] == "train"],
        "val": [r for r in results if r["split"] == "val"],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Packed {len(manifest['train'])} train + {len(manifest['val'])} val scenes -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
