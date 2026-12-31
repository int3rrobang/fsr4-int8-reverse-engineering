# SPDX-License-Identifier: MIT
"""Repack S2R-HDR scenes into tiled sidecar arrays for low-volume random crops.

`S2RHDRSequenceDataset` samples 256x256 crops from 1080x1920 fp16 scenes. With the
row-major layout, one 12-frame crop faults whole 1920-px rows: ~62 MB read from disk
per sample. This helper writes an optional `<scene>/tile64/{rgb,inv_depth,mv_px}.npy`
sidecar laid out as `(N, nty, ntx, 64, 64, C)`; a 256x256 even-aligned crop then
touches at most 5x5 tiles (~1.5x crop area instead of 7.5x, ~14 MB/sample).
`S2RHDRSequenceDataset` picks the sidecar up automatically and falls back to the raw
arrays when it is absent, so existing data roots keep working unchanged.

Usage: `python tile_s2r_hdr.py /content/data/s2r_hdr [--tile 64] [--workers 2] [--force]`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

import numpy as np

TILE = 64
NAMES = ("rgb", "inv_depth", "mv_px")


def pack_scene(sdir_str: str, tile: int = TILE, force: bool = False) -> str:
    sdir = Path(sdir_str)
    out_dir = sdir / f"tile{tile}"
    if not force and all((out_dir / f"{n}.npy").is_file() for n in NAMES):
        return f"skip {sdir.name}"
    out_dir.mkdir(exist_ok=True)
    for name in NAMES:
        src = np.load(sdir / f"{name}.npy", mmap_mode="r")
        arr = src[..., None] if src.ndim == 3 else src
        n_frames, h, w, c = arr.shape
        nty = (h + tile - 1) // tile
        ntx = (w + tile - 1) // tile
        tmp = out_dir / f"{name}.npy.tmp"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=arr.dtype, shape=(n_frames, nty, ntx, tile, tile, c))
        pad = np.zeros((nty * tile, ntx * tile, c), dtype=arr.dtype)
        for f in range(n_frames):
            pad[:h, :w] = arr[f]
            out[f] = pad.reshape(nty, tile, ntx, tile, c).transpose(0, 2, 1, 3, 4)
        out.flush()
        del out
        tmp.replace(out_dir / f"{name}.npy")
    return f"packed {sdir.name}"


def _find_scenes(root: Path) -> List[Path]:
    scenes: List[Path] = []
    for base in (root, root / "train", root / "val"):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if d.is_dir() and (d / "rgb.npy").is_file():
                scenes.append(d)
    return scenes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="Packed S2R-HDR root (scene dirs, or train/ + val/ subdirs)")
    ap.add_argument("--tile", type=int, default=TILE)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    scenes = _find_scenes(args.root)
    if not scenes:
        raise SystemExit(f"No packed scenes found under {args.root}")
    print(f"packing {len(scenes)} scenes with tile={args.tile} workers={args.workers}", flush=True)
    if args.workers <= 1:
        for s in scenes:
            print(pack_scene(str(s), args.tile, args.force), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for msg in ex.map(pack_scene, [str(s) for s in scenes], [args.tile] * len(scenes), [args.force] * len(scenes)):
                print(msg, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
