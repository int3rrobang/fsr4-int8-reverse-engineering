#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Download a subset (or full train split) of the CC-BY-4.0 Spring dataset on Colab.

Spring (Mehl et al., CVPR 2023, https://spring-benchmark.org/, DaRUS DOI
10.18419/darus-3376) renders 37 photorealistic 1920x1080 Blender Studio movie
sequences with exact backward optical flow (.flo5) and disparity (.dsp5) under
CC-BY 4.0.

Usage (on Colab VM):
  python training/prepare_spring.py --out /content/data/spring --max-seqs 10
"""
from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

DARUS_API = "https://darus.uni-stuttgart.de/api/datasets/:persistentId/?persistentId=doi:10.18419/darus-3376"
DARUS_FILE = "https://darus.uni-stuttgart.de/api/access/datafile/{file_id}"

WANTED_ARCHIVES = (
    "train_frame_left.zip",
    "train_flow_BW_left.zip",
    "train_disp1_left.zip",
)


def fetch_darus_file_ids() -> dict[str, tuple[int, int]]:
    with urllib.request.urlopen(DARUS_API, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    files = meta["data"]["latestVersion"]["files"]
    out: dict[str, tuple[int, int]] = {}
    for f in files:
        df = f["dataFile"]
        out[df["filename"]] = (int(df["id"]), int(df.get("filesize", 0)))
    return out


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"  [skip] {dst.name} already exists ({dst.stat().st_size / 1e9:.2f} GB)")
        return
    print(f"  [get]  {dst.name} <- {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as out:
        total = int(r.headers.get("Content-Length", "0") or 0)
        done = 0
        next_report = 250 * 1024 * 1024
        while True:
            chunk = r.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if done >= next_report:
                pct = f" ({100.0 * done / total:.1f}%)" if total else ""
                print(f"    {done / 1e9:.2f} GB{pct}", flush=True)
                next_report += 250 * 1024 * 1024
    tmp.replace(dst)


def _member_rel(member: str) -> Path:
    """Strip the archive's top-level `spring/` wrapper so files land as `<out>/train/<seq_id>/...`."""
    p = Path(member)
    if len(p.parts) >= 2 and p.parts[0] == "spring":
        return Path(*p.parts[1:])
    return p


def _member_seq_id(member: str) -> str:
    parts = _member_rel(member).parts
    # Expected: train/<seq_id>/...
    return parts[1] if len(parts) >= 2 and parts[0] == "train" else parts[0]


def extract_subset(zpath: Path, out_dir: Path, keep_seqs: set[str] | None) -> None:
    print(f"  [unzip] {zpath.name} -> {out_dir}")
    with zipfile.ZipFile(zpath, "r") as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            seq_id = _member_seq_id(member)
            if keep_seqs is not None and seq_id not in keep_seqs:
                continue
            target = out_dir / _member_rel(member)
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())


def select_diverse_seqs(seqs: list[str], max_seqs: int) -> set[str] | None:
    if max_seqs <= 0 or max_seqs >= len(seqs):
        return None
    if max_seqs == 1:
        return {seqs[0]}
    # Evenly spaced across the movie rather than N consecutive shots of one scene.
    step = (len(seqs) - 1) / float(max_seqs - 1)
    picks = [seqs[int(round(i * step))] for i in range(max_seqs)]
    return set(picks)


def extract_remote_subset(url: str, out_dir: Path, keep_seqs: set[str] | None, label: str) -> list[str]:
    """Use HTTP Range requests via `remotezip` to pull ONLY selected sequences."""
    from remotezip import RemoteZip
    print(f"  [remotezip] {label} <- {url}", flush=True)
    with RemoteZip(url) as zf:
        names = [m for m in zf.namelist() if not m.endswith("/")]
        all_seqs = sorted({_member_seq_id(m) for m in names})
        if keep_seqs is None:
            wanted = names
        else:
            wanted = [m for m in names if _member_seq_id(m) in keep_seqs]
        print(f"    pulling {len(wanted)}/{len(names)} files ({len(keep_seqs) if keep_seqs else len(all_seqs)} seqs)", flush=True)
        done_bytes = 0
        for idx, member in enumerate(wanted, 1):
            target = out_dir / _member_rel(member)
            if target.is_file() and target.stat().st_size > 0:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(member)
            target.write_bytes(data)
            done_bytes += len(data)
            if idx % 200 == 0 or idx == len(wanted):
                print(f"    [{label}] {idx}/{len(wanted)} files ({done_bytes / 1e9:.2f} GB)", flush=True)
        return all_seqs


def main() -> int:
    ap = argparse.ArgumentParser(description="Download Spring (CC-BY 4.0) train archives for Lite training.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (e.g. /content/data/spring)")
    ap.add_argument("--max-seqs", type=int, default=0, help="Keep N evenly spaced sequences (0 = all 37)")
    ap.add_argument("--remote", action="store_true", help="Stream only selected sequences via HTTP Range (requires remotezip; avoids downloading full 71 GB zips)")
    ap.add_argument("--list-only", action="store_true", help="Query DaRUS file sizes without downloading")
    ap.add_argument("--delete-zips", action="store_true", help="Delete zip files after extraction to save Colab disk")
    args = ap.parse_args()

    file_map = fetch_darus_file_ids()
    for name in WANTED_ARCHIVES:
        if name not in file_map:
            raise RuntimeError(f"Expected {name} not found in DaRUS dataset {DARUS_API}")
        fid, fsz = file_map[name]
        print(f"  {name:26s} id={fid}  size={fsz / 1e9:.2f} GB")
    if args.list_only:
        return 0

    if args.remote:
        from remotezip import RemoteZip
        frame_fid, _ = file_map["train_frame_left.zip"]
        frame_url = DARUS_FILE.format(file_id=frame_fid)
        with RemoteZip(frame_url) as zf:
            seqs = sorted({_member_seq_id(m) for m in zf.namelist() if m.endswith(".png")})
        keep_seqs = select_diverse_seqs(seqs, args.max_seqs)
        print(f"Selecting {len(keep_seqs) if keep_seqs else len(seqs)}/{len(seqs)} sequences: "
              f"{sorted(keep_seqs) if keep_seqs else 'ALL'}", flush=True)
        for name in WANTED_ARCHIVES:
            fid, _ = file_map[name]
            extract_remote_subset(DARUS_FILE.format(file_id=fid), args.out, keep_seqs, name)
        print(f"Spring ready at {args.out}")
        return 0

    zdir = args.out / "_zips"
    for name in WANTED_ARCHIVES:
        fid, _ = file_map[name]
        download_file(DARUS_FILE.format(file_id=fid), zdir / name)

    keep_seqs: set[str] | None = None
    if args.max_seqs > 0:
        with zipfile.ZipFile(zdir / "train_frame_left.zip", "r") as zf:
            seqs = sorted({_member_seq_id(m) for m in zf.namelist() if m.endswith(".png")})
        keep_seqs = select_diverse_seqs(seqs, args.max_seqs)
        print(f"Selecting {len(keep_seqs)}/{len(seqs)} sequences: {sorted(keep_seqs)}")

    for name in WANTED_ARCHIVES:
        zpath = zdir / name
        extract_subset(zpath, args.out, keep_seqs)
        if args.delete_zips:
            zpath.unlink(missing_ok=True)
    print(f"Spring ready at {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
