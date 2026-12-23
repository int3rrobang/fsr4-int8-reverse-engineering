#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline SVD low-rank ceiling test for DS (64->32) and CT2D (32->64) weights.

Replaces the int8 weight matrix by its rank-r SVD truncation (rounded back to
int8) and measures end-to-end PSNR.  This is an *optimistic upper bound* for a
real low-rank implementation: it does not pay the intermediate-quantization
error that a two-stage int8 factorization would incur.

Usage:
  python offline_svd.py --t18 <base t18> --fixtures-dir <dir> [--out offline_svd.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sim_lite as S
from offline_prune import region

HERE = Path(__file__).resolve().parent


def svd_trunc(mat: np.ndarray, rank: int) -> np.ndarray:
    """mat: (O, K) -> rank-r truncated SVD, rounded+clipped to int8."""
    u, s, vt = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    r = min(rank, len(s))
    approx = (u[:, :r] * s[:r]) @ vt[:r, :]
    return np.clip(np.rint(approx), -128, 127).astype(np.int8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t18", type=Path, required=True)
    ap.add_argument("--fixtures-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "offline_svd.json")
    args = ap.parse_args()

    t18 = args.t18.read_bytes()[:27392]
    T = S.T18(t18)
    fx = args.fixtures_dir
    u11 = {
        "real": np.frombuffer((fx / "u11_real_pre.bin").read_bytes()[:S.SCRATCH_SIZE], dtype=np.uint8).copy(),
        "synth": np.frombuffer((fx / "u11_synth_seed42.bin").read_bytes()[:S.SCRATCH_SIZE], dtype=np.uint8).copy(),
    }
    states = {}
    for name, u in u11.items():
        b1, _ = S.stage_pass1(u.copy(), t18)
        b2, _ = S.stage_pass2(b1.copy(), t18)
        b3, _ = S.stage_pass3(b2.copy(), t18)
        states[name] = {"raw": u.copy(), "s1": b1, "s2": b2, "base": region(b3).copy()}

    results = []

    # ---- DS: full matrix (32 out x 64 in = 4 taps x 16 in) ----
    ds = T.dw(4864, 4, 32, 16)
    ds_full = np.concatenate([ds[t] for t in range(4)], axis=1)  # (32, 64)
    for rank in (16, 20, 24, 28, 30):
        ds_r = svd_trunc(ds_full, rank)
        ds_taps = ds_r.reshape(32, 4, 16).transpose(1, 0, 2).astype(np.int8)
        ov = {"ds": ds_taps}
        entry = {"layer": "p1_ds", "rank": rank, "rank_frac": rank / 32, "fixtures": {}}
        for name in ("real", "synth"):
            buf, _ = S.stage_pass1(states[name]["raw"].copy(), t18, override=ov)
            buf, _ = S.stage_pass2(buf, t18)
            buf, _ = S.stage_pass3(buf, t18)
            entry["fixtures"][name] = S.psnr_i8(region(buf), states[name]["base"])
        results.append(entry)
        print(json.dumps(entry), flush=True)

    # ---- CT2D (pass3): 4 subpixels x (16 out x 32 in) ----
    ct = T.ct(20864, 4, 16, 32)
    for rank in (8, 10, 12, 14, 15):
        ct_r = np.stack([svd_trunc(ct[t], rank) for t in range(4)], axis=0)
        ov = {"ct": ct_r}
        entry = {"layer": "p3_ct2d", "rank": rank, "rank_frac": rank / 16, "fixtures": {}}
        for name in ("real", "synth"):
            buf, _ = S.stage_pass3(states[name]["s2"].copy(), t18, override=ov)
            entry["fixtures"][name] = S.psnr_i8(region(buf), states[name]["base"])
        results.append(entry)
        print(json.dumps(entry), flush=True)

    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
