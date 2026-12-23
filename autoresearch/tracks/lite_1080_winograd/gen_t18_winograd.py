#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate t18_lite_std_winograd.bin: original int8 t18 + Winograd F(2x2,3x3) U4 tables.

The three neural Stage-1 layers of FSR 4.1.2 Lite (pass1/pass2/pass3) are dense
16->16 3x3 convolutions.  Winograd F(2x2,3x3) computes a 2x2 output tile from a
4x4 input patch using 16 elementwise 16x16 matmuls instead of 4 direct 3x3
convolutions (4096 vs 9216 MACs per tile).

Filter transform: U = G g G^T with
    G = [[1,0,0],[0.5,0.5,0.5],[0.5,-0.5,0.5],[0,0,1]]
We store U4 = 4*U = (2G) g (2G)^T, which is an EXACT integer matrix:
    G2 = [[2,0,0],[1,1,1],[1,-1,1],[0,0,2]]
so every entry is an integer with |U4| <= 4*288 = 1152 < 2048 (exact in both
float32 and IEEE-754 binary16).  With V = B^T d B (exact integer, |V| <= 512),
M4 = V . U4 is an exact integer with |M4| <= 16*512*1152 = 9,437,184 < 2^24
(exact in float32 FMA), and A^T M4 A = 4 * (direct 3x3 conv sum).  The final
divide by 4 is an exact integer shift, so Stage 1 is bit-exact for every int8
input.

Regions:
  [0,      131072)  original t18_lite_std.bin (int8 weights, int32 biases)
  [131072, 180224)  f32 U4 tables, 16384 B per pass (pass1, pass2, pass3)
  [180224, 204800)  f16 U4 tables,  8192 B per pass (pass1, pass2, pass3)

Table layout (per pass), index order [v][oc][g][u][ic0]:
  f32 byte offset = base + ((((v*16 + oc)*4 + g)*4 + u)*16)
  f16 byte offset = base + ((((v*16 + oc)*4 + g)*4 + u)*8)
where u,v in 0..3 (Winograd point), oc in 0..15, ic = 4*g + ic0.
A float4 load for (v,oc,g) has lanes u=0..3 reading 4 adjacent 16-byte chunks
(one 64-byte cache line per wave-load).

Usage:
  python gen_t18_winograd.py --in t18_lite_std.bin --out-dir <fixtures_dir>
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

T18_SLOT_SIZE = 131072
T18_WINO = 131072
T18_WINO_F16 = 180224
T18_WINO_F16S = 204800   # f16 scaled by 1/32 (exact) for f16x2-accumulator H4
WINO_F32_SIZE = 16384
WINO_F16_SIZE = 8192

# Stage-1 (16->16 3x3) int8 weight byte offsets in the original t18 blob.
STAGE1 = {
    "pass1": (1152, 3456),
    "pass2": (7040, 9344),
    "pass3": (13952, 16256),
}

G2 = np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]], dtype=np.int64)
BT = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], dtype=np.int64)
AT = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=np.int64)


def stage1_u4(src: bytes, start: int) -> np.ndarray:
    """Return U4[u][v][oc][ic] as int64 (shape 4,4,16,16)."""
    g = np.frombuffer(src[start:start + 2304], dtype=np.int8).reshape(3, 3, 16, 16).astype(np.int64)
    # U4[u,v,oc,ic] = sum_{a,b} G2[u,a] g[a,b,oc,ic] G2[v,b]
    return np.einsum("ua,aboi,vb->uvoi", G2, g, G2)


def pack_f32(u4: np.ndarray) -> bytes:
    out = bytearray(WINO_F32_SIZE)
    for v in range(4):
        for oc in range(16):
            for u in range(4):
                for g in range(4):
                    off = (((v * 16 + oc) * 4 + g) * 4 + u) * 16
                    vals = u4[u, v, oc, g * 4:g * 4 + 4].astype("<f4")
                    struct.pack_into("<4f", out, off, *vals)
    return bytes(out)


def pack_f16(u4: np.ndarray, scale: float = 1.0) -> bytes:
    out = bytearray(WINO_F16_SIZE)
    for v in range(4):
        for oc in range(16):
            for u in range(4):
                for g in range(4):
                    off = (((v * 16 + oc) * 4 + g) * 4 + u) * 8
                    vals = (u4[u, v, oc, g * 4:g * 4 + 4].astype(np.float64) * scale).astype("<f2")
                    out[off:off + 8] = vals.tobytes()
    return bytes(out)


def verify(src: bytes, seed: int = 1234, trials: int = 200) -> dict:
    """Verify the exact integer Winograd identity on random + extreme 4x4x16 patches."""
    rng = np.random.default_rng(seed)
    report = {}
    for name, (start, _end) in STAGE1.items():
        g = np.frombuffer(src[start:start + 2304], dtype=np.int8).reshape(3, 3, 16, 16).astype(np.int64)
        u4 = stage1_u4(src, start)
        assert np.array_equal(u4.astype(np.float32).astype(np.int64), u4)
        worst_m = worst_y = 0
        for trial in range(trials):
            if trial == 0:
                d = np.full((4, 4, 16), 127, dtype=np.int64)
            elif trial == 1:
                d = np.full((4, 4, 16), -128, dtype=np.int64)
            elif trial == 2:
                cb = np.indices((4, 4)).sum(0) % 2
                d = np.broadcast_to((cb * 255 - 128)[:, :, None], (4, 4, 16)).copy()
            else:
                d = rng.integers(-128, 128, (4, 4, 16), dtype=np.int64)
            direct = np.zeros((2, 2, 16), dtype=np.int64)
            for oy in range(2):
                for ox in range(2):
                    direct[oy, ox] = np.einsum("abc,abdc->d", d[oy:oy + 3, ox:ox + 3, :], g)
            v = np.einsum("ua,abx,vb->uvx", BT, d, BT).astype(np.int64)
            # exact float32 FMA accumulation emulation
            m4 = np.zeros((4, 4, 16), dtype=np.float64)
            for u in range(4):
                for vv in range(4):
                    acc = np.zeros(16, dtype=np.float32)
                    for ic in range(16):
                        prod = (v[u, vv, ic].astype(np.float32) * u4[u, vv, :, ic].astype(np.float32))
                        acc = (acc + prod).astype(np.float32)
                    m4[u, vv] = acc.astype(np.float64)
            assert np.all(m4 == np.round(m4))
            m4i = np.round(m4).astype(np.int64)
            y4 = np.einsum("yu,uvc,vx->yxc", AT, m4i, AT.T)
            assert np.all(y4 % 4 == 0)
            y = y4 >> 2
            assert np.array_equal(y, direct), (name, trial)
            worst_m = max(worst_m, int(np.abs(m4i).max()))
            worst_y = max(worst_y, int(np.abs(y4).max()))
        report[name] = {
            "u4_max_abs": int(np.abs(u4).max()),
            "max_m4": worst_m,
            "max_y4": worst_y,
            "m4_under_2p24": worst_m < (1 << 24),
            "exact": True,
        }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", type=Path, required=True, help="t18_lite_std.bin")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()
    src = args.src.read_bytes()
    if len(src) < T18_SLOT_SIZE:
        raise SystemExit(f"input too small: {len(src)} < {T18_SLOT_SIZE}")
    orig = src[:T18_SLOT_SIZE]
    out = bytearray(T18_WINO_F16S + 3 * WINO_F16_SIZE)
    out[0:T18_SLOT_SIZE] = orig
    stats = {}
    for idx, name in enumerate(("pass1", "pass2", "pass3")):
        start, _end = STAGE1[name]
        u4 = stage1_u4(src, start)
        out[T18_WINO + idx * WINO_F32_SIZE:T18_WINO + (idx + 1) * WINO_F32_SIZE] = pack_f32(u4)
        out[T18_WINO_F16 + idx * WINO_F16_SIZE:T18_WINO_F16 + (idx + 1) * WINO_F16_SIZE] = pack_f16(u4)
        out[T18_WINO_F16S + idx * WINO_F16_SIZE:T18_WINO_F16S + (idx + 1) * WINO_F16_SIZE] = pack_f16(u4, 1.0 / 32.0)
        stats[name] = {"u4_max_abs": int(np.abs(u4).max())}
    verify_report = {} if args.skip_verify else verify(src)
    name = "t18_lite_std_winograd.bin"
    (args.out_dir / name).write_bytes(bytes(out))
    print(json.dumps({
        "out_dir": str(args.out_dir), "file": name, "size": len(out),
        "t18_wino": T18_WINO, "t18_wino_f16": T18_WINO_F16,
        "tables": stats, "verify": verify_report,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
