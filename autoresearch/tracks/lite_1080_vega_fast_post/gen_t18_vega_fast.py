#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Expand a 27,392 B FSR 4.1.2 Lite t18 initializer into the 131,072 B
`t18_vega_fast` layout used by the lite_1080_vega_fast_post kernels.

Layout (exact 131,072 B = stock kInitializerSize):
  [0,      27392)   original t18_lite_std / t18_lite_up verbatim
  [32768,  80896)   Direct FP16 weights in [tap][k][oc] order (pre-scaled):
      pass1/pass2/pass3 + POST tables (see WEIGHT_SPECS)
  [80896,  81920)   Pre-scaled FP16 biases (bias_i32 * layer_scale)
  [81920,  98304)   POST round-2 tables (pass A/B; see below)
  [98304, 131072)   Winograd F(2x2,3x3) FP16 U4/256 tables [u][v][k][oc]
  POST regions (round-1 single-pass + round-2 split kernels):
      73216: post_dw  (9, 16, 16) f16  scale 1/64  -> offset tap*512 + k*32 + oc*2
      77824: post_pw1 (1, 16, 32) f16  scale 1/32  -> offset k*64 + oc*2
      78848: post_pw2 (1, 32, 16) f16  scale 1/32  -> offset k*32 + oc*2
      79872: post_ct  (4, 16,  8) f16  scale 1/32  -> offset pk*256 + k*16 + oc*2
              (oc 0..3 filter, oc 4..7 recurrent)
      81920: post_ct_f32 (4, 8, 16) f32 raw int8 -> offset pk*512 + row*64 + in*4
              (row 0..3 filter, row 4..7 recurrent; used by pass B)
      83968: post_dw_bc  (9, 16, 16) f16x2 broadcast -> tap*1024 + k*64 + oc*4
      93184: post_pw1_bc (1, 16, 32) f16x2 broadcast -> k*128 + oc*4
      95232: post_pw2_bc (1, 32, 16) f16x2 broadcast -> k*64 + oc*4
      97280: post_dw_bc_b (16) f16x2 broadcast
      97344: post_pw1_bc_b (32) f16x2 broadcast
      97472: post_pw2_bc_b (16) f16x2 broadcast
      97536: clamp/magic f16x2 constants (-128, 127, 0, 1024)
      81568: post_dw_b  (16) scale 1/64
      81600: post_pw1_b (32) scale 1/32
      81664: post_pw2_b (16) scale 1/32
      81696: post_ct_b  ( 8) scale 1/32  (0..3 filter, 4..7 recurrent)
      122880: post_dw_wino (4, 4, 16, 16) f16  -> u*2048 + v*512 + k*32 + oc*2
              (Y4 == conv / 64, same scale as post_dw_b)

Usage:
  python gen_t18_vega_fast.py --in t18_lite_std.bin --out t18_vega_fast.bin
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

G2 = np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]], dtype=np.float32)

WEIGHT_SPECS = [
    # (name, src_off, taps, oc, ic, dst_off, scale)
    ("p1_dw",    1152,  9, 16, 16, 32768, 1.0 / 64.0),
    ("p1_pw1",   3584,  1, 32, 16, 37376, 1.0 / 32.0),
    ("p1_pw2",   4224,  1, 16, 32, 38400, 1.0 / 32.0),
    ("p1_ds",    4864,  4, 32, 16, 39424, 1.0 / 32.0),
    ("p2_s1",    7040,  9, 16, 16, 43520, 1.0 / 64.0),
    ("p2_pw1",   9472,  1, 64, 32, 48128, 1.0 / 32.0),
    ("p2_pw2",  11776,  1, 32, 64, 52224, 1.0 / 32.0),
    ("p3_s1",   13952,  9, 16, 16, 56320, 1.0 / 64.0),
    ("p3_pw1",  16384,  1, 64, 32, 60928, 1.0 / 32.0),
    ("p3_pw2",  18688,  1, 32, 64, 65024, 1.0 / 32.0),
    ("p3_ct",   20864,  4, 16, 32, 69120, 1.0 / 32.0),
    ("post_dw", 23040,  9, 16, 16, 73216, 1.0 / 64.0),
    ("post_pw1",25472,  1, 32, 16, 77824, 1.0 / 32.0),
    ("post_pw2",26112,  1, 16, 32, 78848, 1.0 / 32.0),
    ("post_ct", 26752,  4,  8, 16, 79872, 1.0 / 32.0),
]

BIAS_SPECS = [
    # (name, src_off, count, dst_off, scale)
    ("p1_dw_b",    3456, 16, 80896, 1.0 / 64.0),
    ("p1_pw1_b",   4096, 32, 80928, 1.0 / 32.0),
    ("p1_pw2_b",   4736, 16, 80992, 1.0 / 32.0),
    ("p1_ds_b",    6912, 32, 81024, 1.0 / 32.0),
    ("p2_s1_b",    9344, 16, 81088, 1.0 / 64.0),
    ("p2_pw1_b",  11520, 64, 81120, 1.0 / 32.0),
    ("p2_pw2_b",  13824, 32, 81248, 1.0 / 32.0),
    ("p3_s1_b",   16256, 16, 81312, 1.0 / 64.0),
    ("p3_pw1_b",  18432, 64, 81344, 1.0 / 32.0),
    ("p3_pw2_b",  20736, 32, 81472, 1.0 / 32.0),
    ("p3_ct_b",   22912, 16, 81536, 1.0 / 32.0),
    ("post_dw_b", 25344, 16, 81568, 1.0 / 64.0),
    ("post_pw1_b",25984, 32, 81600, 1.0 / 32.0),
    ("post_pw2_b",26624, 16, 81664, 1.0 / 32.0),
    ("post_ct_b", 27264,  8, 81696, 1.0 / 32.0),
]

WINO_SPECS = [
    # (name, src_off, dst_off)
    ("p1_dw_wino",    1152,  98304),
    ("p2_s1_wino",    7040, 106496),
    ("p3_s1_wino",   13952, 114688),
    ("post_dw_wino", 23040, 122880),
]


def expand(raw: bytes) -> bytes:
    if len(raw) < 27392:
        raise ValueError(f"t18 source too small: {len(raw)} < 27392")
    out = bytearray(131072)
    out[0:27392] = raw[:27392]

    for name, src, taps, oc, ic, dst, scale in WEIGHT_SPECS:
        w = np.frombuffer(raw, dtype=np.int8, count=taps * oc * ic, offset=src)
        w = w.reshape(taps, oc, ic)
        # [tap][k][oc] layout, pre-scaled to FP16.
        wt = (w.transpose(0, 2, 1).astype(np.float32) * scale).astype(np.float16)
        b = wt.tobytes()
        assert dst + len(b) <= 80896, f"{name} overflow"
        out[dst:dst + len(b)] = b

    for name, src, count, dst, scale in BIAS_SPECS:
        bi = np.frombuffer(raw, dtype=np.int32, count=count, offset=src)
        bf = (bi.astype(np.float32) * scale).astype(np.float16)
        assert np.all(np.isfinite(bf)), f"{name} bias overflow"
        b = bf.tobytes()
        out[dst:dst + len(b)] = b

    ct_f32 = np.frombuffer(raw, dtype=np.int8, count=4 * 8 * 16, offset=26752)
    ct_f32 = ct_f32.astype(np.float32)
    out[81920:81920 + ct_f32.nbytes] = ct_f32.tobytes()

    # Duplicated-half (f16x2 broadcast) copies of the POST weights/biases so
    # the kernels can feed a 32-bit scalar dword directly to v_pk_fma_f16 with
    # no s_bfe weight extraction.
    bcast_specs = [
        ("post_dw", 23040, 9, 16, 16, 83968, 1.0 / 64.0),
        ("post_pw1", 25472, 1, 32, 16, 93184, 1.0 / 32.0),
        ("post_pw2", 26112, 1, 16, 32, 95232, 1.0 / 32.0),
    ]
    for name, src, taps, oc, ic, dst, scale in bcast_specs:
        w = np.frombuffer(raw, dtype=np.int8, count=taps * oc * ic, offset=src)
        w = w.reshape(taps, oc, ic).transpose(0, 2, 1).astype(np.float32) * scale
        wt = w.astype(np.float16)
        dup = np.repeat(wt.reshape(-1), 2)
        b = dup.tobytes()
        assert dst + len(b) <= 98304, f"{name} bcast overflow"
        out[dst:dst + len(b)] = b

    bcast_bias = [
        ("post_dw_b", 25344, 16, 97280, 1.0 / 64.0),
        ("post_pw1_b", 25984, 32, 97344, 1.0 / 32.0),
        ("post_pw2_b", 26624, 16, 97472, 1.0 / 32.0),
    ]
    for name, src, count, dst, scale in bcast_bias:
        bi = np.frombuffer(raw, dtype=np.int32, count=count, offset=src)
        bf = (bi.astype(np.float32) * scale).astype(np.float16)
        dup = np.repeat(bf, 2)
        b = dup.tobytes()
        assert dst + len(b) <= 98304, f"{name} bcast bias overflow"
        out[dst:dst + len(b)] = b

    consts = np.array([-128.0, -128.0, 127.0, 127.0, 0.0, 0.0, 1024.0, 1024.0], dtype=np.float16)
    out[97536:97536 + consts.nbytes] = consts.tobytes()

    for name, src, dst in WINO_SPECS:
        g = np.frombuffer(raw, dtype=np.int8, count=9 * 16 * 16, offset=src)
        g = g.reshape(3, 3, 16, 16).astype(np.float32)
        # U4[u,v,oc,ic] = sum_{i,j} G2[u,i] * g[i,j,oc,ic] * G2[v,j]
        u4 = np.einsum("ui,ijoc,vj->uvoc", G2, g, G2)
        # [u][v][k][oc], U4 / 256 so the inverse transform yields conv / 64.
        uf = (u4.transpose(0, 1, 3, 2) * (1.0 / 256.0)).astype(np.float16)
        assert np.all(np.isfinite(uf)), f"{name} overflow"
        b = uf.tobytes()
        assert len(b) == 8192 and dst + len(b) <= 131072
        out[dst:dst + len(b)] = b
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = expand(args.inp.read_bytes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"wrote {args.out} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
