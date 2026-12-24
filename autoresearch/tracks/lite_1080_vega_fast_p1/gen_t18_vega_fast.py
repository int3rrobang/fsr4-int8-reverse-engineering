#!/usr/bin/env python3
"""Generate unified 131,072 B t18_vega_fast.bin for Vega 8 Rapid Packed Math (v_pk_fma_f16) + Winograd F(2x2,3x3).

Layout (exact 131,072 B = stock kInitializerSize):
  [0,      27392)   original t21_lite_std / t21_lite_up verbatim (PRE stem + raw int8/int32)
  [32768,  80896)   Direct FP16 weights in [tap][k][oc] layout:
      32768: p1_dw    (9,  16, 16) f16  scale=1/64   4608 B
      37376: p1_pw1   (1,  16, 32) f16  scale=1/32   1024 B
      38400: p1_pw2   (1,  32, 16) f16  scale=1/32   1024 B
      39424: p1_ds    (4,  16, 32) f16  scale=1/32   4096 B
      43520: p2_s1    (9,  16, 16) f16  scale=1/64   4608 B
      48128: p2_pw1   (1,  32, 64) f16  scale=1/32   4096 B
      52224: p2_pw2   (1,  64, 32) f16  scale=1/32   4096 B
      56320: p3_s1    (9,  16, 16) f16  scale=1/64   4608 B
      60928: p3_pw1   (1,  32, 64) f16  scale=1/32   4096 B
      65024: p3_pw2   (1,  64, 32) f16  scale=1/32   4096 B
      69120: p3_ct    (4,  32, 16) f16  scale=1/32   4096 B
      73216: post_dw  (9,  16, 16) f16  scale=1/64   4608 B
      77824: post_pw1 (1,  16, 32) f16  scale=1/32   1024 B
      78848: post_pw2 (1,  32, 16) f16  scale=1/32   1024 B
      79872: post_ct  (4,  16,  8) f16  scale=1/32   1024 B  (oc 0..3 filter, 4..7 recurrent)
  [80896,  81920)   Pre-scaled FP16 biases (bias_i32 * layer_scale), 2 B each:
      80896: p1_dw_b   (16) scale=1/64    32 B
      80928: p1_pw1_b  (32) scale=1/32    64 B
      80992: p1_pw2_b  (16) scale=1/32    32 B
      81024: p1_ds_b   (32) scale=1/32    64 B
      81088: p2_s1_b   (16) scale=1/64    32 B
      81120: p2_pw1_b  (64) scale=1/32   128 B
      81248: p2_pw2_b  (32) scale=1/32    64 B
      81312: p3_s1_b   (16) scale=1/64    32 B
      81344: p3_pw1_b  (64) scale=1/32   128 B
      81472: p3_pw2_b  (32) scale=1/32    64 B
      81536: p3_ct_b   (16) scale=1/32    32 B
      81568: post_dw_b (16) scale=1/64    32 B
      81600: post_pw1_b(32) scale=1/32    64 B
      81664: post_pw2_b(16) scale=1/32    32 B
      81696: post_ct_b ( 8) scale=1/32    16 B  (0..3 filter, 4..7 recurrent)
  [98304, 131072)   Winograd F(2x2, 3x3) FP16 U4/256 tables in [u][v][k][oc] layout (8192 B each):
      98304:  p1_dw_wino   (4, 4, 16, 16) f16  U4/256  (Y4 = At M At^T == conv/64)
      106496: p2_s1_wino   (4, 4, 16, 16) f16  U4/256
      114688: p3_s1_wino   (4, 4, 16, 16) f16  U4/256
      122880: post_dw_wino (4, 4, 16, 16) f16  U4/256
"""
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

def expand_t18_vega_fast(raw: bytes) -> bytes:
    assert len(raw) >= 27392
    out = bytearray(131072)
    out[0:27392] = raw[:27392]
    for name, src, taps, oc, ic, dst, scale in WEIGHT_SPECS:
        w = np.frombuffer(raw, dtype=np.int8, count=taps * oc * ic, offset=src).reshape(taps, oc, ic)
        # Transpose to [tap][k][oc] and scale to float16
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
    for name, src, dst in WINO_SPECS:
        g = np.frombuffer(raw, dtype=np.int8, count=9 * 16 * 16, offset=src).reshape(3, 3, 16, 16).astype(np.float32)
        # U4[u, v, oc, ic] = sum_{i,j} G2[u,i] * g[i,j,oc,ic] * G2[v,j]
        U4 = np.einsum("ui,ijoc,vj->uvoc", G2, g, G2)
        # Transpose to [u, v, ic, oc] and scale by 1/256 -> Y4 = conv/64!
        Uf = (U4.transpose(0, 1, 3, 2) * (1.0 / 256.0)).astype(np.float16)
        assert np.all(np.isfinite(Uf))
        b = Uf.tobytes()
        assert len(b) == 8192 and dst + len(b) <= 131072
        out[dst:dst + len(b)] = b
    return bytes(out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = expand_t18_vega_fast(args.inp.read_bytes())
    args.out.write_bytes(data)
    print(f"Wrote {args.out} ({len(data)} bytes)")
