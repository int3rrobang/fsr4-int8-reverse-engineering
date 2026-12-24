#!/usr/bin/env python3
"""Generate the 131,072 B t18_vega_dup.bin fixture for the Vega 8 (gfx902)
Rapid Packed Math pass2/pass3a/pass3b kernels.

Layout (exact 131,072 B = stock kInitializerSize):
  [0,      27392)   original t21_lite_std / t21_lite_up verbatim (PRE stem + raw int8/int32),
                    still consumed by the stock pass1 / post kernels in the chain.
  [32768,  92160)   Direct FP16 weights, every weight stored as a duplicated
                    (w, w) f16x2 dword in [k][oc] order so v_pk_fma_f16 can
                    use the SGPR directly (no per-weight s_bfe extraction):
      32768: p2_s1    (9, 16, 16)  scale=1/256   9216 B  (stage-1 + >>8 requant folded in)
      41984: p2_pw1   (32, 64)     scale=1/256   8192 B  (ReLU requant folded in)
      50176: p2_pw2   (64, 32)     scale=1/32    8192 B
      58368: p3_s1    (9, 16, 16)  scale=1/256   9216 B  (LITE_UP=0 requant; UP=1 scales x0.5)
      67584: p3_pw1   (32, 64)     scale=1/128   8192 B
      75776: p3_pw2   (64, 32)     scale=1/32    8192 B
      83968: p3_ct    (4, 32, 16)  scale=1/32    8192 B  ([sub][k][oc])
  [92160,  93120)   Pre-scaled duplicated FP16 biases (bias_i32 * layer_scale), 4 B each:
      92160: p2_s1_b  (16) 64 B      92224: p2_pw1_b (64) 256 B
      92480: p2_pw2_b (32) 128 B     92608: p3_s1_b  (16) 64 B
      92672: p3_pw1_b (64) 256 B     92928: p3_pw2_b (32) 128 B
      93056: p3_ct_b  (16) 64 B
"""
import argparse
from pathlib import Path
import numpy as np

WEIGHT_SPECS = [
    # (name, src_off, taps, oc, ic, dst_off, scale)
    ("p2_s1",    7040,  9, 16, 16, 32768, 1.0 / 256.0),
    ("p2_pw1",   9472,  1, 64, 32, 41984, 1.0 / 256.0),
    ("p2_pw2",  11776,  1, 32, 64, 50176, 1.0 / 32.0),
    ("p3_s1",   13952,  9, 16, 16, 58368, 1.0 / 256.0),
    ("p3_pw1",  16384,  1, 64, 32, 67584, 1.0 / 128.0),
    ("p3_pw2",  18688,  1, 32, 64, 75776, 1.0 / 32.0),
    ("p3_ct",   20864,  4, 16, 32, 83968, 1.0 / 32.0),
]

BIAS_SPECS = [
    # (name, src_off, count, dst_off, scale)
    ("p2_s1_b",    9344, 16, 92160, 1.0 / 256.0),
    ("p2_pw1_b",  11520, 64, 92224, 1.0 / 256.0),
    ("p2_pw2_b",  13824, 32, 92480, 1.0 / 32.0),
    ("p3_s1_b",   16256, 16, 92608, 1.0 / 256.0),
    ("p3_pw1_b",  18432, 64, 92672, 1.0 / 128.0),
    ("p3_pw2_b",  20736, 32, 92928, 1.0 / 32.0),
    ("p3_ct_b",   22912, 16, 93056, 1.0 / 32.0),
]


def _dup_f16(values: np.ndarray) -> bytes:
    """Float32 values -> duplicated (w, w) f16x2 dwords."""
    f16 = values.astype(np.float16)
    assert np.all(np.isfinite(f16))
    bits = f16.view(np.uint16).astype(np.uint32)
    dup = (bits | (bits << 16)).astype(np.uint32)
    return dup.tobytes()


def expand_t18_vega_dup(raw: bytes) -> bytes:
    assert len(raw) >= 27392
    out = bytearray(131072)
    out[0:27392] = raw[:27392]
    for name, src, taps, oc, ic, dst, scale in WEIGHT_SPECS:
        w = np.frombuffer(raw, dtype=np.int8, count=taps * oc * ic, offset=src).reshape(taps, oc, ic)
        # [tap][k][oc] order, scaled to float16, duplicated to (w, w) dwords.
        wt = w.transpose(0, 2, 1).astype(np.float32) * scale
        b = _dup_f16(wt)
        assert dst + len(b) <= 92160, f"{name} overflow"
        out[dst:dst + len(b)] = b
    for name, src, count, dst, scale in BIAS_SPECS:
        bi = np.frombuffer(raw, dtype=np.int32, count=count, offset=src)
        b = _dup_f16(bi.astype(np.float32) * scale)
        assert dst + len(b) <= 131072, f"{name} overflow"
        out[dst:dst + len(b)] = b
    return bytes(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", dest="out", type=Path, required=True)
    args = ap.parse_args()
    data = expand_t18_vega_dup(args.inp.read_bytes())
    args.out.write_bytes(data)
    print(f"Wrote {args.out} ({len(data)} bytes)")
