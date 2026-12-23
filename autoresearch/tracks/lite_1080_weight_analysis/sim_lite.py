#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exact numpy simulator of the FSR 4.1.2 Lite 1080p chain (pass0_post..pass3_post).

Integer semantics match the HLSL kernels bit-for-bit (dot4add_i8packed is an
exact int32 sum of 4 int8 products; float32 matmuls are exact here because all
partial sums stay well below 2^24).  Used for offline weight-analysis experiments
(real-frame activation statistics, pruning/refit search) before GPU validation.

Usage:
  python sim_lite.py --t18 <t18.bin> --u11 <u11_pre.bin> [--ref-dump <25MB u11 dump>] \
      [--out-dump <u11_out.bin>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

STRIDE_16 = (960 + 2) * 16
STRIDE_16H = (480 + 2) * 16
HALF_16 = STRIDE_16H * (270 + 2)
HALF_16 = HALF_16
OFF_S1 = STRIDE_16 * (540 + 2)
OFF_S2 = 2 * OFF_S1
OFF_S3 = OFF_S2 + HALF_16
SCRATCH_SIZE = 25027392
COMPARE_OFFSET = 16684928
COMPARE_SIZE = 8342464


def rq_even_s(v, s):
    v = np.asarray(v, dtype=np.int64)
    half_m1 = (1 << (s - 1)) - 1
    return (v + half_m1 + ((v >> s) & 1)) >> s


def rq_relu_even_s(v, s):
    v = np.asarray(v, dtype=np.int64)
    half_m1 = (1 << (s - 1)) - 1
    g = v + half_m1 + ((v >> s) & 1)
    return np.maximum(g >> s, 0)


def clamp_s8(x):
    return np.clip(x, -128, 127).astype(np.int8)


def mm(x_i8, w_i8):
    """Exact int32 matmul: x (N,K) int8 @ w (O,K).T int8 -> (N,O) int64."""
    a = x_i8.astype(np.float32)
    b = w_i8.astype(np.float32).T
    return np.rint(a @ b).astype(np.int64)


class T18:
    def __init__(self, data: bytes):
        self.d = data

    def i8(self, off, count):
        return np.frombuffer(self.d, dtype=np.int8, count=count, offset=off).copy()

    def i32(self, off, count):
        return np.frombuffer(self.d, dtype=np.int32, count=count, offset=off).astype(np.int64)

    def dw(self, off, taps, out_c, in_c):
        return self.i8(off, taps * out_c * in_c).reshape(taps, out_c, in_c)

    def mat(self, off, out_c, in_c):
        return self.i8(off, out_c * in_c).reshape(out_c, in_c)

    def ct(self, off, taps, out_c, in_c):
        return self.i8(off, taps * out_c * in_c).reshape(taps, out_c, in_c)


def zero_border(plane, h, w):
    plane[0, :, :] = 0
    plane[h + 1, :, :] = 0
    plane[:, 0, :] = 0
    plane[:, w + 1, :] = 0


def conv3x3(plane, w, bias, h, w_out):
    acc = np.zeros((h, w_out, 16), dtype=np.int64) + bias.reshape(1, 1, 16)
    for ky in range(3):
        for kx in range(3):
            tap = ky * 3 + kx
            sl = plane[ky:ky + h, kx:kx + w_out, :].reshape(-1, 16)
            acc += mm(sl, w[tap]).reshape(h, w_out, 16)
    return acc


def stage_pass1(buf: np.ndarray, t18_bytes: bytes, override: dict | None = None,
                return_acts: bool = False):
    """pass0_post + lite_pass1 + lite_pass1_post. Returns (buf, acts|None)."""
    T = T18(t18_bytes)
    s8 = buf.view(np.int8)

    def plane_at(off, h, w, c=16):
        return s8[off:off + (h + 2) * (w + 2) * c].reshape(h + 2, w + 2, c)

    p0 = plane_at(0, 540, 960)
    zero_border(p0, 540, 960)

    acc = conv3x3(p0, T.dw(1152, 9, 16, 16), T.i32(3456, 16), 540, 960)
    dw_out = clamp_s8(rq_even_s(acc, 7))

    pw1_w = T.mat(3584, 32, 16)
    pw1_b = T.i32(4096, 32)
    pw2_w = T.mat(4224, 16, 32)
    pw2_b = T.i32(4736, 16)
    if override and "pw1" in override:
        pw1_w = override["pw1"]
        pw1_b = override["pw1_b"]
        pw2_w = override["pw2"]
        pw2_b = override["pw2_b"]
    H = pw1_w.shape[0]
    pw1 = rq_relu_even_s(mm(dw_out.reshape(-1, 16), pw1_w).reshape(540, 960, H) + pw1_b, 9)
    pw1_out = clamp_s8(pw1)
    c = mm(pw1_out.reshape(-1, H), pw2_w).reshape(540, 960, 16) + pw2_b
    res = p0[1:541, 1:961, :]
    pw2_out = clamp_s8(rq_even_s((res.astype(np.int64) << 5) + c, 6))

    skip = plane_at(OFF_S1, 540, 960)
    skip[1:541, 1:961, :] = pw2_out

    ds_w = T.dw(4864, 4, 32, 16)
    ds_b = T.i32(6912, 32)
    if override and "ds" in override:
        ds_w = override["ds"]
    cols = []
    for ty in range(2):
        for tx in range(2):
            cols.append(pw2_out[ty::2, tx::2, :].reshape(480 * 270, 16))
    xds = np.concatenate(cols, axis=1)
    wds_full = np.concatenate([ds_w[t] for t in range(4)], axis=1)
    acc = mm(xds, wds_full).reshape(270, 480, 32) + ds_b
    ds_out = np.empty((270, 480, 32), dtype=np.int8)
    ds_out[..., :16] = clamp_s8(rq_even_s(acc[..., :16] << 1, 7))
    ds_out[..., 16:] = clamp_s8(rq_even_s(acc[..., 16:], 7))
    pl_s2 = plane_at(OFF_S2, 270, 480)
    pl_s3 = plane_at(OFF_S3, 270, 480)
    pl_s2[1:271, 1:481, :] = ds_out[..., :16]
    pl_s3[1:271, 1:481, :] = ds_out[..., 16:]
    zero_border(pl_s2, 270, 480)
    zero_border(pl_s3, 270, 480)
    acts = {"p1_pw1": pw1_out} if return_acts else None
    return buf, acts


def stage_pass2(buf: np.ndarray, t18_bytes: bytes, override: dict | None = None,
                return_acts: bool = False):
    """lite_pass2 + lite_pass2_post. Input planes: OFF_S2/OFF_S3; output: 0/HALF_16."""
    T = T18(t18_bytes)
    s8 = buf.view(np.int8)

    def plane_at(off, h, w, c=16):
        return s8[off:off + (h + 2) * (w + 2) * c].reshape(h + 2, w + 2, c)

    pl_s2 = plane_at(OFF_S2, 270, 480)
    pl_s3 = plane_at(OFF_S3, 270, 480)
    acc = conv3x3(pl_s2, T.dw(7040, 9, 16, 16), T.i32(9344, 16), 270, 480)
    feat_lo = clamp_s8(rq_even_s(acc, 8))
    center_lo = pl_s2[1:271, 1:481, :]
    center_hi = pl_s3[1:271, 1:481, :]
    feat = np.concatenate([feat_lo, center_hi], axis=2)

    pw1_w = T.mat(9472, 64, 32)
    pw1_b = T.i32(11520, 64)
    pw2_w = T.mat(11776, 32, 64)
    pw2_b = T.i32(13824, 32)
    if override and "pw1" in override:
        pw1_w = override["pw1"]
        pw1_b = override["pw1_b"]
        pw2_w = override["pw2"]
        pw2_b = override["pw2_b"]
    H = pw1_w.shape[0]
    p2_h = clamp_s8(rq_relu_even_s(mm(feat.reshape(-1, 32), pw1_w).reshape(270, 480, H) + pw1_b, 8))
    c2 = mm(p2_h.reshape(-1, H), pw2_w).reshape(270, 480, 32) + pw2_b
    res2 = np.concatenate([center_lo, center_hi], axis=2).astype(np.int64)
    out2 = np.empty((270, 480, 32), dtype=np.int8)
    out2[..., :16] = clamp_s8(rq_even_s((c2[..., :16] << 1) + (res2[..., :16] << 6), 7))
    out2[..., 16:] = clamp_s8(rq_even_s(c2[..., 16:] + (res2[..., 16:] << 6), 7))
    p2_lo = plane_at(0, 270, 480)
    p2_hi = plane_at(HALF_16, 270, 480)
    p2_lo[1:271, 1:481, :] = out2[..., :16]
    p2_hi[1:271, 1:481, :] = out2[..., 16:]
    zero_border(p2_lo, 270, 480)
    zero_border(p2_hi, 270, 480)
    acts = {"p2_pw1": p2_h} if return_acts else None
    return buf, acts


def stage_pass3(buf: np.ndarray, t18_bytes: bytes, override: dict | None = None,
                return_acts: bool = False):
    """lite_pass3 + lite_pass3_post. Input planes: 0/HALF_16; output: OFF_S2."""
    T = T18(t18_bytes)
    s8 = buf.view(np.int8)

    def plane_at(off, h, w, c=16):
        return s8[off:off + (h + 2) * (w + 2) * c].reshape(h + 2, w + 2, c)

    p2_lo = plane_at(0, 270, 480)
    p2_hi = plane_at(HALF_16, 270, 480)
    skip = plane_at(OFF_S1, 540, 960)
    acc = conv3x3(p2_lo, T.dw(13952, 9, 16, 16), T.i32(16256, 16), 270, 480)
    feat3_lo = clamp_s8(rq_even_s(acc, 8))
    c3_lo = p2_lo[1:271, 1:481, :]
    c3_hi = p2_hi[1:271, 1:481, :]
    feat3 = np.concatenate([feat3_lo, c3_hi], axis=2)

    pw1_w = T.mat(16384, 64, 32)
    pw1_b = T.i32(18432, 64)
    pw2_w = T.mat(18688, 32, 64)
    pw2_b = T.i32(20736, 32)
    if override and "pw1" in override:
        pw1_w = override["pw1"]
        pw1_b = override["pw1_b"]
        pw2_w = override["pw2"]
        pw2_b = override["pw2_b"]
    H = pw1_w.shape[0]
    p3_h = clamp_s8(rq_relu_even_s(mm(feat3.reshape(-1, 32), pw1_w).reshape(270, 480, H) + pw1_b, 7))
    c3 = mm(p3_h.reshape(-1, H), pw2_w).reshape(270, 480, 32) + pw2_b
    res3 = np.concatenate([c3_lo, c3_hi], axis=2).astype(np.int64)
    out3 = np.empty((270, 480, 32), dtype=np.int8)
    out3[..., :16] = clamp_s8(rq_even_s((res3[..., :16] << 6) + c3[..., :16], 6))
    out3[..., 16:] = clamp_s8(rq_even_s((res3[..., 16:] << 7) + c3[..., 16:], 6))

    ct_w = T.ct(20864, 4, 16, 32)
    ct_b = T.i32(22912, 16)
    if override and "ct" in override:
        ct_w = override["ct"]
    out_plane = plane_at(OFF_S2, 540, 960)
    for uy in range(2):
        for ux in range(2):
            tap = uy * 2 + ux
            cacc = mm(out3.reshape(-1, 32), ct_w[tap]).reshape(270, 480, 16) + ct_b
            sk = skip[1 + uy:541 + uy:2, 1 + ux:961 + ux:2, :].astype(np.int64)
            q = clamp_s8(rq_even_s((sk << 8) + cacc, 8))
            out_plane[1 + uy:541 + uy:2, 1 + ux:961 + ux:2, :] = q
    zero_border(out_plane, 540, 960)
    acts = {"p3_pw1": p3_h} if return_acts else None
    return buf, acts


def run_chain(t18_bytes: bytes, u11: np.ndarray, return_acts: bool = False):
    buf = u11.copy()
    buf, a1 = stage_pass1(buf, t18_bytes, return_acts=return_acts)
    buf, a2 = stage_pass2(buf, t18_bytes, return_acts=return_acts)
    buf, a3 = stage_pass3(buf, t18_bytes, return_acts=return_acts)
    acts = None
    if return_acts:
        acts = {}
        acts.update(a1)
        acts.update(a2)
        acts.update(a3)
    return buf, acts


def psnr_i8(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return 999.0 if rmse == 0 else float(20.0 * np.log10(255.0 / rmse))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t18", type=Path, required=True)
    ap.add_argument("--u11", type=Path, required=True)
    ap.add_argument("--ref-dump", type=Path)
    ap.add_argument("--out-dump", type=Path)
    args = ap.parse_args()
    t18 = args.t18.read_bytes()[:27392]
    u11 = np.frombuffer(args.u11.read_bytes()[:SCRATCH_SIZE], dtype=np.uint8).copy()
    out, _ = run_chain(t18, u11)
    region = out.view(np.int8)[COMPARE_OFFSET:COMPARE_OFFSET + COMPARE_SIZE]
    print("pass3 out: mean %.3f std %.3f min %d max %d" % (
        region.mean(), region.std(), region.min(), region.max()))
    if args.ref_dump:
        ref = np.frombuffer(args.ref_dump.read_bytes()[:SCRATCH_SIZE], dtype=np.uint8).view(np.int8)
        ref_region = ref[COMPARE_OFFSET:COMPARE_OFFSET + COMPARE_SIZE]
        diff = region.astype(np.int32) - ref_region.astype(np.int32)
        print("vs ref-dump: mismatch_bytes=%d max_abs=%d mae=%.6f" % (
            int(np.count_nonzero(diff)), int(np.abs(diff).max()), float(np.abs(diff).mean())))
    if args.out_dump:
        args.out_dump.write_bytes(out.tobytes())
        print("wrote dump")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
