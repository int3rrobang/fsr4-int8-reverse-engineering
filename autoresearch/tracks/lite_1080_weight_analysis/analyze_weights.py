#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Static analysis of the FSR 4.1.2 Lite 1080p t21_lite_std weight buffer.

Parses every tensor in the 27,392-byte InitializerBuffer (t18) and emits summary
statistics only (no raw weight bytes, no local paths):
  - exact zero fraction (scalars, zero uint32 dwords, zero uint4 16B blocks,
    all-zero output / input channels),
  - max magnitude and Winograd F(2x2,3x3) |G g G^T| max for depthwise 3x3,
  - SVD energy spectrum for every pointwise / downsample / CT2D matrix,
  - combined PW1->ReLU->PW2 hidden-channel importance (weights-only) and the
    Frobenius error of the linear pair when pruning the weakest hidden channels.

Usage: python analyze_weights.py --t18 <path-to-t18_lite_std.bin> [--out weight_analysis.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

T18_STD_SIZE = 27392
T18_STD_SHA = "4b9898da719dc2dca5dc45fd71dec5f80bdb9886a580fe3038af59efe637d55e"

# Winograd F(2x2,3x3) transform matrix G (4x3) for |G g G^T| magnitude check.
G_WINO = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _rows(mat: np.ndarray, row_bytes: int) -> np.ndarray:
    """mat is (n_rows, row_bytes) int8 -> keep as-is."""
    assert mat.shape[1] == row_bytes
    return mat


def parse_t18(data: bytes) -> dict[str, dict]:
    """Slice t18 into named int8/fp16 tensors with (out, in) row-major shapes."""
    t: dict[str, dict] = {}

    def i8(off: int, out_c: int, in_c: int, rows_per_tap: int | None = None, taps: int = 1):
        """int8 tensor at byte off. Layout [tap][oc][ic] when taps>1 else [oc][ic]."""
        n = taps * out_c * in_c
        arr = np.frombuffer(data, dtype=np.int8, count=n, offset=off).reshape(taps, out_c, in_c)
        return arr

    # PRE stem (fp16, 4 spatial quadrants x 16 out x 8 in; bias fp32 at 1024)
    pre = np.zeros((4, 16, 8), dtype=np.float64)
    for q in range(4):
        x, y = q & 1, q >> 1
        for f in range(16):
            o = 32 * f + 512 * y + 16 * x
            pre[q, f, :] = np.frombuffer(data, dtype=np.float16, count=8, offset=o).astype(np.float64)
    t["pre_stem"] = {"kind": "pre_stem", "taps": 4, "out": 16, "in": 8, "w": pre, "dtype": "fp16",
                     "offset": 0, "size": 1024,
                     "bias": np.frombuffer(data, dtype=np.float32, count=16, offset=1024).astype(np.float64)}

    # pass1
    t["p1_dw"] = {"kind": "dw3x3", "taps": 9, "out": 16, "in": 16, "offset": 1152, "size": 2304,
                  "w": i8(1152, 16, 16, taps=9), "dtype": "int8",
                  "bias": np.frombuffer(data, dtype=np.int32, count=16, offset=3456).astype(np.float64)}
    t["p1_pw1"] = {"kind": "pw", "taps": 1, "out": 32, "in": 16, "offset": 3584, "size": 512,
                   "w": i8(3584, 32, 16), "dtype": "int8",
                   "bias": np.frombuffer(data, dtype=np.int32, count=32, offset=4096).astype(np.float64)}
    t["p1_pw2"] = {"kind": "pw", "taps": 1, "out": 16, "in": 32, "offset": 4224, "size": 512,
                   "w": i8(4224, 16, 32), "dtype": "int8",
                   "bias": np.frombuffer(data, dtype=np.int32, count=16, offset=4736).astype(np.float64)}
    t["p1_ds"] = {"kind": "ds", "taps": 4, "out": 32, "in": 16, "offset": 4864, "size": 2048,
                  "w": i8(4864, 32, 16, taps=4), "dtype": "int8",
                  "bias": np.frombuffer(data, dtype=np.int32, count=32, offset=6912).astype(np.float64)}

    # pass2
    t["p2_s1"] = {"kind": "dw3x3", "taps": 9, "out": 16, "in": 16, "offset": 7040, "size": 2304,
                  "w": i8(7040, 16, 16, taps=9), "dtype": "int8",
                  "bias": np.frombuffer(data, dtype=np.int32, count=16, offset=9344).astype(np.float64)}
    t["p2_pw1"] = {"kind": "pw", "taps": 1, "out": 64, "in": 32, "offset": 9472, "size": 2048,
                   "w": i8(9472, 64, 32), "dtype": "int8",
                   "bias": np.frombuffer(data, dtype=np.int32, count=64, offset=11520).astype(np.float64)}
    t["p2_pw2"] = {"kind": "pw", "taps": 1, "out": 32, "in": 64, "offset": 11776, "size": 2048,
                   "w": i8(11776, 32, 64), "dtype": "int8",
                   "bias": np.frombuffer(data, dtype=np.int32, count=32, offset=13824).astype(np.float64)}

    # pass3
    t["p3_s1"] = {"kind": "dw3x3", "taps": 9, "out": 16, "in": 16, "offset": 13952, "size": 2304,
                  "w": i8(13952, 16, 16, taps=9), "dtype": "int8",
                  "bias": np.frombuffer(data, dtype=np.int32, count=16, offset=16256).astype(np.float64)}
    t["p3_pw1"] = {"kind": "pw", "taps": 1, "out": 64, "in": 32, "offset": 16384, "size": 2048,
                   "w": i8(16384, 64, 32), "dtype": "int8",
                   "bias": np.frombuffer(data, dtype=np.int32, count=64, offset=18432).astype(np.float64)}
    t["p3_pw2"] = {"kind": "pw", "taps": 1, "out": 32, "in": 64, "offset": 18688, "size": 2048,
                   "w": i8(18688, 32, 64), "dtype": "int8",
                   "bias": np.frombuffer(data, dtype=np.int32, count=32, offset=20736).astype(np.float64)}
    t["p3_ct2d"] = {"kind": "ct2d", "taps": 4, "out": 16, "in": 32, "offset": 20864, "size": 2048,
                    "w": i8(20864, 16, 32, taps=4), "dtype": "int8",
                    "bias": np.frombuffer(data, dtype=np.int32, count=16, offset=22912).astype(np.float64)}

    # post
    t["post_dw"] = {"kind": "dw3x3", "taps": 9, "out": 16, "in": 16, "offset": 23040, "size": 2304,
                    "w": i8(23040, 16, 16, taps=9), "dtype": "int8",
                    "bias": np.frombuffer(data, dtype=np.int32, count=16, offset=25344).astype(np.float64)}
    t["post_pw1"] = {"kind": "pw", "taps": 1, "out": 32, "in": 16, "offset": 25472, "size": 512,
                     "w": i8(25472, 32, 16), "dtype": "int8",
                     "bias": np.frombuffer(data, dtype=np.int32, count=32, offset=25984).astype(np.float64)}
    t["post_pw2"] = {"kind": "pw", "taps": 1, "out": 16, "in": 32, "offset": 26112, "size": 512,
                     "w": i8(26112, 16, 32), "dtype": "int8",
                     "bias": np.frombuffer(data, dtype=np.int32, count=16, offset=26624).astype(np.float64)}
    # post CT2D: 4 subpixels x 8 outputs (4 filter + 4 recurrent) x 16 inputs
    post_ct = np.frombuffer(data, dtype=np.int8, count=4 * 8 * 16, offset=26752).reshape(4, 8, 16)
    t["post_ct2d"] = {"kind": "ct2d", "taps": 4, "out": 8, "in": 16, "offset": 26752, "size": 512,
                      "w": post_ct, "dtype": "int8",
                      "bias": np.frombuffer(data, dtype=np.int32, count=8, offset=27264).astype(np.float64)}
    return t


def zero_stats_i8(arr: np.ndarray) -> dict:
    """arr shape (..., out, in) int8."""
    flat = arr.reshape(-1)
    n = flat.size
    zero_scalars = int(np.count_nonzero(flat == 0))
    dwords = arr.reshape(-1, 4).view(np.uint32)
    zero_dwords = int(np.count_nonzero(dwords == 0))
    blocks = arr.reshape(-1, 16).view(np.uint8)
    zero_blocks = int(np.count_nonzero(np.all(blocks == 0, axis=1)))
    mat = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
    # per-row (output channel) and per-column (input channel) all-zero counts
    row_all_zero = int(np.count_nonzero(np.all(mat == 0, axis=-1)))
    col_all_zero = int(np.count_nonzero(np.all(mat == 0, axis=-2)))
    # rows/cols with <=1 nonzero
    row_le1 = int(np.count_nonzero(np.count_nonzero(mat, axis=-1) <= 1))
    col_le1 = int(np.count_nonzero(np.count_nonzero(mat, axis=-2) <= 1))
    absv = np.abs(flat.astype(np.int32))
    return {
        "elements": int(n),
        "scalar_zero_frac": zero_scalars / n,
        "dword_zero_frac": zero_dwords / dwords.size,
        "uint4_zero_frac": zero_blocks / blocks.shape[0],
        "zero_dwords": zero_dwords, "dwords": int(dwords.size),
        "zero_uint4": zero_blocks, "uint4_blocks": int(blocks.shape[0]),
        "out_ch_all_zero": row_all_zero, "out_ch_le1": row_le1, "out_channels": int(mat.shape[-2]),
        "in_ch_all_zero": col_all_zero, "in_ch_le1": col_le1, "in_channels": int(mat.shape[-1]),
        "max_abs": int(absv.max()),
        "mean_abs": float(absv.mean()),
        "std": float(flat.astype(np.float64).std()),
        "nonzero_range": [int(flat.min()), int(flat.max())],
    }


def winograd_stats(w: np.ndarray) -> dict:
    """w: (9, out, in) int8 -> Winograd F(2x2,3x3) transformed magnitude stats."""
    g = w.reshape(9, w.shape[1] * w.shape[2]).astype(np.float64)  # (9, N)
    g3 = g.reshape(3, 3, -1)
    u = np.einsum("ai,ijc,bj->abc", G_WINO, g3, G_WINO)  # (4,4,N)
    mag = np.abs(u)
    return {
        "winograd_max_abs": float(mag.max()),
        "winograd_p99_abs": float(np.percentile(mag, 99)),
        "winograd_mean_abs": float(mag.mean()),
        "raw_filter_max_abs": float(np.abs(g).max()),
        "transform_gain_max": float(mag.max() / max(np.abs(g).max(), 1e-9)),
        "filter_norm_max": float(np.linalg.norm(g, axis=0).max()),
    }


def svd_stats(mat: np.ndarray, ranks_frac: tuple[float, ...] = (0.5, 0.625, 0.75, 0.25, 0.125)) -> dict:
    """mat: (out, in) float64."""
    m = np.asarray(mat, dtype=np.float64)
    out_c, in_c = m.shape
    s = np.linalg.svd(m, compute_uv=False)
    e = s ** 2
    total = float(e.sum())
    k_max = min(out_c, in_c)
    out = {
        "shape": [int(out_c), int(in_c)],
        "rank_max": int(k_max),
        "frobenius": float(np.linalg.norm(m)),
        "singular_values": [round(float(x), 4) for x in s],
        "top1_energy_frac": float(e[0] / total) if total > 0 else 0.0,
        "rank_for_99pct": int(np.searchsorted(np.cumsum(e) / total, 0.99) + 1) if total > 0 else 0,
        "rank_for_99_9pct": int(np.searchsorted(np.cumsum(e) / total, 0.999) + 1) if total > 0 else 0,
        "rank_for_99_99pct": int(np.searchsorted(np.cumsum(e) / total, 0.9999) + 1) if total > 0 else 0,
        "energy_at_rank": {},
    }
    cum = np.cumsum(e) / total if total > 0 else np.zeros_like(e)
    for frac in ranks_frac:
        k = max(1, min(k_max, int(math.ceil(frac * k_max))))
        out["energy_at_rank"][f"{k} ({frac*100:.1f}% rank)"] = float(cum[k - 1])
    return out


def hidden_channel_stats(pw1: np.ndarray, pw2: np.ndarray) -> dict:
    """pw1: (H, in) int8 rows; pw2: (out, H) int8 cols. Importance = ||w1[h]|| * ||w2[:,h]||."""
    w1 = pw1.astype(np.float64)
    w2 = pw2.astype(np.float64)
    h = w1.shape[0]
    assert w2.shape[1] == h
    row_norm = np.linalg.norm(w1, axis=1)
    col_norm = np.linalg.norm(w2, axis=0)
    importance = row_norm * col_norm
    order = np.argsort(-importance)  # strongest first
    linear = w2 @ w1  # (out, in) effective linear map
    lin_fro = float(np.linalg.norm(linear))
    lin_s = np.linalg.svd(linear, compute_uv=False)
    lin_e = lin_s ** 2
    lin_total = float(lin_e.sum())
    out = {
        "hidden": int(h),
        "importance": [round(float(x), 2) for x in importance],
        "importance_sorted": [round(float(x), 2) for x in importance[order]],
        "importance_share_top": {},
        "linear_map_rank_max": int(min(linear.shape)),
        "linear_map_singular_values": [round(float(x), 3) for x in lin_s],
        "linear_map_energy_top": {},
        "prune_linear_error": {},
    }
    for k in (h, 48, 40, 32, 24, 20, 16, 12, 8):
        if k > h:
            continue
        keep = order[:k]
        out["importance_share_top"][str(k)] = float(importance[keep].sum() / importance.sum())
        removed = np.setdiff1d(np.arange(h), keep)
        # Frobenius error of the effective linear map when removed channels are zeroed
        approx = w2[:, keep] @ w1[keep, :]
        err = float(np.linalg.norm(linear - approx))
        out["prune_linear_error"][str(k)] = {
            "rel_fro_error": err / max(lin_fro, 1e-9),
            "kept_importance_frac": float(importance[keep].sum() / importance.sum()),
            "kept_row_norm_min": float(row_norm[keep].min()),
            "kept_col_norm_min": float(col_norm[keep].min()),
            "dropped_max_importance": float(importance[removed].max()) if removed.size else 0.0,
            "kept_indices": [int(x) for x in keep],
        }
        if k <= lin_e.size:
            out["linear_map_energy_top"][str(k)] = float(lin_e[:k].sum() / max(lin_total, 1e-9))
    # count dead/near-zero channels
    out["channels_importance_lt_1pct_max"] = int(np.count_nonzero(importance < 0.01 * importance.max()))
    out["channels_importance_lt_5pct_max"] = int(np.count_nonzero(importance < 0.05 * importance.max()))
    out["channels_importance_lt_10pct_max"] = int(np.count_nonzero(importance < 0.10 * importance.max()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t18", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "weight_analysis.json")
    args = ap.parse_args()

    raw = args.t18.read_bytes()
    data = raw[:T18_STD_SIZE]
    sha = hashlib.sha256(data).hexdigest()
    tensors = parse_t18(data)

    report: dict = {
        "schema": "lite_1080_weight_analysis_v1",
        "t18_size": len(data),
        "t18_sha256": sha,
        "t18_sha_matches_manifest": sha == T18_STD_SHA,
        "tensors": {},
        "hidden_pairs": {},
    }

    for name, info in tensors.items():
        entry: dict = {
            "kind": info["kind"], "dtype": info["dtype"], "taps": info["taps"],
            "shape": [int(info["taps"]), int(info["out"]), int(info["in"])],
            "offset": info["offset"], "size": info["size"],
        }
        w = info["w"]
        if info["dtype"] == "int8":
            entry.update(zero_stats_i8(w))
        else:
            f = w.reshape(-1).astype(np.float64)
            entry.update({
                "elements": int(f.size),
                "scalar_zero_frac": float(np.count_nonzero(f == 0) / f.size),
                "max_abs": float(np.abs(f).max()),
                "mean_abs": float(np.abs(f).mean()),
                "std": float(f.std()),
                "nonzero_range": [float(f.min()), float(f.max())],
            })
        bias = info["bias"]
        entry["bias"] = {
            "count": int(bias.size),
            "zero_count": int(np.count_nonzero(bias == 0)),
            "max_abs": float(np.abs(bias).max()),
            "min": float(bias.min()), "max": float(bias.max()),
        }
        if info["kind"] == "dw3x3":
            entry["winograd"] = winograd_stats(w)
        if info["kind"] in ("pw", "ds", "ct2d"):
            # per-tap SVD (for taps>1 also aggregate the stacked matrix)
            per_tap = []
            for tap in range(w.shape[0]):
                per_tap.append(svd_stats(w[tap]))
            entry["svd_per_tap"] = per_tap
            if w.shape[0] > 1:
                stacked = w.reshape(w.shape[0] * w.shape[1], w.shape[2])
                entry["svd_stacked"] = svd_stats(stacked)
                if info["kind"] == "ds":
                    # downsample is one matrix (out=32, in=taps*16=64) in the shader:
                    # rows are out channels, columns are (tap, ic) -> build (out, taps*in)
                    m = w.transpose(1, 0, 2).reshape(w.shape[1], w.shape[0] * w.shape[2])
                    entry["svd_full_ds"] = svd_stats(m)
            else:
                entry["svd"] = per_tap[0]
        report["tensors"][name] = entry

    # combined PW1 -> ReLU -> PW2 hidden-channel analysis
    pairs = [
        ("pass1", tensors["p1_pw1"]["w"][0], tensors["p1_pw2"]["w"][0]),
        ("pass2", tensors["p2_pw1"]["w"][0], tensors["p2_pw2"]["w"][0]),
        ("pass3", tensors["p3_pw1"]["w"][0], tensors["p3_pw2"]["w"][0]),
        ("post", tensors["post_pw1"]["w"][0], tensors["post_pw2"]["w"][0]),
    ]
    for label, w1, w2 in pairs:
        report["hidden_pairs"][label] = hidden_channel_stats(w1, w2)

    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")

    # concise stdout summary
    print(f"t18 sha ok: {report['t18_sha_matches_manifest']} ({sha[:16]})")
    print(f"{'tensor':12s} {'shape':16s} {'zero%':>7s} {'u32z%':>7s} {'u4z%':>7s} {'max|w|':>7s} {'row0':>5s} {'col0':>5s}")
    for name, e in report["tensors"].items():
        print(f"{name:12s} {str(e['shape']):16s} {100*e['scalar_zero_frac']:7.2f} "
              f"{100*e.get('dword_zero_frac',0):7.2f} {100*e.get('uint4_zero_frac',0):7.2f} "
              f"{e['max_abs']:7.1f} {e.get('out_ch_all_zero','-'):>5} {e.get('in_ch_all_zero','-'):>5}")
    print("\nWinograd F(2x2,3x3) max |G g G^T|:")
    for name, e in report["tensors"].items():
        if "winograd" in e:
            w = e["winograd"]
            print(f"  {name:10s} raw_max={w['raw_filter_max_abs']:6.1f} wino_max={w['winograd_max_abs']:8.2f} "
                  f"p99={w['winograd_p99_abs']:7.2f} gain={w['transform_gain_max']:.3f}")
    print("\nSVD energy at rank fractions:")
    for name, e in report["tensors"].items():
        if "svd" in e:
            s = e["svd"]
            print(f"  {name:10s} {s['shape']} " + " ".join(f"{k}:{v:.4f}" for k, v in s["energy_at_rank"].items()))
        elif "svd_full_ds" in e:
            s = e["svd_full_ds"]
            print(f"  {name:10s} full{s['shape']} " + " ".join(f"{k}:{v:.4f}" for k, v in s["energy_at_rank"].items()))
    print("\nHidden-channel pruning (weights-only importance = ||w1[h]||*||w2[:,h]||):")
    for label, hp in report["hidden_pairs"].items():
        print(f"  {label}: hidden={hp['hidden']} near-zero(<1%max)={hp['channels_importance_lt_1pct_max']} "
              f"<5%={hp['channels_importance_lt_5pct_max']} <10%={hp['channels_importance_lt_10pct_max']}")
        for k, pe in hp["prune_linear_error"].items():
            print(f"    keep {k:>2s}: imp_frac={pe['kept_importance_frac']:.4f} linear_rel_fro_err={pe['rel_fro_error']:.4f}")
    print(f"\nwrote {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
