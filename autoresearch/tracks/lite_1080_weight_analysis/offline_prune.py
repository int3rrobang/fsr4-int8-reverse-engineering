#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline (numpy, bit-exact) hidden-channel pruning / refit search.

Runs the exact Lite 1080p chain on the real and synth_seed42 fixtures, extracts
the PW1 ReLU activations, and evaluates pruning strategies per pass:

  wdrop   : rank by ||w_pw1[h]|| * ||w_pw2[:,h]||, drop lowest, weights as-is
  adrop   : rank by ||w_pw2[:,h]|| * rms(act[h]) on the real frame, drop lowest
  rdrop   : robust rank max(imp_real/max_real, imp_synth/max_synth), drop lowest
  rrefit  : rdrop subset + least-squares refit of PW2 (and bias) on real+synth
            activations, quantized to int8

Outputs a JSON summary (PSNR on real + synth_seed42) to --out.

Usage:
  python offline_prune.py --t18 <base t18> --fixtures-dir <dir> [--passes p1 p2 p3]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sim_lite as S

HERE = Path(__file__).resolve().parent

PASS_SPEC = {
    "p1": {
        "pw1_off": 3584, "pw1_rows": 32, "pw1_row_bytes": 16, "pw1_bias_off": 4096,
        "pw2_off": 4224, "pw2_rows": 16, "pw2_row_bytes": 32, "pw2_bias_off": 4736,
        "act": "p1_pw1",
    },
    "p2": {
        "pw1_off": 9472, "pw1_rows": 64, "pw1_row_bytes": 32, "pw1_bias_off": 11520,
        "pw2_off": 11776, "pw2_rows": 32, "pw2_row_bytes": 64, "pw2_bias_off": 13824,
        "act": "p2_pw1",
    },
    "p3": {
        "pw1_off": 16384, "pw1_rows": 64, "pw1_row_bytes": 32, "pw1_bias_off": 18432,
        "pw2_off": 18688, "pw2_rows": 32, "pw2_row_bytes": 64, "pw2_bias_off": 20736,
        "act": "p3_pw1",
    },
}


def load_weights(t18: bytes, key: str):
    sp = PASS_SPEC[key]
    w1 = np.frombuffer(t18, dtype=np.int8, count=sp["pw1_rows"] * sp["pw1_row_bytes"],
                       offset=sp["pw1_off"]).reshape(sp["pw1_rows"], sp["pw1_row_bytes"]).astype(np.int64)
    b1 = np.frombuffer(t18, dtype=np.int32, count=sp["pw1_rows"], offset=sp["pw1_bias_off"]).astype(np.int64)
    w2 = np.frombuffer(t18, dtype=np.int8, count=sp["pw2_rows"] * sp["pw2_row_bytes"],
                       offset=sp["pw2_off"]).reshape(sp["pw2_rows"], sp["pw2_row_bytes"]).astype(np.int64)
    b2 = np.frombuffer(t18, dtype=np.int32, count=sp["pw2_rows"], offset=sp["pw2_bias_off"]).astype(np.int64)
    return w1, b1, w2, b2


def make_override(w1, b1, w2, b2, keep_idx, refit_acts=None):
    """Build override dict with compacted kept channels (optional LS refit of PW2)."""
    w1k = w1[keep_idx].astype(np.int8)
    b1k = b1[keep_idx].astype(np.int32)
    w2k = w2[:, keep_idx].astype(np.float64)  # (out, keep)
    b2k = b2.astype(np.float64)
    if refit_acts is not None:
        # fit c = a_S @ w2'^T + b2' against teacher c = a_all @ w2^T + b2
        Xs, Ys = [], []
        for a in refit_acts:
            a_flat = a.reshape(-1, w1.shape[0])
            step = max(1, a_flat.shape[0] // 20000)
            a_sub = a_flat[::step].astype(np.float64)
            Xs.append(np.concatenate([a_sub[:, keep_idx], np.ones((a_sub.shape[0], 1))], axis=1))
            Ys.append(a_sub @ w2.astype(np.float64).T + b2.reshape(1, -1))
        X = np.concatenate(Xs, axis=0)
        Y = np.concatenate(Ys, axis=0)
        lam = 1e-3 * np.trace(X.T @ X) / X.shape[1]
        theta = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
        w2k = np.rint(theta[:-1, :].T)
        b2k = np.rint(theta[-1, :])
    w2k = np.clip(w2k, -128, 127).astype(np.int8)
    return {"pw1": w1k, "pw1_b": b1k, "pw2": w2k, "pw2_b": b2k.astype(np.int64)}


def region(buf):
    return buf.view(np.int8)[S.COMPARE_OFFSET:S.COMPARE_OFFSET + S.COMPARE_SIZE]


def eval_override(state, t18, key, ov):
    if key == "p3":
        buf = state["s2"].copy()
        buf, _ = S.stage_pass3(buf, t18, override=ov)
        return buf
    if key == "p2":
        buf = state["s1"].copy()
        buf, _ = S.stage_pass2(buf, t18, override=ov)
        buf, _ = S.stage_pass3(buf, t18)
        return buf
    buf, _ = S.stage_pass1(state["raw"].copy(), t18, override=ov)
    buf, _ = S.stage_pass2(buf, t18)
    buf, _ = S.stage_pass3(buf, t18)
    return buf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t18", type=Path, required=True)
    ap.add_argument("--fixtures-dir", type=Path, required=True)
    ap.add_argument("--passes", nargs="+", default=["p3", "p2", "p1"])
    ap.add_argument("--h", nargs="+", type=int, default=None)
    ap.add_argument("--strategies", nargs="+", default=["wdrop", "adrop", "rdrop", "rrefit"])
    ap.add_argument("--combine", nargs="*", default=None,
                    help="list of 'H1,H2,H3' combined rdrop configs to evaluate")
    ap.add_argument("--out", type=Path, default=HERE / "offline_prune.json")
    args = ap.parse_args()

    t18 = args.t18.read_bytes()[:27392]
    fx = args.fixtures_dir
    u11 = {
        "real": np.frombuffer((fx / "u11_real_pre.bin").read_bytes()[:S.SCRATCH_SIZE], dtype=np.uint8).copy(),
        "synth": np.frombuffer((fx / "u11_synth_seed42.bin").read_bytes()[:S.SCRATCH_SIZE], dtype=np.uint8).copy(),
    }
    states, acts = {}, {}
    for name, u in u11.items():
        b1, a1 = S.stage_pass1(u.copy(), t18, return_acts=True)
        b2, a2 = S.stage_pass2(b1.copy(), t18, return_acts=True)
        b3, a3 = S.stage_pass3(b2.copy(), t18, return_acts=True)
        states[name] = {"raw": u.copy(), "s1": b1, "s2": b2, "base": region(b3).copy()}
        acts[name] = {**a1, **a2, **a3}

    # precompute rdrop keep sets for all passes (used by --combine)
    def rdrop_keep(key, H):
        sp = PASS_SPEC[key]
        w1, b1, w2, b2 = load_weights(t18, key)
        h0 = sp["pw1_rows"]
        if H >= h0:
            return None
        w2n = np.linalg.norm(w2.astype(np.float64), axis=0)
        imp_r = w2n * np.sqrt((acts["real"][sp["act"]].reshape(-1, h0).astype(np.float64) ** 2).mean(0))
        imp_s = w2n * np.sqrt((acts["synth"][sp["act"]].reshape(-1, h0).astype(np.float64) ** 2).mean(0))
        r_imp = np.maximum(imp_r / imp_r.max(), imp_s / imp_s.max())
        return np.argsort(-r_imp)[:H]

    results = []
    if args.combine:
        for cfg in args.combine:
            h1, h2, h3 = (int(x) for x in cfg.split(","))
            ovs = {}
            for key, H in (("p1", h1), ("p2", h2), ("p3", h3)):
                if H < PASS_SPEC[key]["pw1_rows"]:
                    w1, b1, w2, b2 = load_weights(t18, key)
                    ovs[key] = make_override(w1, b1, w2, b2, rdrop_keep(key, H))
            entry = {"combine": [h1, h2, h3], "fixtures": {}}
            for name in ("real", "synth"):
                buf = states[name]["raw"].copy()
                if "p1" in ovs:
                    buf, _ = S.stage_pass1(buf, t18, override=ovs["p1"])
                else:
                    buf, _ = S.stage_pass1(buf, t18)
                if "p2" in ovs:
                    buf, _ = S.stage_pass2(buf, t18, override=ovs["p2"])
                else:
                    buf, _ = S.stage_pass2(buf, t18)
                if "p3" in ovs:
                    buf, _ = S.stage_pass3(buf, t18, override=ovs["p3"])
                else:
                    buf, _ = S.stage_pass3(buf, t18)
                entry["fixtures"][name] = S.psnr_i8(region(buf), states[name]["base"])
            results.append(entry)
            print(json.dumps(entry), flush=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
        return 0

    default_h = {"p1": [28, 24, 20, 16], "p2": [60, 56, 52, 48, 44, 40, 32], "p3": [60, 56, 52, 48, 44, 40, 32]}
    for key in args.passes:
        sp = PASS_SPEC[key]
        w1, b1, w2, b2 = load_weights(t18, key)
        h_orig = sp["pw1_rows"]
        a_real = acts["real"][sp["act"]].reshape(-1, h_orig).astype(np.float64)
        a_synth = acts["synth"][sp["act"]].reshape(-1, h_orig).astype(np.float64)
        w2n = np.linalg.norm(w2.astype(np.float64), axis=0)
        w_imp = np.linalg.norm(w1.astype(np.float64), axis=1) * w2n
        rms_r = np.sqrt((a_real ** 2).mean(axis=0))
        rms_s = np.sqrt((a_synth ** 2).mean(axis=0))
        imp_r = w2n * rms_r
        imp_s = w2n * rms_s
        r_imp = np.maximum(imp_r / imp_r.max(), imp_s / imp_s.max())
        hs = args.h if args.h else default_h[key]
        for H in hs:
            if H > h_orig or H % 4 != 0:
                continue
            for strat in args.strategies:
                if strat == "wdrop":
                    keep = np.argsort(-w_imp)[:H]
                    ov = make_override(w1, b1, w2, b2, keep)
                elif strat == "adrop":
                    keep = np.argsort(-imp_r)[:H]
                    ov = make_override(w1, b1, w2, b2, keep)
                elif strat == "rdrop":
                    keep = np.argsort(-r_imp)[:H]
                    ov = make_override(w1, b1, w2, b2, keep)
                elif strat == "rrefit":
                    keep = np.argsort(-r_imp)[:H]
                    ov = make_override(w1, b1, w2, b2, keep,
                                       refit_acts=[acts["real"][sp["act"]], acts["synth"][sp["act"]]])
                else:
                    raise ValueError(strat)
                entry = {"pass": key, "H": H, "strategy": strat, "fixtures": {}}
                for name in ("real", "synth"):
                    buf = eval_override(states[name], t18, key, ov)
                    entry["fixtures"][name] = S.psnr_i8(region(buf), states[name]["base"])
                results.append(entry)
                print(json.dumps(entry), flush=True)

    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
