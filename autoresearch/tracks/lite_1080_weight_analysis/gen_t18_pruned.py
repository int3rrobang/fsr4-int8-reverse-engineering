#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate a hidden-channel-pruned t21_lite_std (t18) fixture for Lite 1080p.

For each of pass1 / pass2 / pass3 the PW1 (in->H) + ReLU + PW2 (H->out) block is
pruned to the strongest `keep` hidden channels ranked by the weights-only outer
product norm ||w_pw1[h]||_2 * ||w_pw2[:,h]||_2.  Kept rows of PW1 (and its bias)
are compacted to the front of the tensor region, and PW2 rows keep only the
corresponding `keep` columns, so the pruned shaders (LITE_HIDDEN=keep) read a
contiguous prefix.  All other tensors are copied byte-for-byte.

No raw weights are written to stdout or to any file other than the fixture .bin
(which must live outside the repository, in the local fixtures directory).

Usage:
  python gen_t18_pruned.py --t18 <t18_lite_std.bin> --out <pruned.bin> \
      --keep-p1 24 --keep-p2 48 --keep-p3 48
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

T18_STD_SIZE = 27392
PAD_SIZE = 131072

PASSES = {
    "p1": {
        "pw1_off": 3584, "pw1_rows": 32, "pw1_row_bytes": 16, "pw1_bias_off": 4096,
        "pw2_off": 4224, "pw2_rows": 16, "pw2_row_bytes": 32,
    },
    "p2": {
        "pw1_off": 9472, "pw1_rows": 64, "pw1_row_bytes": 32, "pw1_bias_off": 11520,
        "pw2_off": 11776, "pw2_rows": 32, "pw2_row_bytes": 64,
    },
    "p3": {
        "pw1_off": 16384, "pw1_rows": 64, "pw1_row_bytes": 32, "pw1_bias_off": 18432,
        "pw2_off": 18688, "pw2_rows": 32, "pw2_row_bytes": 64,
    },
}


def rank_hidden(data: bytes, spec: dict, strategy: str = "wdrop", acts: dict | None = None) -> tuple[np.ndarray, dict]:
    """Return hidden-channel order (strongest first).

    strategy 'wdrop': ||w_pw1[h]|| * ||w_pw2[:,h]||
    strategy 'rdrop': robust rank max(imp_real/max, imp_synth/max) where
        imp_fixture[h] = ||w_pw2[:,h]|| * rms(activation[h]) on that fixture.
    """
    w1 = np.frombuffer(data, dtype=np.int8, count=spec["pw1_rows"] * spec["pw1_row_bytes"],
                       offset=spec["pw1_off"]).reshape(spec["pw1_rows"], spec["pw1_row_bytes"]).astype(np.float64)
    w2 = np.frombuffer(data, dtype=np.int8, count=spec["pw2_rows"] * spec["pw2_row_bytes"],
                       offset=spec["pw2_off"]).reshape(spec["pw2_rows"], spec["pw2_row_bytes"]).astype(np.float64)
    if strategy == "rdrop":
        assert acts is not None, "rdrop needs real+synth activation statistics"
        w2n = np.linalg.norm(w2, axis=0)
        imps = []
        for a in acts.values():
            rms = np.sqrt((a.reshape(-1, a.shape[-1]).astype(np.float64) ** 2).mean(axis=0))
            imp_f = w2n * rms
            imps.append(imp_f / imp_f.max())
        imp = np.maximum.reduce(imps)
    else:
        imp = np.linalg.norm(w1, axis=1) * np.linalg.norm(w2, axis=0)
    order = np.argsort(-imp)
    return order, {"importance": imp, "w1": w1, "w2": w2}


def prune_pass(buf: bytearray, data: bytes, spec: dict, keep: int, strategy: str = "wdrop",
               acts: dict | None = None) -> dict:
    rows = spec["pw1_rows"]
    assert 0 < keep <= rows and keep % 4 == 0, f"keep must be multiple of 4 in (0,{rows}]"
    if keep == rows:
        # no pruning: leave bytes untouched (original channel order is used by LITE_HIDDEN=rows)
        return {"hidden": rows, "keep": keep, "kept_indices": list(range(rows)),
                "kept_importance_frac": 1.0, "linear_rel_fro_error": 0.0}
    order, info = rank_hidden(data, spec, strategy=strategy, acts=acts)
    keep_idx = order[:keep]
    w1 = info["w1"]
    w2 = info["w2"]
    imp = info["importance"]
    linear = w2 @ w1
    approx = w2[:, keep_idx] @ w1[keep_idx, :]
    rel_err = float(np.linalg.norm(linear - approx) / max(np.linalg.norm(linear), 1e-9))

    # compact PW1 rows: new row h = old row keep[h]; trailing rows zeroed
    rb1 = spec["pw1_row_bytes"]
    pw1_bytes = np.zeros((rows, rb1), dtype=np.int8)
    pw1_bytes[:keep] = np.frombuffer(data, dtype=np.int8, count=rows * rb1, offset=spec["pw1_off"]) \
        .reshape(rows, rb1)[keep_idx]
    buf[spec["pw1_off"]:spec["pw1_off"] + rows * rb1] = pw1_bytes.tobytes()

    # compact PW1 bias (int32 rows): first keep = old bias[keep_idx]
    bias = np.frombuffer(data, dtype=np.int32, count=rows, offset=spec["pw1_bias_off"])
    new_bias = np.zeros(rows, dtype=np.int32)
    new_bias[:keep] = bias[keep_idx]
    buf[spec["pw1_bias_off"]:spec["pw1_bias_off"] + rows * 4] = new_bias.tobytes()

    # compact PW2 columns: each output row keeps first `keep` bytes = old row[keep_idx]
    rb2 = spec["pw2_row_bytes"]
    pw2 = np.frombuffer(data, dtype=np.int8, count=spec["pw2_rows"] * rb2,
                        offset=spec["pw2_off"]).reshape(spec["pw2_rows"], rb2)
    new_pw2 = np.zeros_like(pw2)
    new_pw2[:, :keep] = pw2[:, keep_idx]
    buf[spec["pw2_off"]:spec["pw2_off"] + spec["pw2_rows"] * rb2] = new_pw2.tobytes()

    return {
        "hidden": rows,
        "keep": keep,
        "kept_indices": [int(x) for x in keep_idx],
        "kept_importance_frac": float(imp[keep_idx].sum() / imp.sum()),
        "linear_rel_fro_error": rel_err,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t18", type=Path, required=True, help="base t18_lite_std.bin")
    ap.add_argument("--out", type=Path, required=True, help="output pruned fixture .bin")
    ap.add_argument("--keep-p1", type=int, default=32)
    ap.add_argument("--keep-p2", type=int, default=64)
    ap.add_argument("--keep-p3", type=int, default=64)
    ap.add_argument("--strategy", choices=("wdrop", "rdrop"), default="wdrop")
    ap.add_argument("--fixtures-dir", type=Path, default=None,
                    help="needed for --strategy rdrop (reads u11_real_pre.bin + u11_synth_seed42.bin)")
    args = ap.parse_args()

    raw = args.t18.read_bytes()
    if len(raw) < T18_STD_SIZE:
        raise SystemExit(f"t18 too small: {len(raw)} < {T18_STD_SIZE}")
    data = raw[:T18_STD_SIZE]
    buf = bytearray(data) + bytes(PAD_SIZE - T18_STD_SIZE)
    acts = None
    if args.strategy == "rdrop":
        if args.fixtures_dir is None:
            raise SystemExit("--strategy rdrop requires --fixtures-dir")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import sim_lite as S
        acts = {}
        for name, fn in (("real", "u11_real_pre.bin"), ("synth", "u11_synth_seed42.bin")):
            u11 = np.frombuffer((args.fixtures_dir / fn).read_bytes()[:S.SCRATCH_SIZE], dtype=np.uint8).copy()
            _, a = S.run_chain(data, u11, return_acts=True)
            acts[name] = {**a}
    report = {}
    act_key = {"p1": "p1_pw1", "p2": "p2_pw1", "p3": "p3_pw1"}
    for label, key, keep in (("pass1", "p1", args.keep_p1), ("pass2", "p2", args.keep_p2),
                             ("pass3", "p3", args.keep_p3)):
        sub_acts = {n: v[act_key[key]] for n, v in acts.items()} if acts is not None else None
        report[label] = prune_pass(buf, data, PASSES[key], keep, strategy=args.strategy, acts=sub_acts)

    args.out.write_bytes(bytes(buf))
    summary = {
        "schema": "lite_1080_t18_pruned_v1",
        "base_sha256": hashlib.sha256(data).hexdigest(),
        "out_sha256": hashlib.sha256(bytes(buf)).hexdigest(),
        "out_size": len(buf),
        "passes": report,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
