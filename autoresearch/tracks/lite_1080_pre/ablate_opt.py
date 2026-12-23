#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage ablation of the current pre_rev_411_opt.hlsl (single-leg, stable power)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TRACK = Path(__file__).resolve().parent
sys.path.insert(0, str(TRACK))
import run_pre  # noqa: E402

SRC = TRACK / "pre_rev_411_opt.hlsl"


def patch(src: str, old: str, new: str) -> str:
    if old not in src:
        raise RuntimeError(f"anchor not found: {old[:70]!r}")
    return src.replace(old, new, 1)


def variants(src: str) -> dict[str, str]:
    v = {"opt": src}
    v["opt_no_dilate_compute"] = patch(
        src,
        "int2 mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth, tileMin, one);",
        "int2 mv_dialated_pos = int2(dtid);",
    )
    v["opt_no_depthtile"] = patch(
        src,
        """    [loop]
    for (uint i = tid; i < 18 * 18; i += 256)
    {
        const int2 p = tileMin + int2(int(i % 18), int(i / 18));
        sDepth[i] = InValidRegion(p) ? r_depth[p] : 0.0f;
    }""",
        """    sDepth[tid] = 0.25f;""",
    )
    v["opt_no_catmull"] = patch(
        src,
        "onscreen = SampleTextureCatmullRom(history_uv, tex_size, history);",
        "history = float3(0,0,0); onscreen = true;",
    )
    v["opt_no_input"] = patch(
        src,
        "    float4 upscale_input = optimized_input_upscale_user_f(\n        dtid, mad(origin_offset, one, float2(dtid) * inv_scale) + jitter, exposureValue);",
        "    float4 upscale_input = float4(0.5, 0.5, 0.5, 0.5);",
    )
    v["opt_no_stem"] = patch(
        src,
        "    // Downscale (411: weights from InitializerBuffer t18, base byte 512).\n    {",
        "    // Downscale (411: weights from InitializerBuffer t18, base byte 512).\n    if (false) {",
    )
    v["opt_no_history_block"] = patch(
        src,
        "    if (disocclusion == 0 && reset == 0)",
        "    if (false)",
    )
    v["opt_no_mulaw"] = patch(
        src,
        '#include "mlsr_optimized_includes.hlsli"',
        '#define ApplyMuLaw ApplyMuLawOrig\n'
        '#define RemoveMuLaw RemoveMuLawOrig\n'
        '#include "mlsr_optimized_includes.hlsli"\n'
        '#undef ApplyMuLaw\n'
        '#undef RemoveMuLaw\n'
        'inline float3 ApplyMuLaw(float3 x) { return x; }\n'
        'inline float3 RemoveMuLaw(float3 x) { return x; }\n',
    )
    v["opt_no_ycbcr"] = patch(
        patch(
            src,
            "float3 input_ycbcr = RGBtoYCbCr(upscale_input.xyz);",
            "float3 input_ycbcr = upscale_input.xyz;",
        ),
        "float3 history_ycbcr = RGBtoYCbCr(history);",
        "float3 history_ycbcr = history;",
    )
    v["opt_no_u3_store"] = patch(
        src,
        "rw_reprojected_color[dtid.xy] = DATA_TYPE3(history);",
        "// store skipped",
    )
    v["opt_no_recurrent_sample"] = patch(
        src,
        "recurrent = r_recurrent_0.SampleLevel(g_history_sampler, history_uv, 0);",
        "recurrent = 0;",
    )
    v["opt_no_velocity"] = patch(
        src,
        "float2 velocity = LoadInputVelocity(mv_dialated_pos);",
        "float2 velocity = float2(0,0);",
    )
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--out", type=Path, default=TRACK / "results_ablation_opt.json")
    args = ap.parse_args()
    src = SRC.read_text(encoding="utf8")
    vs = variants(src)
    names = args.only.split(",") if args.only else list(vs)
    out_dir = TRACK / "build_dxbc" / "ablation_opt"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        hlsl = out_dir / f"{name}.hlsl"
        hlsl.write_text(vs[name], encoding="utf8")
        dxbc = out_dir / f"{name}.dxbc"
        run_pre.compile_shader(run_pre.DXC_DEFAULT, hlsl, dxbc, [])
        cmd = [
            str(run_pre.BENCH_DEFAULT), "--dxbc-a", str(dxbc), "--dispatch-a", "120,68,1",
            "--pre-dir", str(run_pre.PRE_DIR_DEFAULT), "--t18", str(run_pre.T18_DEFAULT),
            "--warmup", str(args.warmup), "--iters", str(args.iters), "--pairs", "1",
            "--stable-power",
        ]
        with run_pre.GpuLock(run_pre.LOCK_DEFAULT):
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{name} failed: {proc.stderr}")
        res = json.loads(proc.stdout)
        results[name] = res["leg_a"]
        print(f"{name:20s} median={res['leg_a']['median_us']:9.2f} us  p05={res['leg_a']['p05_us']:9.2f}", flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
