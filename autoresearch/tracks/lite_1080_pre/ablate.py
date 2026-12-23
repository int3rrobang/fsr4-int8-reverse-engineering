#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage ablation for pre_rev_411.hlsl: generate patched variants and time them single-leg."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TRACK = Path(__file__).resolve().parent
sys.path.insert(0, str(TRACK))
import run_pre  # noqa: E402

BASE = TRACK.parents[2] / "provider" / "shaders" / "reimpl411" / "pre_rev_411.hlsl"


def patch(src: str, old: str, new: str) -> str:
    if old not in src:
        raise RuntimeError(f"anchor not found: {old[:60]!r}")
    return src.replace(old, new, 1)


def make_variants(src: str) -> dict[str, str]:
    v: dict[str, str] = {"full": src}

    v["no_catmull"] = patch(
        src,
        "onscreen = SampleTextureCatmullRom(history_uv, tex_size, history);",
        "history = float3(0,0,0); onscreen = true;",
    )

    v["no_history_block"] = patch(
        src,
        "if (disocclusion == 0 && reset == 0)",
        "if (false)",
    )

    v["no_dilate"] = patch(
        src,
        "int2 mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth);",
        "int2 mv_dialated_pos = int2(dtid);",
    )

    v["no_input_fetch"] = patch(
        src,
        "float4 upscale_input = optimized_input_upscale_user(dtid, origin_offset, exposureValue);",
        "float4 upscale_input = float4(0.5, 0.5, 0.5, 0.5);",
    )

    v["no_stem"] = patch(
        src,
        "    // Downscale (411: weights from InitializerBuffer t18, base byte 512).\n    {",
        "    // Downscale (411: weights from InitializerBuffer t18, base byte 512).\n    if (false) {",
    )

    # Identity mu-law: rename original functions before include, then shadow them.
    no_mulaw = patch(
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
    v["no_mulaw"] = no_mulaw

    v["no_u3_store"] = patch(
        src,
        "rw_reprojected_color[dtid.xy] = DATA_TYPE3(history);",
        "// store skipped",
    )

    v["no_u11_store"] = patch(
        src,
        "ScratchBuffer.Store4(byteAddress, storageBytes);",
        "// store skipped",
    )

    v["no_recurrent_sample"] = patch(
        src,
        "recurrent = r_recurrent_0.SampleLevel(g_history_sampler, history_uv, 0);",
        "recurrent = 0;",
    )


    v["stem_no_t18"] = patch(
        src,
        "const uint4 weightDwords = InitializerBuffer.Load4(weightsByteOffset);",
        "const uint4 weightDwords = uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u) ^ uint4(f, f, f, f);",
    )

    v["stem_fp32_dot"] = patch(
        src,
        """            accumulators[f] = dot2add(ws0, downscaleInputs[0].xy, accumulators[f]);
            accumulators[f] = dot2add(ws1, downscaleInputs[0].zw, accumulators[f]);
            half2 ws2 = Unpack2h(weightDwords.z);
            half2 ws3 = Unpack2h(weightDwords.w);
            accumulators[f] = dot2add(ws2, downscaleInputs[1].xy, accumulators[f]);
            accumulators[f] = dot2add(ws3, downscaleInputs[1].zw, accumulators[f]);""",
        """            accumulators[f] += float(ws0.x)*float(downscaleInputs[0].x) + float(ws0.y)*float(downscaleInputs[0].y);
            accumulators[f] += float(ws1.x)*float(downscaleInputs[0].z) + float(ws1.y)*float(downscaleInputs[0].w);
            half2 ws2 = Unpack2h(weightDwords.z);
            half2 ws3 = Unpack2h(weightDwords.w);
            accumulators[f] += float(ws2.x)*float(downscaleInputs[1].x) + float(ws2.y)*float(downscaleInputs[1].y);
            accumulators[f] += float(ws3.x)*float(downscaleInputs[1].z) + float(ws3.y)*float(downscaleInputs[1].w);""",
    )

    v["stem_half4_load"] = patch(
        src,
        """            const uint4 weightDwords = InitializerBuffer.Load4(weightsByteOffset);

            half2 ws0 = Unpack2h(weightDwords.x);
            half2 ws1 = Unpack2h(weightDwords.y);
            accumulators[f] = dot2add(ws0, downscaleInputs[0].xy, accumulators[f]);
            accumulators[f] = dot2add(ws1, downscaleInputs[0].zw, accumulators[f]);
            half2 ws2 = Unpack2h(weightDwords.z);
            half2 ws3 = Unpack2h(weightDwords.w);""",
        """            const half4 wh0 = InitializerBuffer.Load<half4>(weightsByteOffset);
            const half4 wh1 = InitializerBuffer.Load<half4>(weightsByteOffset + 8);

            half2 ws0 = half2(wh0.x, wh0.y);
            half2 ws1 = half2(wh0.z, wh0.w);
            accumulators[f] = dot2add(ws0, downscaleInputs[0].xy, accumulators[f]);
            accumulators[f] = dot2add(ws1, downscaleInputs[0].zw, accumulators[f]);
            half2 ws2 = half2(wh1.x, wh1.y);
            half2 ws3 = half2(wh1.z, wh1.w);""",
    )

    v["stem_no_quad"] = patch(
        patch(
            src,
            "accumulators[f] += QuadReadAcrossX(accumulators[f]);\n            quadY[f] = QuadReadAcrossY(accumulators[f]);",
            "quadY[f] = accumulators[f];",
        ),
        """        [unroll]
        for (uint f = 0 ; f < 16; f++)
        {
            accumulators[f] += quadY[f];
        }""",
        """        [unroll]
        for (uint f = 0 ; f < 16; f++)
        {
            accumulators[f] += quadY[f];
        }""",
    )

    v["no_ycbcr"] = patch(
        patch(
            src,
            "float3 input_ycbcr = RGBtoYCbCr(upscale_input.xyz);",
            "float3 input_ycbcr = upscale_input.xyz;",
        ),
        "float3 history_ycbcr = RGBtoYCbCr(history);",
        "float3 history_ycbcr = history;",
    )
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--out", type=Path, default=TRACK / "results_ablation.json")
    args = ap.parse_args()

    src = BASE.read_text(encoding="utf8")
    variants = make_variants(src)
    names = args.only.split(",") if args.only else list(variants)
    out_dir = TRACK / "build_dxbc" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        hlsl = out_dir / f"{name}.hlsl"
        hlsl.write_text(variants[name], encoding="utf8")
        dxbc = out_dir / f"{name}.dxbc"
        run_pre.compile_shader(run_pre.DXC_DEFAULT, hlsl, dxbc, [])
        cmd = [
            str(run_pre.BENCH_DEFAULT), "--dxbc-a", str(dxbc), "--dispatch-a", "120,68,1",
            "--pre-dir", str(run_pre.PRE_DIR_DEFAULT), "--t18", str(run_pre.T18_DEFAULT),
            "--warmup", str(args.warmup), "--iters", str(args.iters), "--pairs", "1",
            "--stable-power",
        ]
        with run_pre.GpuLock(run_pre.LOCK_DEFAULT):
            import subprocess
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{name} failed: {proc.stderr}")
        res = json.loads(proc.stdout)
        results[name] = res["leg_a"]
        print(f"{name:22s} median={res['leg_a']['median_us']:9.2f} us  p05={res['leg_a']['p05_us']:9.2f}  p95={res['leg_a']['p95_us']:9.2f}", flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
