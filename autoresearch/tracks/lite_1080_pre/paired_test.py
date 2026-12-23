#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Paired A/B test of ad-hoc shader variants against the current opt shader."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

TRACK = Path(__file__).resolve().parent
sys.path.insert(0, str(TRACK))
import run_pre  # noqa: E402


def patch(src: str, old: str, new: str) -> str:
    if old not in src:
        raise RuntimeError(f"anchor not found: {old[:70]!r}")
    return src.replace(old, new, 1)


def variants(src: str) -> dict[str, str]:
    v: dict[str, str] = {}
    v["input_const"] = patch(
        src,
        """    const float3 sample_TL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yT)) * exposureValue);
    const float3 sample_TR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yT)) * exposureValue);
    const float3 sample_BL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yB)) * exposureValue);
    const float3 sample_BR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yB)) * exposureValue);""",
        """    const float3 sample_TL = ApplyMuLaw(float3(0.1, 0.2, 0.3) * exposureValue);
    const float3 sample_TR = ApplyMuLaw(float3(0.2, 0.3, 0.4) * exposureValue);
    const float3 sample_BL = ApplyMuLaw(float3(0.3, 0.4, 0.5) * exposureValue);
    const float3 sample_BR = ApplyMuLaw(float3(0.4, 0.5, 0.6) * exposureValue);""",
    )
    v["no_dilate_mv"] = patch(
        src,
        "int2 mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth, tileMin, dStride, one);",
        "int2 mv_dialated_pos = int2(dtid);",
    )
    v["no_catmull"] = patch(
        src,
        "onscreen = SampleTextureCatmullRom(history_uv, tex_size, history);",
        "history = float3(0,0,0); onscreen = true;",
    )
    v["no_recurrent"] = patch(
        src,
        "recurrent = r_recurrent_0.SampleLevel(g_history_sampler, history_uv, 0);",
        "recurrent = 0;",
    )
    v["no_velocity_load"] = patch(
        src,
        "float2 velocity = LoadInputVelocity(mv_dialated_pos);",
        "float2 velocity = float2(0,0);",
    )
    v["no_u3_store"] = patch(
        src,
        "rw_reprojected_color[dtid.xy] = DATA_TYPE3(history);",
        "// skipped",
    )
    v["no_stem"] = patch(
        src,
        "    // Downscale (411: weights from InitializerBuffer t18, base byte 512).\n    {",
        "    // Downscale (411: weights from InitializerBuffer t18, base byte 512).\n    if (false) {",
    )
    v["no_depthtile"] = patch(
        src,
        """    if (tile16)
    {
        const int2 p = tileMin + int2(int(tid & 15), int(tid >> 4));
        const bool ok = ((uint)p.x < width_lr) & ((uint)p.y < height_lr);
        const int2 pc = ok ? p : int2(0, 0);
        sDepth[tid] = ok ? r_depth[pc] : 0.0f;
    }""",
        """    if (tile16)
    {
        sDepth[tid] = 0.25f;
    }""",
    )
    v["no_mulaw"] = patch(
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
    v["no_ycbcr"] = patch(
        patch(
            src,
            "float3 input_ycbcr = RGBtoYCbCr(upscale_input.xyz);",
            "float3 input_ycbcr = upscale_input.xyz;",
        ),
        "float3 history_ycbcr = RGBtoYCbCr(history);",
        "float3 history_ycbcr = history;",
    )

    v["no_hist_exposure_div"] = patch(
        src,
        "        history = history / (r_auto_exposure_texture[int2(1, 0)].r / previous_preExposure);",
        "        // skipped",
    )
    v["no_blend"] = patch(
        src,
        "        history = temporal_sample_weight * upscale_input.rgb + (1.0 - temporal_sample_weight) * history;",
        "        // skipped",
    )
    v["no_disocclusion"] = patch(
        src,
        "    bool disocclusion = local_disocclusion_user(dtid, velocity);",
        "    bool disocclusion = false;",
    )
    v["no_exposure"] = patch(
        src,
        "    const float exposureValue = LoadExposureValue();",
        "    const float exposureValue = 1.0f;",
    )
    v["no_deadzone"] = patch(
        src,
        """    velocity.x = abs(velocity.x) <= inv_size.x * 0.03125f ? 0.0f : velocity.x;
    velocity.y = abs(velocity.y) <= inv_size.y * 0.03125f ? 0.0f : velocity.y;""",
        """    // skipped""",
    )
    v["no_input_math"] = patch(
        src,
        """    const float3 sample_TL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yT)) * exposureValue);
    const float3 sample_TR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yT)) * exposureValue);""",
        """    const float3 sample_TL = float3(0.1,0.2,0.3);
    const float3 sample_TR = float3(0.2,0.3,0.4);""",
    ) if False else None
    v.pop("no_input_math", None)
    v["no_dilate_arrays"] = patch(
        src,
        """    int2 rel[9];
    rel[0] = int2(rxm, rym); rel[1] = int2(rxm, ry0); rel[2] = int2(rxm, ryp);
    rel[3] = int2(rx0, rym); /*{0, 0}*/               rel[4] = int2(rx0, ryp);
    rel[5] = int2(rxp, rym); rel[6] = int2(rxp, ry0); rel[7] = int2(rxp, ryp);
    int2 pos[9];
    pos[0] = int2(xm, ym); pos[1] = int2(xm, y0); pos[2] = int2(xm, yp);
    pos[3] = int2(x0, ym); /*{0, 0}*/             pos[4] = int2(x0, yp);
    pos[5] = int2(xp, ym); pos[6] = int2(xp, y0); pos[7] = int2(xp, yp);
    [unroll(kNumNeighboursDepth)]
    for (uint i = 0; i < kNumNeighboursDepth; i++)
    {
        float depth_neighbour = sDepth[mad(rel[i].y, dStride, rel[i].x)];
        if (depth_neighbour > closest_depth)
        {
            closest_depth = depth_neighbour;
            selected_pos = pos[i];
        }
    }
    return selected_pos;""",
        """#define PRE_TAP(ry, rx, py, px) \
    { float d_ = sDepth[mad(ry, dStride, rx)]; \
      if (d_ > closest_depth) { closest_depth = d_; selected_pos = int2(px, py); } }
    PRE_TAP(rym, rxm, xm, ym);
    PRE_TAP(ry0, rxm, xm, y0);
    PRE_TAP(ryp, rxm, xm, yp);
    PRE_TAP(rym, rx0, x0, ym);
    PRE_TAP(ryp, rx0, x0, yp);
    PRE_TAP(rym, rxp, xp, ym);
    PRE_TAP(ry0, rxp, xp, y0);
    PRE_TAP(ryp, rxp, xp, yp);
#undef PRE_TAP
    return selected_pos;""",
    )


    # force full unroll of the pair loop by removing the if/else on pair
    v["pair_unroll"] = patch(
        src,
        """        float4 t0;
        float4 t1;
        [unroll]
        for (uint pair = 0; pair < 2; pair++)
        {
            float4 lo;
            float4 hi;
            [unroll]
            for (uint u = 0; u < 2; u++)
            {
                const uint t = pair * 2 + u;""",
        """        float4 t0;
        float4 t1;
        [unroll]
        for (uint pair = 0; pair < 2; pair++)
        {
            float4 lo;
            float4 hi;
            [unroll]
            for (uint u = 0; u < 2; u++)
            {
                const uint t = pair * 2 + u;""",
    ) if False else None
    v.pop("pair_unroll", None)


    v["no_history_block"] = patch(
        src,
        "    if (disocclusion == 0 && reset == 0)",
        "    if (false)",
    )
    v["input_restructured"] = patch(
        src,
        """    const float3 sample_TL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yT)) * exposureValue);
    const float3 sample_TR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yT)) * exposureValue);
    const float3 sample_BL = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yB)) * exposureValue);
    const float3 sample_BR = ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yB)) * exposureValue);

    const float X1 = FilterWeightGaussian(abs(float(sample_pos_i_xL) - input_pos_f.x), scale.x);
    const float X2 = FilterWeightGaussian(abs(float(sample_pos_i_xR) - input_pos_f.x), scale.x);
    const float Y1 = FilterWeightGaussian(abs(float(sample_pos_i_yT) - input_pos_f.y), scale.y);
    const float Y2 = FilterWeightGaussian(abs(float(sample_pos_i_yB) - input_pos_f.y), scale.y);

    float weight_TL = X1 * Y1;
    float weight_TR = X2 * Y1;
    float weight_BL = X1 * Y2;
    float weight_BR = X2 * Y2;
    float weight_sum = weight_TL + weight_TR + weight_BL + weight_BR;

    float center_weight = max(max3(
        weight_TL,
        weight_TR,
        weight_BL),
        weight_BR);

    float3 total_pixel = weight_TL * sample_TL;
    total_pixel += weight_TR * sample_TR;
    total_pixel += weight_BL * sample_BL;
    total_pixel += weight_BR * sample_BR;

    return float4(total_pixel / weight_sum, center_weight);""",
        """    const float X1 = FilterWeightGaussian(abs(float(sample_pos_i_xL) - input_pos_f.x), scale.x);
    const float X2 = FilterWeightGaussian(abs(float(sample_pos_i_xR) - input_pos_f.x), scale.x);
    const float Y1 = FilterWeightGaussian(abs(float(sample_pos_i_yT) - input_pos_f.y), scale.y);
    const float Y2 = FilterWeightGaussian(abs(float(sample_pos_i_yB) - input_pos_f.y), scale.y);

    float weight_TL = X1 * Y1;
    float weight_TR = X2 * Y1;
    float weight_BL = X1 * Y2;
    float weight_BR = X2 * Y2;
    float weight_sum = weight_TL + weight_TR + weight_BL + weight_BR;

    float center_weight = max(max3(
        weight_TL,
        weight_TR,
        weight_BL),
        weight_BR);

    float3 total_pixel = weight_TL * ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yT)) * exposureValue);
    total_pixel += weight_TR * ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yT)) * exposureValue);
    total_pixel += weight_BL * ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xL, sample_pos_i_yB)) * exposureValue);
    total_pixel += weight_BR * ApplyMuLaw(LoadInputColor(uint2(sample_pos_i_xR, sample_pos_i_yB)) * exposureValue);

    return float4(total_pixel / weight_sum, center_weight);""",
    )


    v["stem_tap_unroll"] = patch(
        src,
        """        float4 t0;
        float4 t1;
        [unroll]
        for (uint pair = 0; pair < 2; pair++)
        {
            float4 lo;
            float4 hi;
            [unroll]
            for (uint u = 0; u < 2; u++)
            {
                const uint t = pair * 2 + u;
                const uint srcPerm = t * 64 + quadNum;""",
        """        float4 t0;
        float4 t1;
        [loop]
        for (uint pair = 0; pair < 2; pair++)
        {
            float4 lo;
            float4 hi;
            [loop]
            for (uint u = 0; u < 2; u++)
            {
                const uint t = pair * 2 + u;
                const uint srcPerm = t * 64 + quadNum;""",
    )


    v["reorder_dilate_first"] = patch(
        src,
        """    const float exposureValue = LoadExposureValue();
    float4 upscale_input = optimized_input_upscale_user_f(
        dtid, mad(origin_offset, one, float2(dtid) * inv_scale) + jitter, exposureValue);

    const float history_rect_alpha = 0.1f;
    float temporal_sample_weight = upscale_input.a * history_rect_alpha;

    int2 mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth, tileMin, dStride, one);
    float2 velocity = LoadInputVelocity(mv_dialated_pos);

    bool disocclusion = local_disocclusion_user(dtid, velocity);

    // 411: near-zero velocity deadzone (kill sub-1/32-texel motion).
    velocity.x = abs(velocity.x) <= inv_size.x * 0.03125f ? 0.0f : velocity.x;
    velocity.y = abs(velocity.y) <= inv_size.y * 0.03125f ? 0.0f : velocity.y;""",
        """    int2 mv_dialated_pos = dilate_mv(dtid, origin_offset, r_depth, tileMin, dStride, one);
    float2 velocity = LoadInputVelocity(mv_dialated_pos);

    bool disocclusion = local_disocclusion_user(dtid, velocity);

    // 411: near-zero velocity deadzone (kill sub-1/32-texel motion).
    velocity.x = abs(velocity.x) <= inv_size.x * 0.03125f ? 0.0f : velocity.x;
    velocity.y = abs(velocity.y) <= inv_size.y * 0.03125f ? 0.0f : velocity.y;

    const float exposureValue = LoadExposureValue();
    float4 upscale_input_tmp;
    float4 upscale_input = optimized_input_upscale_user_f(
        dtid, mad(origin_offset, one, float2(dtid) * inv_scale) + jitter, exposureValue);

    const float history_rect_alpha = 0.1f;
    float temporal_sample_weight = upscale_input.a * history_rect_alpha;""",
    )
    v["reorder_dilate_first"] = patch(v["reorder_dilate_first"], "    float4 upscale_input_tmp;\n", "")


    v["no_chan4"] = patch(
        patch(
            patch(
                src,
                "        // Opaque base (LDS load) keeps DXC from emitting `or` address ops.\n        const uint chBase = sChan4[g];",
                "        const uint chBase = 4 * g;",
            ),
            "    if (tid < 4)\n        sChan4[tid] = tid * 4;\n",
            "",
        ),
        "groupshared uint sChan4[4];\n",
        "",
    )

    return v


def main() -> int:
    base_src = (TRACK / "pre_rev_411_opt.hlsl").read_text(encoding="utf8")
    vs = variants(base_src)
    names = sys.argv[1:] if len(sys.argv) > 1 else list(vs)
    out_dir = TRACK / "build_dxbc" / "paired"
    out_dir.mkdir(parents=True, exist_ok=True)
    a_dx = out_dir / "opt.dxbc"
    run_pre.compile_shader(run_pre.DXC_DEFAULT, TRACK / "pre_rev_411_opt.hlsl", a_dx, [])
    results = {}
    for name in names:
        hlsl = out_dir / f"{name}.hlsl"
        hlsl.write_text(vs[name], encoding="utf8")
        dx = out_dir / f"{name}.dxbc"
        run_pre.compile_shader(run_pre.DXC_DEFAULT, hlsl, dx, [])
        cmd = [
            str(run_pre.BENCH_DEFAULT), "--dxbc-a", str(a_dx), "--dispatch-a", "120,68,1",
            "--dxbc-b", str(dx), "--dispatch-b", "120,68,1",
            "--pre-dir", str(run_pre.PRE_DIR_DEFAULT), "--t18", str(run_pre.T18_DEFAULT),
            "--warmup", "8", "--iters", "15", "--pairs", "3", "--stable-power",
        ]
        with run_pre.GpuLock(run_pre.LOCK_DEFAULT):
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{name}: {proc.stderr}")
        r = json.loads(proc.stdout)
        results[name] = {
            "exact": r["correctness"]["exact"],
            "u11_mism": r["correctness"]["u11_mismatch_bytes"],
            "u3_mism": r["correctness"]["u3_mismatch_bytes"],
            "opt_us": r["leg_a"]["median_us"],
            "var_us": r["leg_b"]["median_us"],
            "delta_us": r["leg_b"]["median_us"] - r["leg_a"]["median_us"],
            "speedup_pct": r["ab_summary"]["speedup_pct"],
            "t": r["ab_summary"]["paired_t_stat"],
        }
        x = results[name]
        print(f"{name:20s} opt={x['opt_us']:8.1f} var={x['var_us']:8.1f} delta={x['delta_us']:+8.1f} "
              f"({x['speedup_pct']:+6.2f}%) exact={x['exact']}", flush=True)
    (TRACK / "results_paired.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
