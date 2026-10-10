// SUPERSEDED by ../ae_411_ours/ae_ours.hlsl (the proven AE kernel); kept for history only.
// Approximate auto-exposure (P4.6, APPROX - not a reimplementation of AMD's
// SPD AE-5091, whose container was never captured): log-average luminance of
// the render-resolution color input -> exposure scalar in a 2x1 R32F target
// (the t17 shape PRE consumes).
//
// exposure = clamp(kKey / exp(mean(log(lum + eps))), kMin, kMax),
// kKey = 0.5, kMin = 0.25, kMax = 4.0. Directionally correct (dark scene ->
// high exposure, bright scene -> low), NaN/Inf-proofed inputs (a poisoned
// exposure would white-out the frame, so paranoia here is load-bearing).
// Runs only when the dispatch sets FFX_UPSCALE_ENABLE_AUTO_EXPOSURE; the
// proven live path (no flag, exposure=1.0) never executes this kernel.

Texture2D<float4> tColor : register(t0);
RWTexture2D<float> uOut : register(u0);
cbuffer AeConsts : register(b0) { uint gWidth; uint gHeight; uint2 gPad; };

groupshared float sSum[256];
groupshared uint sCount[256];

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    float sum = 0.0f;
    uint cnt = 0;
    uint n = gWidth * gHeight;
    for (uint i = gi; i < n; i += 256) {
        uint x = i % gWidth;
        uint y = i / gWidth;
        float3 c = tColor[uint2(x, y)].rgb;
        float lum = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
        if (!(lum >= 0.0f)) lum = 0.0f;       // NaN -> 0 (never poison the sum)
        sum += log(min(lum, 1e4f) + 1e-4f);   // +Inf clamps to a sane bright
        cnt++;
    }
    sSum[gi] = sum;
    sCount[gi] = cnt;
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0) {
        float t = 0.0f;
        uint c = 0;
        for (uint k = 0; k < 256; ++k) { t += sSum[k]; c += sCount[k]; }
        float logAvg = exp(t / (float)max(c, 1));
        float exposure = clamp(0.5f / logAvg, 0.25f, 4.0f);
        uOut[uint2(0, 0)] = exposure;
        uOut[uint2(1, 0)] = exposure;
    }
}
