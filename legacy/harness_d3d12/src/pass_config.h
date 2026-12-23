#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Central pass descriptor for Quality/1080 INT8. Proven from HLSL + provider dispatch + inventory.
struct PassConfig {
    int pass = -1;
    const char* name = nullptr;
    uint32_t threads[3] = {0,0,0};
    uint32_t dispatch[3] = {0,0,0};
    uint64_t scratchSize = 20880256ull;       // total arena (PIX 26168 5220064*4, authoritative)
    uint64_t initializerSize = 89216ull;      // file size, if needed
    uint64_t outputOffset = 0;                // byte offset in ScratchBuffer
    uint64_t outputSize = 0;                  // bytes
    bool needsInitializer = true;             // false for passes with embedded weights (11)
    bool isPost = false;                      // true for pass13/post (separate output UAV)
    uint32_t dot4 = 0;                        // static DP4A count (for reporting)
    uint32_t zeroSeededStock = 0;             // for modified passes
    uint32_t zeroSeededPatched = 0;
    uint32_t addsStock = 0;
    uint32_t addsPatched = 0;
};

inline PassConfig GetPassConfig(int pass) {
    PassConfig c;
    c.pass = pass;
    switch(pass) {
        case 0:
            c.name = "pass0 synthetic pre 7->16 (passes_1080.hlsl)";
            c.threads[0]=8; c.threads[1]=8; c.threads[2]=1;
            c.dispatch[0]=120; c.dispatch[1]=68; c.dispatch[2]=1;
            c.outputOffset = 0; // slice_0 output at 0, 960*540*16
            c.outputSize = 960ull*540*16; // 8294400
            c.needsInitializer = false; // embedded weights
            c.isPost = false;
            c.dot4 = 0; // fp16 dot2 path, not DP4A
            break;
        case 3:
            c.name = "pass3 downscale 16->32";
            c.threads[0]=64; c.threads[1]=1; c.threads[2]=1;
            c.dispatch[0]=8; c.dispatch[1]=270; c.dispatch[2]=1; // 480/64=8, 270/1=270, Z 32/32=1  (PIX 8x270x1 confirmed)
            c.outputOffset = 8294400ull; // slice_6 logical (480,270,32) strides (32,15360,1) +8294400 = 480*270*32 =4147200
            c.outputSize = 480ull*270*32; // 4147200 bytes
            c.needsInitializer = false; // ConstantBufferStorage embedded weights (512 dwords weight + 16 dwords bias) – no InitializerBuffer
            c.dot4 = 512; // FusedConv2D_k2s2b_QuantizedOutput 16->32 k2s2 (≈512 DP4A, estimate; consistent with 32->64 pass6 =2048)
            // input: fused_quantized_NHWC__encoder2_DownscaleStridedConv2x2_skip_func_* at offset 0, logical (960,540,16) strides (16,15360,1) size 960*540*16=8294400
            // output is slice_6 as above; pass3_post is padding-only (32,1,32) reset, not a separate dispatch for bench
            break;
        case 6:
            c.name = "pass6 downscale 32->64";
            c.threads[0]=64; c.threads[1]=1; c.threads[2]=1;
            c.dispatch[0]=4; c.dispatch[1]=135; c.dispatch[2]=1;
            c.outputOffset = 12441600ull; // slice_12
            c.outputSize = 240ull*135*64; // 2073600
            c.needsInitializer = true;
            c.dot4 = 2048;
            c.zeroSeededStock = 64; c.zeroSeededPatched = 2048; // inferred from original_vs_402b: passes 6 had 64->2048 zero-seeded
            c.addsStock = 24; c.addsPatched = 2008; // added 1984
            break;
        case 7:
            c.name = "pass7 bottleneck FasterNet 64";
            c.threads[0]=64; c.threads[1]=1; c.threads[2]=1;
            c.dispatch[0]=4; c.dispatch[1]=135; c.dispatch[2]=1;
            c.outputOffset = 14515200ull; // slice_14
            c.outputSize = 240ull*135*64;
            c.needsInitializer = true;
            c.dot4 = 4224;
            break;
        case 8:
            c.name = "pass8 bottleneck FasterNet 64";
            c.threads[0]=64; c.threads[1]=1; c.threads[2]=1;
            c.dispatch[0]=4; c.dispatch[1]=135; c.dispatch[2]=1;
            c.outputOffset = 12441600ull; // slice_16 (ping-pong with 7)
            c.outputSize = 240ull*135*64;
            c.needsInitializer = true;
            c.dot4 = 4224;
            break;
        case 9:
            c.name = "pass9 bottleneck + CT2D_ADD 64->32";
            c.threads[0]=8; c.threads[1]=8; c.threads[2]=1;
            c.dispatch[0]=30; c.dispatch[1]=17; c.dispatch[2]=1;
            c.outputOffset = 16588800ull; // slice_18
            c.outputSize = 480ull*270*32; // 4147200
            c.needsInitializer = true;
            c.dot4 = 5760;
            c.zeroSeededStock = 256; c.zeroSeededPatched = 736;
            c.addsStock = 170; c.addsPatched = 650;
            break;
        case 4:
            c.name = "pass4 encoder FasterNet 32";
            c.threads[0]=64; c.threads[1]=1; c.threads[2]=1;
            c.dispatch[0]=8; c.dispatch[1]=270; c.dispatch[2]=1;
            c.outputOffset = 12441600ull; // slice_8 per HLSL: threadGroupByteOffset +12441600 (was 16588800 mis-copied)
            c.outputSize = 480ull*270*32; // 4147200
            c.needsInitializer = true;
            c.dot4 = 0;
            break;
        case 5:
            c.name = "pass5 encoder FasterNet 32";
            c.threads[0]=64; c.threads[1]=1; c.threads[2]=1;
            c.dispatch[0]=8; c.dispatch[1]=270; c.dispatch[2]=1;
            c.outputOffset = 8294400ull; // slice_10 per HLSL +8294400 (was 12441600)
            c.outputSize = 480ull*270*32;
            c.needsInitializer = true;
            c.dot4 = 0;
            break;
        case 10:
            c.name = "pass10 decoder FasterNet 32";
            c.threads[0]=64; c.threads[1]=1; c.threads[2]=1;
            c.dispatch[0]=8; c.dispatch[1]=270; c.dispatch[2]=1;
            c.outputOffset = 8294400ull; // slice_20 480*270*32?
            c.outputSize = 480ull*270*32;
            c.needsInitializer = true;
            c.dot4 = 0;
            break;
        case 11:
            c.name = "pass11 decoder FNB_CT2D_ADD 32->16";
            c.threads[0]=64; c.threads[1]=1; c.threads[2]=1;
            c.dispatch[0]=8; c.dispatch[1]=270; c.dispatch[2]=1;
            c.outputOffset = 12441600ull; // slice_22 960x540x16
            c.outputSize = 960ull*540*16; // 8294400
            c.needsInitializer = false; // weights embedded (ConstantBufferStorage)
            c.dot4 = 2112;
            c.zeroSeededStock = 176; c.zeroSeededPatched = 624; // from original_vs_402b
            c.addsStock = 44; c.addsPatched = 492; // added 448
            break;
        case 13:
            c.name = "pass13/output CNB_CT2D 16->8 (post)";
            c.threads[0]=8; c.threads[1]=8; c.threads[2]=1;
            c.dispatch[0]=120; c.dispatch[1]=68; c.dispatch[2]=1;
            c.outputOffset = 0; // not in scratch; separate UAV u0, size half? 1920x1080x8*2=33177600
            c.outputSize = 1920ull*1080*8*2; // 33177600 float16 (tentative, requires CBV + separate output)
            c.needsInitializer = false; // embedded
            c.isPost = true;
            c.dot4 = 960;
            c.zeroSeededStock = 96; c.zeroSeededPatched = 192;
            c.addsStock = 31; c.addsPatched = 63;
            break;
        default:
            break;
    }
    return c;
}

inline std::vector<int> AllSupportedPasses() {
    return {0,3,6,7,8,9,11}; // 13 is special, exclude from default loop until post handling ready; 0 synthetic pre
}

inline std::string ShaderPathFor(int pass, const std::string& variant) {
    // variant: "stock" or "patched"
    if (variant=="stock") return "bench/shaders/pass" + std::to_string(pass) + "_stock.dxbc";
    if (variant=="patched") return "bench/shaders/pass" + std::to_string(pass) + "_patched.dxbc";
    return variant; // assume direct path
}
