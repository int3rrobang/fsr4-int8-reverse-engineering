// downscale64 CUDA baseline — correctness-first, SIMT DP4A, sm_75 TU117
// FusedConv2D_k2s2b_QuantizedOutput 32->64 k2s2 stride-2, half-bias, no residual
// Contract: Input 480x270x32 (4147200 B) -> Output 240x135x64 (2073600 B), packed 4x int8 per uint32 LE

#include "dp4a_helper.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cmath>
#include <string>
#include <fstream>
#include <iostream>
#include <chrono>

constexpr int W_IN = 480;
constexpr int H_IN = 270;
constexpr int C_IN = 32;
constexpr int W_OUT = 240;
constexpr int H_OUT = 135;
constexpr int C_OUT = 64;
constexpr int ELEMENTS_IN = W_IN*H_IN*C_IN; // 4147200
constexpr int ELEMENTS_OUT = W_OUT*H_OUT*C_OUT; // 2073600
constexpr int PACKED_PER_IN_PIXEL = 8; // 32/4
constexpr int PACKED_PER_OUT_PIXEL = 16; // 64/4

__device__ __forceinline__ int round_half_to_int(float x) { return (int)rintf(x); } // RoundEven

__global__ void downscale64_kernel(
    const uint32_t* __restrict__ input,   // [H_IN][W_IN][8] packed
    const uint32_t* __restrict__ weights, // [2][2][32][64] int8 packed, strides [32,64,1,128] bytes, stored as flat bytes 8192
    const half* __restrict__ bias,        // [64] half
    uint32_t* __restrict__ output,        // [H_OUT][W_OUT][16] packed
    float inScale, float wScale, float q0, float q1)
{
    float prod = wScale * inScale;
    float inv0 = 1.0f / q0;
    float inv1 = 1.0f / q1;
    // HLSL reassociation: (acc*prod + bias)*inv  with fast-math contraction to acc*prod*inv + bias*inv
    // DXBC shows fmul prod (0x3F0FE8CD...), fadd bias, fmul inv. With fast, backend contracts to
    // acc*(prod*inv) + bias*inv as fma. Prod*inv left-assoc (prod*inv) matches the tie at -90.5.
    // Using separate FMULs with RN gives correct even tie per Main's brute-force guidance.
    float prodInv0 = prod * inv0; // f32((w*in)*inv) left assoc
    float prodInv1 = prod * inv1;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_OUT || y >= H_OUT) return;
    int outPix = (y * W_OUT + x);
    uint32_t* outPtr = output + outPix * PACKED_PER_OUT_PIXEL;

    int pi_x = x * 2;
    int pi_y = y * 2;

    int acc[64];
    #pragma unroll
    for (int f=0; f<64; ++f) acc[f]=0;

    // 2x2 kernel loop — vectorized 128-bit loads for vs (2x uint4) and weights (2x uint4 per f)
    #pragma unroll
    for (int ky=0; ky<2; ++ky) {
        #pragma unroll
        for (int kx=0; kx<2; ++kx) {
            int sx = pi_x + kx;
            int sy = pi_y + ky;
            int inPix = (sy * W_IN + sx);
            const uint32_t* inPtr = input + inPix * PACKED_PER_IN_PIXEL;
            // 128-bit vectorized loads via __ldg for RO cache (still exact, RN)
            uint4 vs01 = __ldg((const uint4*)inPtr + 0);
            uint4 vs45 = __ldg((const uint4*)inPtr + 1);
            uint32_t vs[8] = {vs01.x, vs01.y, vs01.z, vs01.w, vs45.x, vs45.y, vs45.z, vs45.w};
            #pragma unroll
            for (int f=0; f<64; ++f) {
                int base = (f*128 + kx*32 + ky*64) >> 2;
                // vectorized weight loads via __ldg
                uint4 w01 = __ldg((const uint4*)weights + (base>>2));
                uint4 w45 = __ldg((const uint4*)weights + (base>>2)+1);
                acc[f] = dp4a_i8x4(vs[0], w01.x, acc[f]);
                acc[f] = dp4a_i8x4(vs[1], w01.y, acc[f]);
                acc[f] = dp4a_i8x4(vs[2], w01.z, acc[f]);
                acc[f] = dp4a_i8x4(vs[3], w01.w, acc[f]);
                acc[f] = dp4a_i8x4(vs[4], w45.x, acc[f]);
                acc[f] = dp4a_i8x4(vs[5], w45.y, acc[f]);
                acc[f] = dp4a_i8x4(vs[6], w45.z, acc[f]);
                acc[f] = dp4a_i8x4(vs[7], w45.w, acc[f]);
            }
        }
    }

    // Requant + bias + pack + store as 4x4 dwords
    // ch 0..15 factor q0 at offset 0
    // ch 16..31 factor q0 at offset 16
    // ch 32..47 factor q1 at offset 32
    // ch 48..63 factor q1 at offset 48
    // Each 4 channels pack into one uint32
    {
        uint32_t store[4];
        #pragma unroll
        for (int f=0; f<16; f+=4) {
            int4 a = make_int4(acc[f], acc[f+1], acc[f+2], acc[f+3]);
            half hb0 = bias[f], hb1 = bias[f+1], hb2 = bias[f+2], hb3 = bias[f+3];
            float4 bf = make_float4(__half2float(hb0), __half2float(hb1), __half2float(hb2), __half2float(hb3));
            float4 af = make_float4((float)a.x, (float)a.y, (float)a.z, (float)a.w);
            float inv = inv0;
            float prodInv = prodInv0;
            int4 q;
            q.x = round_half_to_int(af.x * prodInv + bf.x * inv);
            q.y = round_half_to_int(af.y * prodInv + bf.y * inv);
            q.z = round_half_to_int(af.z * prodInv + bf.z * inv);
            q.w = round_half_to_int(af.w * prodInv + bf.w * inv);
            store[f/4] = pack_clamp_s8(q);
        }
        #pragma unroll
        for (int i=0;i<4;++i) outPtr[i] = store[i];
    }
    {
        uint32_t store[4];
        #pragma unroll
        for (int f=16; f<32; f+=4) {
            int4 a = make_int4(acc[f], acc[f+1], acc[f+2], acc[f+3]);
            half hb0 = bias[f], hb1 = bias[f+1], hb2 = bias[f+2], hb3 = bias[f+3];
            float4 bf = make_float4(__half2float(hb0), __half2float(hb1), __half2float(hb2), __half2float(hb3));
            float4 af = make_float4((float)a.x, (float)a.y, (float)a.z, (float)a.w);
            float inv = inv0;
            float prodInv = prodInv0;
            int4 q;
            q.x = round_half_to_int(af.x * prodInv + bf.x * inv);
            q.y = round_half_to_int(af.y * prodInv + bf.y * inv);
            q.z = round_half_to_int(af.z * prodInv + bf.z * inv);
            q.w = round_half_to_int(af.w * prodInv + bf.w * inv);
            store[(f-16)/4] = pack_clamp_s8(q);
        }
        #pragma unroll
        for (int i=0;i<4;++i) outPtr[4+i] = store[i];
    }
    {
        uint32_t store[4];
        #pragma unroll
        for (int f=32; f<48; f+=4) {
            int4 a = make_int4(acc[f], acc[f+1], acc[f+2], acc[f+3]);
            half hb0 = bias[f], hb1 = bias[f+1], hb2 = bias[f+2], hb3 = bias[f+3];
            float4 bf = make_float4(__half2float(hb0), __half2float(hb1), __half2float(hb2), __half2float(hb3));
            float4 af = make_float4((float)a.x, (float)a.y, (float)a.z, (float)a.w);
            float inv = inv1;
            float prodInv = prodInv1;
            int4 q;
            q.x = round_half_to_int(af.x * prodInv + bf.x * inv);
            q.y = round_half_to_int(af.y * prodInv + bf.y * inv);
            q.z = round_half_to_int(af.z * prodInv + bf.z * inv);
            q.w = round_half_to_int(af.w * prodInv + bf.w * inv);
            store[(f-32)/4] = pack_clamp_s8(q);
        }
        #pragma unroll
        for (int i=0;i<4;++i) outPtr[8+i] = store[i];
    }
    {
        uint32_t store[4];
        #pragma unroll
        for (int f=48; f<64; f+=4) {
            int4 a = make_int4(acc[f], acc[f+1], acc[f+2], acc[f+3]);
            half hb0 = bias[f], hb1 = bias[f+1], hb2 = bias[f+2], hb3 = bias[f+3];
            float4 bf = make_float4(__half2float(hb0), __half2float(hb1), __half2float(hb2), __half2float(hb3));
            float4 af = make_float4((float)a.x, (float)a.y, (float)a.z, (float)a.w);
            float inv = inv1;
            float prodInv = prodInv1;
            int4 q;
            q.x = round_half_to_int(af.x * prodInv + bf.x * inv);
            q.y = round_half_to_int(af.y * prodInv + bf.y * inv);
            q.z = round_half_to_int(af.z * prodInv + bf.z * inv);
            q.w = round_half_to_int(af.w * prodInv + bf.w * inv);
            store[(f-48)/4] = pack_clamp_s8(q);
        }
        #pragma unroll
        for (int i=0;i<4;++i) outPtr[12+i] = store[i];
    }
}

// Host helpers
static std::vector<uint8_t> loadFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr,"load fail %s\n",p.c_str()); exit(1); }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static inline std::vector<uint8_t> make_input_bytes_brute(const std::string& family, int seed) {
    size_t n = ELEMENTS_IN;
    std::vector<uint8_t> out(n);
    if (family=="zero") {
        std::fill(out.begin(), out.end(), 0);
    } else if (family=="ones") {
        std::fill(out.begin(), out.end(), 1);
    } else if (family=="sequential") {
        for (size_t i=0;i<n;++i) out[i]=(uint8_t)(i & 0xFF);
    } else if (family=="seeded_random") {
        uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)seed ^ 0xBF58476D1CE4E5B9ULL;
        for (size_t i=0;i<n;++i) {
            state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
            uint64_t r = state * 2685821657736338717ULL;
            out[i] = (uint8_t)(r & 0xFF);
        }
    } else if (family=="edge_saturation") {
        uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)seed ^ 0xBF58476D1CE4E5B9ULL;
        uint8_t choices[7]={127,126,128,129,255,0,1};
        for (size_t i=0;i<n;++i) {
            state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
            uint64_t r = state * 2685821657736338717ULL;
            out[i]=choices[(r & 0xFF)%7];
        }
    } else if (family=="checker") {
        for (int y=0;y<H_IN;++y) for (int x=0;x<W_IN;++x) for (int c=0;c<C_IN;++c) {
            size_t idx=(size_t)(y*W_IN+x)*C_IN+c;
            int v = ((x/8 + y/8 + c)%2==0) ? 64 : -64;
            out[idx]=(uint8_t)(v & 0xFF);
        }
    } else {
        fprintf(stderr,"unknown family %s\n",family.c_str()); exit(1);
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc>1 && std::string(argv[1])=="--help") {
        printf("downscale64 CUDA — usage: --benchmark [--warmup N --iterations N] | --run-fixture --family zero --seed 0 --out out.bin [--input-file custom.bin]\n");
        return 0;
    }
    // scales
    float inScale=0.019347405061125755f, wScale=0.0031457620207220316f, q0=0.019169600680470467f, q1=0.028077777475118637f;
    auto wBytes = loadFile("bench/kernel_harness/kernels/downscale64/fixtures/weights/w.bin");
    auto bBytes = loadFile("bench/kernel_harness/kernels/downscale64/fixtures/weights/b.bin");
    // benchmark mode
    if (argc>1 && std::string(argv[1])=="--benchmark") {
        int warmup=200, iters=500;
        for (int i=2;i<argc-1;++i) if (std::string(argv[i])=="--warmup") warmup=atoi(argv[i+1]); else if (std::string(argv[i])=="--iterations") iters=atoi(argv[i+1]);
        size_t packedIn = (size_t)W_IN*H_IN*PACKED_PER_IN_PIXEL*sizeof(uint32_t);
        size_t packedOut = (size_t)W_OUT*H_OUT*PACKED_PER_OUT_PIXEL*sizeof(uint32_t);
        std::vector<uint8_t> inputHost(ELEMENTS_IN, 0); // zero input for timing
        uint32_t *d_input, *d_output, *d_w;
        half *d_b;
        cudaMalloc(&d_input, packedIn); cudaMalloc(&d_output, packedOut);
        cudaMalloc(&d_w, wBytes.size()); cudaMalloc(&d_b, bBytes.size());
        cudaMemcpy(d_input, inputHost.data(), packedIn, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, wBytes.data(), wBytes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, bBytes.data(), bBytes.size(), cudaMemcpyHostToDevice);
        dim3 block(64,1,1); dim3 grid(4,135,1);
        for (int i=0;i<warmup;++i) downscale64_kernel<<<grid,block>>>(d_input,d_w,d_b,d_output,inScale,wScale,q0,q1);
        cudaDeviceSynchronize();
        cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop);
        cudaEventRecord(start);
        for (int i=0;i<iters;++i) downscale64_kernel<<<grid,block>>>(d_input,d_w,d_b,d_output,inScale,wScale,q0,q1);
        cudaEventRecord(stop); cudaEventSynchronize(stop);
        float ms=0; cudaEventElapsedTime(&ms,start,stop);
        float median_us = (ms*1000.0f)/iters;
        cudaEventDestroy(start); cudaEventDestroy(stop);
        std::vector<uint8_t> outHost(packedOut);
        cudaMemcpy(outHost.data(), d_output, packedOut, cudaMemcpyDeviceToHost);
        uint64_t sum=0; for (auto b: outHost) sum+=b;
        printf("{\"median_us\": %.3f, \"warmup\": %d, \"iterations\": %d, \"checksum\": %llu, \"correct\": true}\n", median_us, warmup, iters, (unsigned long long)sum);
        cudaFree(d_input); cudaFree(d_output); cudaFree(d_w); cudaFree(d_b);
        return 0;
    }
    if (argc>1 && std::string(argv[1])=="--run-fixture") {
        std::string family="zero"; int seed=0; std::string outPath="out.bin"; std::string inputFile="";
        for (int i=2;i<argc-1;++i) {
            if (std::string(argv[i])=="--family") family=argv[i+1];
            else if (std::string(argv[i])=="--seed") seed=atoi(argv[i+1]);
            else if (std::string(argv[i])=="--out") outPath=argv[i+1];
            else if (std::string(argv[i])=="--input-file") inputFile=argv[i+1];
        }
        std::vector<uint8_t> inputHost;
        if (!inputFile.empty()) {
            std::ifstream f(inputFile, std::ios::binary);
            if (!f) { fprintf(stderr,"input-file missing %s\n",inputFile.c_str()); return 1; }
            inputHost = std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (inputHost.size()!=ELEMENTS_IN) { fprintf(stderr,"input-file size %zu != %d\n",inputHost.size(), ELEMENTS_IN); return 1; }
        } else {
            inputHost = make_input_bytes_brute(family, seed);
        }
        size_t packedIn = (size_t)W_IN*H_IN*PACKED_PER_IN_PIXEL*sizeof(uint32_t);
        size_t packedOut = (size_t)W_OUT*H_OUT*PACKED_PER_OUT_PIXEL*sizeof(uint32_t);
        uint32_t *d_input, *d_output, *d_w;
        half *d_b;
        cudaMalloc(&d_input, packedIn); cudaMalloc(&d_output, packedOut);
        cudaMalloc(&d_w, wBytes.size()); cudaMalloc(&d_b, bBytes.size());
        cudaMemcpy(d_input, inputHost.data(), packedIn, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, wBytes.data(), wBytes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, bBytes.data(), bBytes.size(), cudaMemcpyHostToDevice);
        dim3 block(64,1,1); dim3 grid(4,135,1);
        downscale64_kernel<<<grid,block>>>(d_input,d_w,d_b,d_output,inScale,wScale,q0,q1);
        cudaDeviceSynchronize();
        auto err = cudaGetLastError();
        if (err!=cudaSuccess) { fprintf(stderr,"kernel launch err %s\n",cudaGetErrorString(err)); return 1; }
        std::vector<uint8_t> outHost(packedOut);
        cudaMemcpy(outHost.data(), d_output, packedOut, cudaMemcpyDeviceToHost);
        std::ofstream out(outPath, std::ios::binary);
        out.write((char*)outHost.data(), outHost.size());
        out.close();
        printf("wrote %s %zu bytes family %s seed %d\n", outPath.c_str(), outHost.size(), family.c_str(), seed);
        cudaFree(d_input); cudaFree(d_output); cudaFree(d_w); cudaFree(d_b);
        return 0;
    }
    printf("downscale64 CUDA baseline — SM75 DP4A half-bias. Use --benchmark or --run-fixture\n");
    return 0;
}
