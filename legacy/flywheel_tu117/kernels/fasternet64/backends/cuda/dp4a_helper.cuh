// Trusted DP4A helper abstraction for TU117 SM75
// Presents future agents with `dp4a_i8x4(a,b,acc)` without packing syntax.
#pragma once
#include <cuda_runtime.h>

__device__ __forceinline__ int dp4a_i8x4(unsigned int a, unsigned int b, int c) {
    return __dp4a((int)a, (int)b, c);
}
__device__ __forceinline__ int4 unpack_s8x4(unsigned int packed) {
    int4 r;
    r.x = (int)((signed char)(packed & 0xFF));
    r.y = (int)((signed char)((packed>>8) & 0xFF));
    r.z = (int)((signed char)((packed>>16) & 0xFF));
    r.w = (int)((signed char)((packed>>24) & 0xFF));
    return r;
}
__device__ __forceinline__ unsigned int pack_clamp_s8(int4 v) {
    auto clamp = [](int x)->unsigned int { return (unsigned int)(x < -128 ? -128 : (x > 127 ? 127 : x)) & 0xFF; };
    return clamp(v.x) | (clamp(v.y)<<8) | (clamp(v.z)<<16) | (clamp(v.w)<<24);
}
