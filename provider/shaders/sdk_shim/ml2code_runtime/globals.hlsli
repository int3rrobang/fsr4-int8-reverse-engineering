// SPDX-License-Identifier: MIT
// Minimal clean-room subset of the ml2code runtime tensor declarations and
// half/int8 pack helpers. See sdk_shim/README.md for why this exists.
#pragma once

#include "ml2code_runtime/config.hlsli"

#define ML2C_DECL_TENSOR(name, rank) \
    template<typename Storage> \
    struct name \
    { \
        uint##rank logicalSize; \
        int##rank threadGroupSliceStart; \
        uint##rank threadGroupSliceSize; \
        uint##rank storageSize; \
        uint##rank storageByteStrides; \
        uint##rank paddingBegin; \
        uint##rank paddingEnd; \
        uint threadGroupStorageByteOffset; \
        Storage storage; \
        uint OffsetOf(uint##rank p) { \
            return dot(storageByteStrides, p + paddingBegin - threadGroupSliceStart) + threadGroupStorageByteOffset; \
        } \
    };

#define ML2C_DECL_QUANTIZED_TENSOR(name, rank) \
    template<typename Storage> \
    struct name \
    { \
        uint##rank logicalSize; \
        int##rank threadGroupSliceStart; \
        uint##rank threadGroupSliceSize; \
        uint##rank storageSize; \
        uint##rank storageByteStrides; \
        uint##rank paddingBegin; \
        uint##rank paddingEnd; \
        uint threadGroupStorageByteOffset; \
        float quantizationScale; \
        Storage storage; \
        uint OffsetOf(uint##rank p) { \
            return dot(storageByteStrides, p + paddingBegin - threadGroupSliceStart) + threadGroupStorageByteOffset; \
        } \
    };

float1 Unpack1f(uint1 v) { return asfloat(v); }
float2 Unpack2f(uint2 v) { return asfloat(v); }
float3 Unpack3f(uint3 v) { return asfloat(v); }
float4 Unpack4f(uint4 v) { return asfloat(v); }

uint1 Pack1f(float1 v) { return asuint(v); }
uint2 Pack2f(float2 v) { return asuint(v); }
uint3 Pack3f(float3 v) { return asuint(v); }
uint4 Pack4f(float4 v) { return asuint(v); }

half Unpack1h(uint a) { return half(f16tof32(a)); }
half2 Unpack2h(uint a) { return half2(f16tof32(uint2(a & 0xFFFF, a >> 16))); }
half2 Unpack2h(uint a, uint b) { return half2(f16tof32(a), f16tof32(b)); }
half4 Unpack4h(uint2 v) { return half4(Unpack2h(v.x), Unpack2h(v.y)); }

uint Pack2h(half2 v) { return uint(f32tof16(v.x) | (f32tof16(v.y) << 16)); }
uint2 Pack4h(half4 v) { return uint2(Pack2h(v.xy), Pack2h(v.zw)); }

uint Pack4u8(float4 vs) {
    return uint(vs.x)
        | (uint(vs.y) << 8)
        | (uint(vs.z) << 16)
        | (uint(vs.w) << 24);
}

bool IsDWordAligned(uint p) { return (p & 0x3) == 0; }
bool IsAligned(uint p, uint alignment) { return (p % alignment) == 0; }
uint AlignDownToDWord(uint p) { return p & ~3; }

template<typename Tensor, typename PosType>
bool InsideSlice(Tensor t, PosType p)
{
#if ML2C_ENABLE_SLICE_BOUNDS
    return all(and(p >= t.threadGroupSliceStart, p < t.threadGroupSliceStart + t.threadGroupSliceSize));
#else
    return true;
#endif
}

template<typename Tensor, typename PosType>
bool InsideTensor(Tensor t, PosType p)
{
    return all(and(p >= 0, p < t.logicalSize));
}

template<typename Tensor, typename PosType>
bool ValidPosition(Tensor t, PosType p)
{
    return InsideSlice(t, p) && InsideTensor(t, p);
}
