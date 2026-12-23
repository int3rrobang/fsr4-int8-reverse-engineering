// SPDX-License-Identifier: MIT
// Minimal clean-room byte-address storage wrappers used by the ml2code tensor
// declarations. Only BufferStorage and RWBufferStorage are needed by the
// clean-room kernels; no groupshared scratch is declared here.
#pragma once

struct BufferStorage
{
    ByteAddressBuffer buffer;

    uint Load1(uint byteOffset) { return buffer.Load(byteOffset); }
    uint2 Load2(uint byteOffset) { return buffer.Load2(byteOffset); }
    uint3 Load3(uint byteOffset) { return buffer.Load3(byteOffset); }
    uint4 Load4(uint byteOffset) { return buffer.Load4(byteOffset); }
};

struct RWBufferStorage
{
    RWByteAddressBuffer buffer;

    void Store1(uint byteOffset, uint v) { buffer.Store(byteOffset, v); }
    void Store2(uint byteOffset, uint2 v) { buffer.Store2(byteOffset, v); }
    void Store3(uint byteOffset, uint3 v) { buffer.Store3(byteOffset, v); }
    void Store4(uint byteOffset, uint4 v) { buffer.Store4(byteOffset, v); }

    uint Load1(uint byteOffset) { return buffer.Load(byteOffset); }
    uint2 Load2(uint byteOffset) { return buffer.Load2(byteOffset); }
    uint3 Load3(uint byteOffset) { return buffer.Load3(byteOffset); }
    uint4 Load4(uint byteOffset) { return buffer.Load4(byteOffset); }
};
