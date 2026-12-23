// SPDX-License-Identifier: MIT
// Minimal clean-room tensor declarations for half data. See sdk_shim/README.md.
#pragma once

#include "ml2code_runtime/globals.hlsli"
#include "ml2code_runtime/storage.hlsli"

ML2C_DECL_TENSOR(Tensor1h, 1)
ML2C_DECL_TENSOR(Tensor2h, 2)
ML2C_DECL_TENSOR(Tensor3h, 3)
ML2C_DECL_TENSOR(Tensor4h, 4)
ML2C_DECL_TENSOR(Tensor3h_NHWC, 3)
ML2C_DECL_TENSOR(Tensor4h_NHWC, 4)
ML2C_DECL_TENSOR(Tensor4h_HWCN, 4)
ML2C_DECL_TENSOR(Tensor4h_HWNC, 4)
ML2C_DECL_TENSOR(Tensor4h_HNWC, 4)

template<typename S>
half2 Load2hAOffset(Tensor3h<S> t, uint offset)
{
    return Unpack2h(t.storage.Load1(offset));
}

template<typename S>
half2 Load2hA(Tensor3h<S> t, int3 p)
{
    const uint byteAddress = t.OffsetOf(p);
    ML2C_POISON_ON_UNALIGNED_READS_H(byteAddress);
    return Load2hAOffset(t, byteAddress);
}

template<typename S>
half4 Load4hAOffset(Tensor3h<S> t, uint offset)
{
    return Unpack4h(t.storage.Load2(offset));
}

template<typename S>
half4 Load4hA(Tensor3h<S> t, int3 p)
{
    const uint byteAddress = t.OffsetOf(p);
    ML2C_POISON_ON_UNALIGNED_READS_H(byteAddress);
    return Load4hAOffset(t, byteAddress);
}

template<typename S>
void Store2hAOffset(Tensor3h<S> t, uint offset, half2 v)
{
    t.storage.Store1(offset, Pack2h(v));
}

template<typename S>
void Store2hA(Tensor3h<S> t, int3 p, half2 v)
{
    uint byteAddress = t.OffsetOf(p);
    ML2C_POISON_ON_UNALIGNED_WRITES_H(byteAddress, v);
    Store2hAOffset(t, byteAddress, v);
}

template<typename S>
void Store4hAOffset(Tensor3h<S> t, uint offset, half4 v)
{
    t.storage.Store2(offset, Pack4h(v));
}

template<typename S>
void Store4hA(Tensor3h<S> t, int3 p, half4 v)
{
    uint byteAddress = t.OffsetOf(p);
    ML2C_POISON_ON_UNALIGNED_WRITES_H(byteAddress, v);
    Store4hAOffset(t, byteAddress, v);
}
