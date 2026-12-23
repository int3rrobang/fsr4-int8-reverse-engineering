// SPDX-License-Identifier: MIT
// Minimal clean-room tensor declarations for int8 data. See sdk_shim/README.md.
#pragma once

#include "ml2code_runtime/globals.hlsli"
#include "ml2code_runtime/storage.hlsli"

ML2C_DECL_TENSOR(Tensor1i8, 1)
ML2C_DECL_TENSOR(Tensor3i8_NHWC, 3)
ML2C_DECL_TENSOR(Tensor4i8_NHWC, 4)
ML2C_DECL_QUANTIZED_TENSOR(QuantizedTensor3i8_NHWC, 3)
ML2C_DECL_QUANTIZED_TENSOR(QuantizedTensor4i8_NHWC, 4)
ML2C_DECL_QUANTIZED_TENSOR(QuantizedTensor4i8_HWCN, 4)
ML2C_DECL_QUANTIZED_TENSOR(QuantizedTensor4i8_HWNC, 4)

template<typename S>
int8_t4_packed Load4i8A(Tensor3i8_NHWC<S> t, int3 p)
{
    uint byteAddress = t.OffsetOf(p);
    ML2C_POISON_ON_UNALIGNED_READS_I8(byteAddress);
    return (int8_t4_packed)t.storage.Load1(byteAddress);
}

template<typename S>
int8_t4_packed Load4i8A(QuantizedTensor3i8_NHWC<S> t, int3 p)
{
    uint byteAddress = t.OffsetOf(p);
    ML2C_POISON_ON_UNALIGNED_READS_I8(byteAddress);
    return (int8_t4_packed)t.storage.Load1(byteAddress);
}

template<typename S>
void Store4i8A(Tensor3i8_NHWC<S> t, int3 p, int8_t4_packed packed)
{
    uint byteAddress = t.OffsetOf(p);
    ML2C_POISON_ON_UNALIGNED_WRITES_I8(byteAddress, packed);
    t.storage.Store1(byteAddress, packed);
}

template<typename S>
void Store4i8A(QuantizedTensor3i8_NHWC<S> t, int3 p, int8_t4_packed packed)
{
    uint byteAddress = t.OffsetOf(p);
    ML2C_POISON_ON_UNALIGNED_WRITES_I8(byteAddress, packed);
    t.storage.Store1(byteAddress, packed);
}
