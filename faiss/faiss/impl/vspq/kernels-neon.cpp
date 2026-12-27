/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/vspq/kernels.h>

/* On Apple CPUs, the generic kernels are as fast as NEON intrinsics for
 * accumulate, and about 20% faster for the whole scan than a filter that tests
 * 4 vectors at a time: NEON has no equivalent of movemask + permutevar8x32.
 */
namespace faiss::vspq_kernels {

// defined in kernels-generic.cpp
template <>
void accumulate<SIMDLevel::NONE>(
        size_t n,
        const uint8_t* codes,
        size_t code_size,
        const uint32_t* ofs,
        const float* table,
        size_t m0,
        size_t m1,
        float* dis);

template <>
size_t filter<SIMDLevel::NONE>(
        size_t n,
        uint32_t* ofs,
        float* dis,
        float threshold);

template <>
void accumulate<SIMDLevel::ARM_NEON>(
        size_t n,
        const uint8_t* codes,
        size_t code_size,
        const uint32_t* ofs,
        const float* table,
        size_t m0,
        size_t m1,
        float* dis) {
    accumulate<SIMDLevel::NONE>(n, codes, code_size, ofs, table, m0, m1, dis);
}

template <>
size_t filter<SIMDLevel::ARM_NEON>(
        size_t n,
        uint32_t* ofs,
        float* dis,
        float threshold) {
    return filter<SIMDLevel::NONE>(n, ofs, dis, threshold);
}

} // namespace faiss::vspq_kernels
