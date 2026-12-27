/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <faiss/utils/simd_levels.h>

/** Kernels of the early-stopping scan of IndexVSPQ, see IndexVSPQ.cpp.
 *
 * They process a list of n vectors: vector j has its code at
 * codes + ofs[j] * code_size, and its partial distance in dis[j]. Look-up
 * tables have 256 entries, one table per code byte.
 *
 * Each level is in its own file (kernels-*.cpp), all give the same results.
 */
namespace faiss::vspq_kernels {

/// add look-up tables m0..m1-1 to the partial distances
template <SIMDLevel SL>
void accumulate(
        size_t n,
        const uint8_t* codes,
        size_t code_size,
        const uint32_t* ofs,
        const float* table,
        size_t m0,
        size_t m1,
        float* dis);

/// keep only the vectors with dis < threshold, in the same order. Returns how
/// many there are.
template <SIMDLevel SL>
size_t filter(size_t n, uint32_t* ofs, float* dis, float threshold);

} // namespace faiss::vspq_kernels
