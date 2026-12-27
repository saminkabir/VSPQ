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

/** Kernels of IndexVSPQ and VariableSubspaceQuantizer.
 *
 * Each level is in its own file (kernels-*.cpp), all give the same results.
 */
namespace faiss::vspq_kernels {

/******************************************************
 * Distances from a vector x to the K centroids of a subspace of width w.
 *
 * The centroids are transposed: component j of centroid i is at ct[j * K + i].
 * Subspaces are narrow, so it is faster to process several centroids at a time
 * than several components.
 ******************************************************/

/// squared L2 distances to all the centroids
template <SIMDLevel SL>
void l2_table(size_t w, size_t K, const float* x, const float* ct, float* dis);

/// index of the nearest centroid (the first one if there are ties)
template <SIMDLevel SL>
size_t nearest(
        size_t w,
        size_t K,
        const float* x,
        const float* ct,
        float* min_dis);

/******************************************************
 * Early-stopping scan, see IndexVSPQ.cpp.
 *
 * The kernels process a list of n vectors: vector j has its code at
 * codes + ofs[j] * code_size, and its partial distance in dis[j]. Look-up
 * tables have 256 entries, one table per code byte.
 ******************************************************/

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

/** Reject vectors with look-up tables quantized to 8 bits, held in registers.
 *
 * Needs the byte permutations of AVX-512 VBMI (Ice Lake, Zen 4 and later).
 * This is checked at runtime, bound_filter must not be called without it.
 *
 * @param n      nb of vectors, multiple of 64. Up to 15 bytes are read after
 *               the last code
 * @param nt     nb of tables = code_size
 * @param table  quantized tables, size nt * 256
 * @param thr    keep the vectors whose sum is < thr
 * @param ofs    output: indices of the vectors to keep, size n
 * @return       nb of vectors to keep
 */
template <SIMDLevel SL>
size_t bound_filter(
        size_t n,
        const uint8_t* codes,
        size_t nt,
        const uint8_t* table,
        uint16_t thr,
        uint32_t* ofs);

/// can bound_filter be used?
template <SIMDLevel SL>
bool has_bound_filter() {
    return false;
}

#ifdef __x86_64__
template <>
bool has_bound_filter<SIMDLevel::AVX512>();
#endif

} // namespace faiss::vspq_kernels
