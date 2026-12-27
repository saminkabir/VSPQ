/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/vspq/kernels.h>

namespace faiss::vspq_kernels {

template <>
void accumulate<SIMDLevel::NONE>(
        size_t n,
        const uint8_t* codes,
        size_t code_size,
        const uint32_t* ofs,
        const float* table,
        size_t m0,
        size_t m1,
        float* dis) {
    const float* tab0 = table + m0 * 256;
    size_t i = 0;
    // independent sums, to not wait for the latency of the additions
    for (; i + 4 <= n; i += 4) {
        const uint8_t* c0 = codes + ofs[i] * code_size;
        const uint8_t* c1 = codes + ofs[i + 1] * code_size;
        const uint8_t* c2 = codes + ofs[i + 2] * code_size;
        const uint8_t* c3 = codes + ofs[i + 3] * code_size;
        float d0 = dis[i], d1 = dis[i + 1], d2 = dis[i + 2], d3 = dis[i + 3];
        const float* tab = tab0;
        for (size_t m = m0; m < m1; m++, tab += 256) {
            d0 += tab[c0[m]];
            d1 += tab[c1[m]];
            d2 += tab[c2[m]];
            d3 += tab[c3[m]];
        }
        dis[i] = d0;
        dis[i + 1] = d1;
        dis[i + 2] = d2;
        dis[i + 3] = d3;
    }
    for (; i < n; i++) {
        const uint8_t* c = codes + ofs[i] * code_size;
        const float* tab = tab0;
        for (size_t m = m0; m < m1; m++, tab += 256) {
            dis[i] += tab[c[m]];
        }
    }
}

template <>
size_t filter<SIMDLevel::NONE>(
        size_t n,
        uint32_t* ofs,
        float* dis,
        float threshold) {
    size_t n2 = 0;
    for (size_t j = 0; j < n; j++) {
        const float d = dis[j];
        ofs[n2] = ofs[j];
        dis[n2] = d;
        n2 += d < threshold;
    }
    return n2;
}

} // namespace faiss::vspq_kernels
