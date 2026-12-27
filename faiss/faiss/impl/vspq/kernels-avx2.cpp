/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/vspq/kernels.h>

#include <immintrin.h>

#include <array>
#include <limits>

#include <faiss/impl/FaissAssert.h>

namespace faiss::vspq_kernels {

namespace {

/// 4 vectors at a time. The table entries are read with separate loads, that
/// are as fast as or faster than gather instructions, very slow on some CPUs.
/// M > 0: nb of tables known at compile time.
template <size_t M>
void accumulate_avx2(
        size_t n,
        const uint8_t* codes,
        size_t code_size,
        const uint32_t* ofs,
        const float* tab0,
        size_t nm,
        float* dis) {
    if constexpr (M > 0) {
        nm = M;
    }
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint8_t* c0 = codes + ofs[i] * code_size;
        const uint8_t* c1 = codes + ofs[i + 1] * code_size;
        const uint8_t* c2 = codes + ofs[i + 2] * code_size;
        const uint8_t* c3 = codes + ofs[i + 3] * code_size;
        __m128 d = _mm_loadu_ps(dis + i);
        const float* tab = tab0;
        for (size_t m = 0; m < nm; m++, tab += 256) {
            d = _mm_add_ps(
                    d,
                    _mm_setr_ps(
                            tab[c0[m]], tab[c1[m]], tab[c2[m]], tab[c3[m]]));
        }
        _mm_storeu_ps(dis + i, d);
    }
    for (; i < n; i++) {
        const uint8_t* c = codes + ofs[i] * code_size;
        const float* tab = tab0;
        float d = dis[i];
        for (size_t m = 0; m < nm; m++, tab += 256) {
            d += tab[c[m]];
        }
        dis[i] = d;
    }
}

/// permutations that move the selected elements to the front: for bit mask i,
/// entry i has the indices of the bits that are set
constexpr std::array<std::array<uint8_t, 8>, 256> make_compaction_table() {
    std::array<std::array<uint8_t, 8>, 256> table{};
    for (size_t mask = 0; mask < 256; mask++) {
        size_t k = 0;
        for (uint8_t bit = 0; bit < 8; bit++) {
            if ((mask >> bit) & 1) {
                table[mask][k++] = bit;
            }
        }
    }
    return table;
}

constexpr auto compaction_table = make_compaction_table();

} // namespace

template <>
void accumulate<SIMDLevel::AVX2>(
        size_t n,
        const uint8_t* codes,
        size_t code_size,
        const uint32_t* ofs,
        const float* table,
        size_t m0,
        size_t m1,
        float* dis) {
    const size_t nm = m1 - m0;
    auto fn = nm == 8 ? accumulate_avx2<8>
            : nm == 4 ? accumulate_avx2<4>
                      : accumulate_avx2<0>;
    fn(n, codes + m0, code_size, ofs, table + m0 * 256, nm, dis);
}

template <>
size_t filter<SIMDLevel::AVX2>(
        size_t n,
        uint32_t* ofs,
        float* dis,
        float threshold) {
    const __m256 thr = _mm256_set1_ps(threshold);
    size_t j = 0, n2 = 0;
    // n2 <= j, so the stores do not overwrite elements that are still to read
    for (; j + 8 <= n; j += 8) {
        __m256 d = _mm256_loadu_ps(dis + j);
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(d, thr, _CMP_LT_OQ));
        if (mask == 0) {
            continue;
        }
        __m256i o =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ofs + j));
        __m256i perm = _mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(
                        compaction_table[mask].data())));
        _mm256_storeu_ps(dis + n2, _mm256_permutevar8x32_ps(d, perm));
        _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(ofs + n2),
                _mm256_permutevar8x32_epi32(o, perm));
        n2 += _mm_popcnt_u32(mask);
    }
    for (; j < n; j++) {
        const float d = dis[j];
        ofs[n2] = ofs[j];
        dis[n2] = d;
        n2 += d < threshold;
    }
    return n2;
}

template <>
void l2_table<SIMDLevel::AVX2>(
        size_t w,
        size_t K,
        const float* x,
        const float* ct,
        float* dis) {
    size_t i = 0;
    for (; i + 32 <= K; i += 32) {
        __m256 d0 = _mm256_setzero_ps(), d1 = d0, d2 = d0, d3 = d0;
        for (size_t j = 0; j < w; j++) {
            const __m256 xj = _mm256_set1_ps(x[j]);
            const float* c = ct + j * K + i;
            __m256 t0 = _mm256_sub_ps(xj, _mm256_loadu_ps(c));
            __m256 t1 = _mm256_sub_ps(xj, _mm256_loadu_ps(c + 8));
            __m256 t2 = _mm256_sub_ps(xj, _mm256_loadu_ps(c + 16));
            __m256 t3 = _mm256_sub_ps(xj, _mm256_loadu_ps(c + 24));
            d0 = _mm256_fmadd_ps(t0, t0, d0);
            d1 = _mm256_fmadd_ps(t1, t1, d1);
            d2 = _mm256_fmadd_ps(t2, t2, d2);
            d3 = _mm256_fmadd_ps(t3, t3, d3);
        }
        _mm256_storeu_ps(dis + i, d0);
        _mm256_storeu_ps(dis + i + 8, d1);
        _mm256_storeu_ps(dis + i + 16, d2);
        _mm256_storeu_ps(dis + i + 24, d3);
    }
    for (; i < K; i++) {
        float d = 0;
        for (size_t j = 0; j < w; j++) {
            const float t = x[j] - ct[j * K + i];
            d += t * t;
        }
        dis[i] = d;
    }
}

template <>
size_t nearest<SIMDLevel::AVX2>(
        size_t w,
        size_t K,
        const float* x,
        const float* ct,
        float* min_dis) {
    float best = std::numeric_limits<float>::infinity();
    size_t best_i = 0;
    size_t i = 0;
    if (K >= 32) {
        // each lane keeps its own minimum
        __m256 lane_min = _mm256_set1_ps(best);
        __m256i lane_i = _mm256_setzero_si256();
        __m256i ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i eight = _mm256_set1_epi32(8);
        for (; i + 32 <= K; i += 32) {
            __m256 d[4] = {
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps(),
                    _mm256_setzero_ps()};
            for (size_t j = 0; j < w; j++) {
                const __m256 xj = _mm256_set1_ps(x[j]);
                const float* c = ct + j * K + i;
                __m256 t0 = _mm256_sub_ps(xj, _mm256_loadu_ps(c));
                __m256 t1 = _mm256_sub_ps(xj, _mm256_loadu_ps(c + 8));
                __m256 t2 = _mm256_sub_ps(xj, _mm256_loadu_ps(c + 16));
                __m256 t3 = _mm256_sub_ps(xj, _mm256_loadu_ps(c + 24));
                d[0] = _mm256_fmadd_ps(t0, t0, d[0]);
                d[1] = _mm256_fmadd_ps(t1, t1, d[1]);
                d[2] = _mm256_fmadd_ps(t2, t2, d[2]);
                d[3] = _mm256_fmadd_ps(t3, t3, d[3]);
            }
            for (size_t l = 0; l < 4; l++) {
                __m256 lt = _mm256_cmp_ps(d[l], lane_min, _CMP_LT_OQ);
                lane_min = _mm256_blendv_ps(lane_min, d[l], lt);
                lane_i = _mm256_blendv_epi8(
                        lane_i, ids, _mm256_castps_si256(lt));
                ids = _mm256_add_epi32(ids, eight);
            }
        }
        alignas(32) float m[8];
        alignas(32) uint32_t mi[8];
        _mm256_store_ps(m, lane_min);
        _mm256_store_si256(reinterpret_cast<__m256i*>(mi), lane_i);
        for (size_t l = 0; l < 8; l++) {
            if (m[l] < best || (m[l] == best && mi[l] < best_i)) {
                best = m[l];
                best_i = mi[l];
            }
        }
    }
    for (; i < K; i++) {
        float d = 0;
        for (size_t j = 0; j < w; j++) {
            const float t = x[j] - ct[j * K + i];
            d += t * t;
        }
        if (d < best) {
            best = d;
            best_i = i;
        }
    }
    *min_dis = best;
    return best_i;
}

template <>
size_t bound_filter<SIMDLevel::AVX2>(
        size_t,
        const uint8_t*,
        size_t,
        const uint8_t*,
        uint16_t,
        uint32_t*) {
    FAISS_THROW_MSG("not implemented at this SIMD level");
}

} // namespace faiss::vspq_kernels
