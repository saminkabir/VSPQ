/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/vspq/kernels.h>

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <limits>

#include <faiss/impl/FaissAssert.h>

// The AVX512 level of Faiss does not include VBMI: it is enabled only for the
// functions that need it, that are called after a runtime check.
#if defined(__GNUC__) || defined(__clang__)
#define FAISS_VSPQ_VBMI
#define TARGET_VBMI __attribute__((target("avx512vbmi")))
#endif

namespace faiss::vspq_kernels {

// defined in kernels-avx2.cpp
template <>
void accumulate<SIMDLevel::AVX2>(
        size_t n,
        const uint8_t* codes,
        size_t code_size,
        const uint32_t* ofs,
        const float* table,
        size_t m0,
        size_t m1,
        float* dis);

/// Processing 8 or 16 vectors at a time, with or without gather instructions,
/// is slower: the time is spent in the loads from the tables.
template <>
void accumulate<SIMDLevel::AVX512>(
        size_t n,
        const uint8_t* codes,
        size_t code_size,
        const uint32_t* ofs,
        const float* table,
        size_t m0,
        size_t m1,
        float* dis) {
    accumulate<SIMDLevel::AVX2>(n, codes, code_size, ofs, table, m0, m1, dis);
}

template <>
size_t filter<SIMDLevel::AVX512>(
        size_t n,
        uint32_t* ofs,
        float* dis,
        float threshold) {
    const __m512 thr = _mm512_set1_ps(threshold);
    size_t n2 = 0;
    for (size_t j = 0; j < n; j += 16) {
        const __mmask16 valid =
                n - j >= 16 ? 0xffff : __mmask16((1u << (n - j)) - 1);
        __m512 d = _mm512_maskz_loadu_ps(valid, dis + j);
        const __mmask16 keep =
                _mm512_mask_cmp_ps_mask(valid, d, thr, _CMP_LT_OQ);
        if (keep == 0) {
            continue;
        }
        const unsigned nk = _mm_popcnt_u32(keep);
        const __mmask16 out = __mmask16((1u << nk) - 1);
        __m512i o = _mm512_maskz_loadu_epi32(valid, ofs + j);
        _mm512_mask_storeu_ps(dis + n2, out, _mm512_maskz_compress_ps(keep, d));
        _mm512_mask_storeu_epi32(
                ofs + n2, out, _mm512_maskz_compress_epi32(keep, o));
        n2 += nk;
    }
    return n2;
}

template <>
void l2_table<SIMDLevel::AVX512>(
        size_t w,
        size_t K,
        const float* x,
        const float* ct,
        float* dis) {
    for (size_t i = 0; i < K; i += 16) {
        const __mmask16 valid =
                K - i >= 16 ? 0xffff : __mmask16((1u << (K - i)) - 1);
        __m512 d = _mm512_setzero_ps();
        for (size_t j = 0; j < w; j++) {
            __m512 t = _mm512_sub_ps(
                    _mm512_set1_ps(x[j]),
                    _mm512_maskz_loadu_ps(valid, ct + j * K + i));
            d = _mm512_fmadd_ps(t, t, d);
        }
        _mm512_mask_storeu_ps(dis + i, valid, d);
    }
}

template <>
size_t nearest<SIMDLevel::AVX512>(
        size_t w,
        size_t K,
        const float* x,
        const float* ct,
        float* min_dis) {
    const float inf = std::numeric_limits<float>::infinity();
    __m512 lane_min = _mm512_set1_ps(inf);
    __m512i lane_i = _mm512_setzero_si512();
    __m512i ids = _mm512_setr_epi32(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i sixteen = _mm512_set1_epi32(16);
    auto update = [&](__m512 d, __mmask16 valid) {
        const __mmask16 lt =
                _mm512_mask_cmp_ps_mask(valid, d, lane_min, _CMP_LT_OQ);
        lane_min = _mm512_mask_mov_ps(lane_min, lt, d);
        lane_i = _mm512_mask_mov_epi32(lane_i, lt, ids);
        ids = _mm512_add_epi32(ids, sixteen);
    };
    size_t i = 0;
    for (; i + 64 <= K; i += 64) {
        __m512 d0 = _mm512_setzero_ps(), d1 = d0, d2 = d0, d3 = d0;
        for (size_t j = 0; j < w; j++) {
            const __m512 xj = _mm512_set1_ps(x[j]);
            const float* c = ct + j * K + i;
            __m512 t0 = _mm512_sub_ps(xj, _mm512_loadu_ps(c));
            __m512 t1 = _mm512_sub_ps(xj, _mm512_loadu_ps(c + 16));
            __m512 t2 = _mm512_sub_ps(xj, _mm512_loadu_ps(c + 32));
            __m512 t3 = _mm512_sub_ps(xj, _mm512_loadu_ps(c + 48));
            d0 = _mm512_fmadd_ps(t0, t0, d0);
            d1 = _mm512_fmadd_ps(t1, t1, d1);
            d2 = _mm512_fmadd_ps(t2, t2, d2);
            d3 = _mm512_fmadd_ps(t3, t3, d3);
        }
        update(d0, 0xffff);
        update(d1, 0xffff);
        update(d2, 0xffff);
        update(d3, 0xffff);
    }
    for (; i < K; i += 16) {
        const __mmask16 valid =
                K - i >= 16 ? 0xffff : __mmask16((1u << (K - i)) - 1);
        __m512 d = _mm512_setzero_ps();
        for (size_t j = 0; j < w; j++) {
            __m512 t = _mm512_sub_ps(
                    _mm512_set1_ps(x[j]),
                    _mm512_maskz_loadu_ps(valid, ct + j * K + i));
            d = _mm512_fmadd_ps(t, t, d);
        }
        update(d, valid);
    }
    const float best = _mm512_reduce_min_ps(lane_min);
    *min_dis = best;
    if (!(best < inf)) {
        return 0;
    }
    const __mmask16 eq =
            _mm512_cmp_ps_mask(lane_min, _mm512_set1_ps(best), _CMP_EQ_OQ);
    return _mm512_mask_reduce_min_epu32(eq, lane_i);
}

#ifdef FAISS_VSPQ_VBMI

template <>
bool has_bound_filter<SIMDLevel::AVX512>() {
    static const bool has_vbmi = __builtin_cpu_supports("avx512vbmi");
    return has_vbmi;
}

namespace {

/// transpose 64 rows of 16 bytes to 16 rows of 64 bytes
inline void transpose_64x16(const uint8_t* x, size_t stride, __m512i* out) {
    __m512i a[16], b[16];
    auto load = [&](size_t i) {
        return _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(x + i * stride));
    };
    for (size_t i = 0; i < 16; i++) {
        __m512i v = _mm512_castsi128_si512(load(i));
        v = _mm512_inserti32x4(v, load(i + 16), 1);
        v = _mm512_inserti32x4(v, load(i + 32), 2);
        a[i] = _mm512_inserti32x4(v, load(i + 48), 3);
    }
    for (int round = 0; round < 4; round++) {
        for (size_t i = 0; i < 8; i++) {
            b[2 * i] = _mm512_unpacklo_epi8(a[i], a[i + 8]);
            b[2 * i + 1] = _mm512_unpackhi_epi8(a[i], a[i + 8]);
        }
        memcpy(a, b, sizeof(a));
    }
    memcpy(out, a, sizeof(a));
}

} // namespace

template <>
TARGET_VBMI size_t bound_filter<SIMDLevel::AVX512>(
        size_t n,
        const uint8_t* codes,
        size_t nt,
        const uint8_t* table,
        uint16_t thr,
        uint32_t* ofs) {
    const __m512i vthr = _mm512_set1_epi16(static_cast<short>(thr));
    const __m512i low_bytes = _mm512_set1_epi16(255);
    size_t n2 = 0;
    for (size_t i0 = 0; i0 < n; i0 += 64) {
        // sums for the even and odd vectors
        __m512i even = _mm512_setzero_si512(), odd = even;
        __mmask32 keep_even = 0, keep_odd = 0;
        for (size_t m0 = 0; m0 < nt; m0 += 16) {
            __m512i c[16];
            transpose_64x16(codes + i0 * nt + m0, nt, c);
            const size_t nm = std::min(size_t(16), nt - m0);
            for (size_t m = 0; m < nm; m++) {
                const uint8_t* t = table + (m0 + m) * 256;
                // the permutations use the 7 low bits, the sign bit selects
                __m512i lo = _mm512_permutex2var_epi8(
                        _mm512_loadu_si512(t),
                        c[m],
                        _mm512_loadu_si512(t + 64));
                __m512i hi = _mm512_permutex2var_epi8(
                        _mm512_loadu_si512(t + 128),
                        c[m],
                        _mm512_loadu_si512(t + 192));
                __m512i v = _mm512_mask_blend_epi8(
                        _mm512_movepi8_mask(c[m]), lo, hi);
                even = _mm512_adds_epu16(even, _mm512_and_si512(v, low_bytes));
                odd = _mm512_adds_epu16(odd, _mm512_srli_epi16(v, 8));
            }
            keep_even = _mm512_cmplt_epu16_mask(even, vthr);
            keep_odd = _mm512_cmplt_epu16_mask(odd, vthr);
            if (keep_even == 0 && keep_odd == 0) {
                break;
            }
        }
        while (keep_even | keep_odd) {
            // next vector, in order
            const uint32_t e =
                    keep_even ? 2 * __builtin_ctz(keep_even) : uint32_t(64);
            const uint32_t o =
                    keep_odd ? 2 * __builtin_ctz(keep_odd) + 1 : uint32_t(64);
            if (e < o) {
                ofs[n2++] = static_cast<uint32_t>(i0) + e;
                keep_even &= keep_even - 1;
            } else {
                ofs[n2++] = static_cast<uint32_t>(i0) + o;
                keep_odd &= keep_odd - 1;
            }
        }
    }
    return n2;
}

#else

template <>
bool has_bound_filter<SIMDLevel::AVX512>() {
    return false;
}

template <>
size_t bound_filter<SIMDLevel::AVX512>(
        size_t,
        const uint8_t*,
        size_t,
        const uint8_t*,
        uint16_t,
        uint32_t*) {
    FAISS_THROW_MSG("needs AVX-512 VBMI");
}

#endif

} // namespace faiss::vspq_kernels
