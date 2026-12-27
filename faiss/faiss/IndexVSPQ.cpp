/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexVSPQ.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <faiss/impl/CodePacker.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/ProductQuantizer.h>
#include <faiss/impl/ResultHandler.h>
// NOLINTNEXTLINE(facebook-hte-InlineHeader)
#include <faiss/impl/pq_code_distance/pq_code_distance-inl.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/impl/vspq/kernels.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/prefetch.h>
#include <faiss/utils/utils.h>

namespace faiss {

IndexVSPQStats indexVSPQ_stats;

IndexVSPQ::IndexVSPQ(
        int d_in,
        size_t M,
        size_t nbits,
        MetricType metric,
        bool two_stage_in,
        size_t coarse_M_in,
        size_t d_coarse_in)
        : IndexFlatCodes(0, d_in, metric),
          vspq(d_in, M, nbits),
          two_stage(two_stage_in),
          M_total(M),
          coarse_M(coarse_M_in),
          d_coarse(d_coarse_in) {
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT,
            "IndexVSPQ supports only L2 and inner product");
    is_trained = false;
    code_size = vspq.code_size;
    if (two_stage) {
        set_split();
    } else {
        FAISS_THROW_IF_NOT_MSG(
                coarse_M == 0 && d_coarse == 0,
                "coarse_M and d_coarse are only for the two-stage variant");
    }
}

IndexVSPQ::IndexVSPQ() {
    is_trained = false;
}

size_t IndexVSPQ::get_coarse_M() const {
    if (coarse_M > 0) {
        return coarse_M;
    }
    // coarse bytes, leave at least one for the residual
    size_t nbytes = std::lround(0.64 * M_total);
    nbytes = std::min(nbytes, std::min(M_total - 1, size_t(d) / 2));
    return 2 * std::max(nbytes, size_t(1));
}

void IndexVSPQ::set_split() {
    FAISS_THROW_IF_NOT_MSG(two_stage, "only for the two-stage variant");
    FAISS_THROW_IF_NOT_MSG(
            vspq.nbits == 8, "the two-stage variant needs nbits = 8");
    FAISS_THROW_IF_NOT_MSG(
            M_total >= 2, "the two-stage variant needs at least 2 bytes");
    const size_t cM = get_coarse_M();
    FAISS_THROW_IF_NOT_FMT(
            cM % 2 == 0 && cM <= size_t(d) && cM / 2 < M_total,
            "coarse_M=%zd should be even, at most d=%d and use less than the "
            "%zd bytes available",
            cM,
            d,
            M_total);
    FAISS_THROW_IF_NOT_FMT(
            d_coarse % cM == 0 && d_coarse <= size_t(d),
            "d_coarse=%zd should be a multiple of coarse_M=%zd and at most "
            "d=%d",
            d_coarse,
            cM,
            d);
    vspq.M = M_total - cM / 2;
    vspq.do_pca = false;
    vspq.set_derived_values();
    code_size = vspq.code_size;
}

namespace {

/// gather the components of the first stage
void gather_coarse(
        const IndexVSPQ& index,
        size_t n,
        const float* y,
        float* yc) {
    const size_t dc = index.coarse_ids.size();
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < dc; j++) {
            yc[i * dc + j] = y[i * index.d + index.coarse_ids[j]];
        }
    }
}

/// add the decoded coarse vectors, multiplied by factor, to y
void add_coarse(
        const IndexVSPQ& index,
        size_t n,
        const uint8_t* coarse_codes,
        float factor,
        float* y) {
    const ProductQuantizer& pq = index.coarse.pq;
    const int* ids = index.coarse_ids.data();
    for (size_t i = 0; i < n; i++) {
        const uint8_t* code = coarse_codes + i * pq.code_size;
        float* yi = y + i * index.d;
        for (size_t m = 0; m < pq.M; m++) {
            const float* c =
                    pq.get_centroids(m, (code[m / 2] >> (4 * (m & 1))) & 15);
            for (size_t j = 0; j < pq.dsub; j++) {
                yi[ids[m * pq.dsub + j]] += factor * c[j];
            }
        }
    }
}

/** Assign components 0..dc-1, sorted by decreasing variance, to M subspaces of
 * size dc / M such that the products of the variances are balanced, see
 * "Optimized product quantization", Ge et al., PAMI 14 (parametric version).
 */
std::vector<int> balanced_allocation(
        const std::vector<float>& variances,
        size_t dc,
        size_t M) {
    const size_t dsub = dc / M;
    const double floor = std::max(double(variances[0]) * 1e-10, 1e-30);
    // relative to the smallest variance, so that the logs are >= 0
    const double ref = std::log(std::max(double(variances[dc - 1]), floor));
    std::vector<double> log_prod(M, 0);
    std::vector<size_t> fill(M, 0);
    std::vector<int> ids(dc);
    for (size_t i = 0; i < dc; i++) {
        size_t best = M;
        for (size_t m = 0; m < M; m++) {
            if (fill[m] < dsub && (best == M || log_prod[m] < log_prod[best])) {
                best = m;
            }
        }
        ids[best * dsub + fill[best]++] = static_cast<int>(i);
        log_prod[best] +=
                std::log(std::max(double(variances[i]), floor)) - ref + 1e-9;
    }
    return ids;
}

/// block size to encode and decode vectors
constexpr idx_t kEncodeBlock = 16384;

/// Encode n rotated vectors in place: y is replaced by the residual
void encode_two_stage(
        const IndexVSPQ& index,
        size_t n,
        float* y,
        float* yc,
        uint8_t* coarse_codes,
        uint8_t* residual_codes) {
    gather_coarse(index, n, y, yc);
    index.coarse.pq.compute_codes(yc, coarse_codes, n);
    add_coarse(index, n, coarse_codes, -1, y);
    index.vspq.compute_codes(y, residual_codes, n);
}

void train_two_stage(IndexVSPQ& index, idx_t n, const float* x) {
    const size_t d = index.d;
    VariableSubspaceQuantizer& vspq = index.vspq;
    index.set_split();
    FAISS_THROW_IF_NOT_FMT(
            size_t(n) >= std::max(d, vspq.ksub),
            "VSPQ needs at least max(d, 2^nbits) = %zd training vectors, "
            "got %zd",
            std::max(d, vspq.ksub),
            size_t(n));

    train_centered_pca(n, d, x, index.mean, index.rotation);

    size_t ns = n;
    const float* xs = fvecs_maybe_subsample(
            d,
            &ns,
            vspq.cp.max_points_per_centroid * vspq.ksub,
            x,
            index.verbose,
            vspq.cp.seed);
    std::unique_ptr<const float[]> del_xs(xs == x ? nullptr : xs);
    std::vector<float> y(ns * d);
    center_and_rotate(ns, xs, index.mean, index.rotation, y.data());
    del_xs.reset();

    std::vector<float> variances(d);
    {
        std::vector<double> sum2(d, 0);
        for (size_t i = 0; i < ns; i++) {
            for (size_t j = 0; j < d; j++) {
                sum2[j] += double(y[i * d + j]) * y[i * d + j];
            }
        }
        for (size_t j = 0; j < d; j++) {
            variances[j] = sum2[j] / ns;
        }
    }

    // first stage
    const size_t cM = index.get_coarse_M();
    size_t dc = index.d_coarse;
    if (dc == 0) {
        double total = 0, sum = 0;
        for (float v : variances) {
            total += v;
        }
        while (dc + cM <= d && (dc == 0 || sum < 0.8 * total)) {
            for (size_t j = 0; j < cM; j++) {
                sum += variances[dc++];
            }
        }
    }
    index.coarse_ids = balanced_allocation(variances, dc, cM);
    index.coarse =
            IndexPQFastScan(static_cast<int>(dc), cM, 4, index.metric_type);
    index.coarse.pq.cp.seed = vspq.cp.seed;
    std::vector<float> yc(ns * dc);
    gather_coarse(index, ns, y.data(), yc.data());
    index.coarse.train(ns, yc.data());

    // second stage, on the residuals
    std::vector<uint8_t> coarse_codes(ns * index.coarse.code_size);
    index.coarse.pq.compute_codes(yc.data(), coarse_codes.data(), ns);
    add_coarse(index, ns, coarse_codes.data(), -1, y.data());
    if (index.verbose) {
        printf("IndexVSPQ: first stage %zd bytes on %zd / %zd components, "
               "second stage %zd bytes\n",
               index.coarse.code_size,
               dc,
               d,
               vspq.code_size);
    }
    vspq.train(ns, y.data());
}

} // anonymous namespace

void IndexVSPQ::train(idx_t n, const float* x) {
    vspq.verbose = vspq.verbose || verbose;
    if (two_stage) {
        FAISS_THROW_IF_NOT_MSG(ntotal == 0, "cannot train a non-empty index");
        train_two_stage(*this, n, x);
    } else {
        vspq.train(n, x);
    }
    is_trained = true;
}

void IndexVSPQ::add(idx_t n, const float* x) {
    if (!two_stage) {
        IndexFlatCodes::add(n, x);
        return;
    }
    FAISS_THROW_IF_NOT(is_trained);
    const size_t bs = std::min(n, kEncodeBlock);
    std::vector<float> y(bs * d), yc(bs * coarse.d);
    std::vector<uint8_t> coarse_codes(bs * coarse.code_size);
    for (idx_t i0 = 0; i0 < n; i0 += kEncodeBlock) {
        const idx_t ni = std::min(n - i0, kEncodeBlock);
        center_and_rotate(ni, x + i0 * d, mean, rotation, y.data());
        codes.resize((ntotal + ni) * code_size);
        encode_two_stage(
                *this,
                ni,
                y.data(),
                yc.data(),
                coarse_codes.data(),
                codes.data() + ntotal * code_size);
        coarse.add(ni, yc.data());
        ntotal += ni;
    }
}

void IndexVSPQ::reset() {
    IndexFlatCodes::reset();
    if (two_stage) {
        coarse.reset();
    }
}

size_t IndexVSPQ::sa_code_size() const {
    return two_stage ? get_coarse_M() / 2 + code_size : code_size;
}

void IndexVSPQ::sa_encode(idx_t n, const float* x, uint8_t* bytes) const {
    FAISS_THROW_IF_NOT(is_trained);
    if (!two_stage) {
        vspq.compute_codes(x, bytes, n);
        return;
    }
    const size_t bs = std::min(n, kEncodeBlock);
    const size_t cs = coarse.code_size;
    std::vector<float> y(bs * d), yc(bs * coarse.d);
    std::vector<uint8_t> c1(bs * cs), c2(bs * code_size);
    for (idx_t i0 = 0; i0 < n; i0 += kEncodeBlock) {
        const idx_t ni = std::min(n - i0, kEncodeBlock);
        center_and_rotate(ni, x + i0 * d, mean, rotation, y.data());
        encode_two_stage(*this, ni, y.data(), yc.data(), c1.data(), c2.data());
        for (idx_t i = 0; i < ni; i++) {
            uint8_t* out = bytes + (i0 + i) * (cs + code_size);
            memcpy(out, &c1[i * cs], cs);
            memcpy(out + cs, &c2[i * code_size], code_size);
        }
    }
}

void IndexVSPQ::sa_decode(idx_t n, const uint8_t* bytes, float* x) const {
    FAISS_THROW_IF_NOT(is_trained);
    if (!two_stage) {
        vspq.decode(bytes, x, n);
        return;
    }
    const size_t bs = std::min(n, kEncodeBlock);
    const size_t cs = coarse.code_size;
    std::vector<float> y(bs * d);
    std::vector<uint8_t> c1(bs * cs), c2(bs * code_size);
    for (idx_t i0 = 0; i0 < n; i0 += kEncodeBlock) {
        const idx_t ni = std::min(n - i0, kEncodeBlock);
        for (idx_t i = 0; i < ni; i++) {
            const uint8_t* in = bytes + (i0 + i) * (cs + code_size);
            memcpy(&c1[i * cs], in, cs);
            memcpy(&c2[i * code_size], in + cs, code_size);
        }
        vspq.decode(c2.data(), y.data(), ni);
        add_coarse(*this, ni, c1.data(), 1, y.data());
        rotation.transform_transpose(ni, y.data(), x + i0 * d);
        for (idx_t i = i0; i < i0 + ni; i++) {
            fvec_add(d, x + i * d, mean.data(), x + i * d);
        }
    }
}

void IndexVSPQ::add_sa_codes(idx_t n, const uint8_t* bytes, const idx_t* xids) {
    if (!two_stage) {
        IndexFlatCodes::add_sa_codes(n, bytes, xids);
        return;
    }
    FAISS_THROW_IF_NOT(is_trained);
    const size_t cs = coarse.code_size;
    std::vector<uint8_t> c1(n * cs);
    codes.resize((ntotal + n) * code_size);
    for (idx_t i = 0; i < n; i++) {
        const uint8_t* in = bytes + i * (cs + code_size);
        memcpy(&c1[i * cs], in, cs);
        memcpy(codes.data() + (ntotal + i) * code_size, in + cs, code_size);
    }
    // the coarse index adds vectors: a decoded vector has the same code
    std::vector<float> yc(n * coarse.d);
    coarse.pq.decode(c1.data(), yc.data(), n);
    coarse.add(n, yc.data());
    ntotal += n;
}

void IndexVSPQ::reconstruct_n(idx_t i0, idx_t ni, float* recons) const {
    if (!two_stage) {
        IndexFlatCodes::reconstruct_n(i0, ni, recons);
        return;
    }
    FAISS_THROW_IF_NOT(ni == 0 || (i0 >= 0 && i0 + ni <= ntotal));
    const size_t cs = coarse.code_size;
    std::unique_ptr<CodePacker> packer(coarse.get_CodePacker());
    std::vector<uint8_t> bytes(ni * (cs + code_size));
    for (idx_t i = 0; i < ni; i++) {
        uint8_t* out = &bytes[i * (cs + code_size)];
        packer->unpack_1(coarse.codes.data(), i0 + i, out);
        memcpy(out + cs, codes.data() + (i0 + i) * code_size, code_size);
    }
    sa_decode(ni, bytes.data(), recons);
}

size_t IndexVSPQ::remove_ids(const IDSelector& sel) {
    if (two_stage) {
        coarse.remove_ids(sel);
    }
    return IndexFlatCodes::remove_ids(sel);
}

void IndexVSPQ::check_compatible_for_merge(const Index& otherIndex) const {
    IndexFlatCodes::check_compatible_for_merge(otherIndex);
    const auto& other = static_cast<const IndexVSPQ&>(otherIndex);
    FAISS_THROW_IF_NOT(other.two_stage == two_stage);
    if (two_stage) {
        coarse.check_compatible_for_merge(other.coarse);
    }
}

void IndexVSPQ::merge_from(Index& otherIndex, idx_t add_id) {
    check_compatible_for_merge(otherIndex);
    if (two_stage) {
        FAISS_THROW_IF_NOT_MSG(add_id == 0, "cannot set ids in IndexVSPQ");
        coarse.merge_from(static_cast<IndexVSPQ&>(otherIndex).coarse);
    }
    IndexFlatCodes::merge_from(otherIndex, add_id);
}

void IndexVSPQ::permute_entries(const idx_t* perm) {
    IndexFlatCodes::permute_entries(perm);
    if (two_stage) {
        AlignedTable<uint8_t> new_codes(coarse.codes.size());
        memset(new_codes.get(), 0, new_codes.size());
        std::unique_ptr<CodePacker> packer(coarse.get_CodePacker());
        std::vector<uint8_t> buffer(coarse.code_size);
        for (idx_t i = 0; i < ntotal; i++) {
            packer->unpack_1(coarse.codes.data(), perm[i], buffer.data());
            packer->pack_1(buffer.data(), i, new_codes.get());
        }
        coarse.codes = new_codes;
    }
}

namespace {

struct VSPQDistanceComputer : FlatCodesDistanceComputer {
    const IndexVSPQ& index;
    const size_t M, nbits;
    std::vector<float> table;

    /// Tables with 256 entries, indexed by code bytes, for 4-bit and 8-bit
    /// codes. With 4 bits, each table is the sum of two of the tables.
    size_t n_byte_tables = 0;
    std::vector<float> pair_table;

    std::vector<float> transposed_centroids;

    explicit VSPQDistanceComputer(const IndexVSPQ& index_in)
            : FlatCodesDistanceComputer(
                      index_in.codes.data(),
                      index_in.code_size),
              index(index_in),
              M(index_in.vspq.M),
              nbits(index_in.vspq.nbits),
              table(M * index_in.vspq.ksub) {
        if (nbits == 8 || nbits == 4) {
            n_byte_tables = code_size;
        }
        if (index.metric_type == METRIC_L2) {
            transposed_centroids = index.vspq.get_transposed_centroids();
        }
        if (nbits == 4) {
            pair_table.resize(n_byte_tables * 256);
        }
    }

    void set_query(const float* x) override {
        q = x;
        if (index.metric_type == METRIC_L2) {
            index.vspq.compute_distance_table(
                    x, table.data(), transposed_centroids.data());
        } else {
            index.vspq.compute_inner_prod_table(x, table.data());
        }
        if (nbits == 4) {
            for (size_t m = 0; m < M; m += 2) {
                const float* lo = &table[m * 16];
                const float* hi = m + 1 < M ? lo + 16 : nullptr;
                float* out = &pair_table[m / 2 * 256];
                for (size_t i = 0; i < 256; i++) {
                    out[i] = lo[i & 15] + (hi ? hi[i >> 4] : 0);
                }
            }
        }
    }

    const float* get_byte_tables() const {
        return nbits == 4 ? pair_table.data() : table.data();
    }

    float distance_to_code(const uint8_t* code) override {
        if (n_byte_tables > 0) {
            return pq_code_distance::pq_code_distance_8bit_single(
                    n_byte_tables, get_byte_tables(), code);
        }
        return pq_code_distance::PQCodeDistanceScalar<PQDecoderGeneric>::
                distance_single_code(M, nbits, table.data(), code);
    }

    void distance_to_code_batch_4(
            const uint8_t* c0,
            const uint8_t* c1,
            const uint8_t* c2,
            const uint8_t* c3,
            float& d0,
            float& d1,
            float& d2,
            float& d3) override {
        if (n_byte_tables > 0) {
            pq_code_distance::pq_code_distance_8bit_four(
                    n_byte_tables,
                    get_byte_tables(),
                    c0,
                    c1,
                    c2,
                    c3,
                    d0,
                    d1,
                    d2,
                    d3);
        } else {
            d0 = distance_to_code(c0);
            d1 = distance_to_code(c1);
            d2 = distance_to_code(c2);
            d3 = distance_to_code(c3);
        }
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        std::vector<float> x(2 * index.d);
        index.sa_decode(1, codes + i * code_size, x.data());
        index.sa_decode(1, codes + j * code_size, x.data() + index.d);
        return index.metric_type == METRIC_L2
                ? fvec_L2sqr(x.data(), x.data() + index.d, index.d)
                : fvec_inner_product(x.data(), x.data() + index.d, index.d);
    }
};

/** Distances to the two-stage codes.
 *
 * The rotated components are permuted to the order of the residual quantizer:
 * its centroids are then contiguous, and only the few components of the first
 * stage have to be scattered.
 */
struct TwoStageDistanceComputer : FlatCodesDistanceComputer {
    const IndexVSPQ& index;
    const size_t d;
    std::unique_ptr<CodePacker> packer;
    std::vector<uint8_t> coarse_code;
    /// components in the order of the residual quantizer, dropped ones last
    std::vector<int> order;
    /// position in this order of each dimension of the coarse index
    std::vector<int> coarse_pos;
    std::vector<float> rotated; ///< buffer for the rotated query
    std::vector<float> y;       ///< rotated and permuted query
    std::vector<float> tmp;     ///< decoded vector, in the same order as y
    float bias = 0;             ///< constant term of the inner product

    explicit TwoStageDistanceComputer(const IndexVSPQ& index_in)
            : FlatCodesDistanceComputer(
                      index_in.codes.data(),
                      index_in.sa_code_size()),
              index(index_in),
              d(index_in.d),
              packer(index_in.coarse.get_CodePacker()),
              coarse_code(index_in.coarse.code_size),
              order(index_in.vspq.component_ids),
              coarse_pos(index_in.coarse_ids.size()),
              rotated(d),
              y(d),
              tmp(d) {
        std::vector<int> pos(d, -1);
        for (size_t j = 0; j < order.size(); j++) {
            pos[order[j]] = static_cast<int>(j);
        }
        for (size_t c = 0; c < d; c++) {
            if (pos[c] < 0) {
                pos[c] = static_cast<int>(order.size());
                order.push_back(static_cast<int>(c));
            }
        }
        for (size_t j = 0; j < coarse_pos.size(); j++) {
            coarse_pos[j] = pos[index.coarse_ids[j]];
        }
    }

    void set_query(const float* x) override {
        if (index.metric_type == METRIC_L2) {
            center_and_rotate(1, x, index.mean, index.rotation, rotated.data());
        } else {
            index.rotation.apply_noalloc(1, x, rotated.data());
        }
        set_rotated_query(x, rotated.data());
    }

    /// the query is rotated already
    void set_rotated_query(const float* x, const float* y_in) {
        q = x;
        const float* residual_mean = index.vspq.mean.data();
        if (index.metric_type == METRIC_L2) {
            for (size_t j = 0; j < d; j++) {
                y[j] = y_in[order[j]] - residual_mean[order[j]];
            }
        } else {
            for (size_t j = 0; j < d; j++) {
                y[j] = y_in[order[j]];
            }
            bias = fvec_inner_product(x, index.mean.data(), d) +
                    fvec_inner_product(y_in, residual_mean, d);
        }
    }

    float distance(const uint8_t* c1, const uint8_t* c2) {
        const VariableSubspaceQuantizer& vspq = index.vspq;
        for (size_t m = 0; m < vspq.M; m++) {
            const size_t w = vspq.subspace_dims[m];
            const float* c = vspq.get_centroids(m) + c2[m] * w;
            float* out = tmp.data() + vspq.subspace_offsets[m];
            for (size_t j = 0; j < w; j++) {
                out[j] = c[j];
            }
        }
        std::fill(tmp.begin() + vspq.d_retained, tmp.end(), 0.0f);

        const ProductQuantizer& pq = index.coarse.pq;
        const int* pos = coarse_pos.data();
        for (size_t m = 0; m < pq.M; m++, pos += pq.dsub) {
            const float* c =
                    pq.get_centroids(m, (c1[m / 2] >> (4 * (m & 1))) & 15);
            for (size_t j = 0; j < pq.dsub; j++) {
                tmp[pos[j]] += c[j];
            }
        }
        return index.metric_type == METRIC_L2
                ? fvec_L2sqr(y.data(), tmp.data(), d)
                : bias + fvec_inner_product(y.data(), tmp.data(), d);
    }

    /// The codes of a random vector are not in the cache. The coarse code is
    /// spread over its block of bbs vectors.
    void prefetch(idx_t i) const {
        const uint8_t* residual = index.codes.data() + i * index.code_size;
        prefetch_L1(residual);
        prefetch_L1(residual + index.code_size - 1);
        const uint8_t* block = index.coarse.codes.data() +
                i / packer->nvec * packer->block_size;
        for (size_t j = 0; j < packer->block_size; j += 64) {
            prefetch_L1(block + j);
        }
    }

    float distance_to_code(const uint8_t* code) override {
        return distance(code, code + index.coarse.code_size);
    }

    float operator()(idx_t i) override {
        packer->unpack_1(index.coarse.codes.data(), i, coarse_code.data());
        return distance(
                coarse_code.data(), index.codes.data() + i * index.code_size);
    }

    void distances_batch_4(
            const idx_t i0,
            const idx_t i1,
            const idx_t i2,
            const idx_t i3,
            float& d0,
            float& d1,
            float& d2,
            float& d3) override {
        d0 = (*this)(i0);
        d1 = (*this)(i1);
        d2 = (*this)(i2);
        d3 = (*this)(i3);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        std::vector<float> x(2 * d);
        index.reconstruct(i, x.data());
        index.reconstruct(j, x.data() + d);
        return index.metric_type == METRIC_L2
                ? fvec_L2sqr(x.data(), x.data() + d, d)
                : fvec_inner_product(x.data(), x.data() + d, d);
    }
};

/// Vectors are processed in blocks, small enough to stay in L1 cache.
constexpr size_t kBlock = 256;

/** Look-up tables quantized to 8 bits, such that the sum of the entries is a
 * lower bound of the distance: a vector whose sum is >= get_threshold(dis) is
 * at a distance >= dis.
 *
 * Differs from the tables of the fast-scan indexes, that approximate the
 * distances: here the vectors that are left are always compared exactly.
 */
struct QuantizedTables {
    const size_t nt;
    const float* table;
    std::vector<float> table_min;
    float bias = 0;          ///< sum of table_min
    float scale = 0;         ///< float -> integer
    float max_threshold = 0; ///< threshold for which the scale was set
    std::vector<uint8_t> q;

    QuantizedTables(size_t nt_in, const float* table_in)
            : nt(nt_in), table(table_in), table_min(nt), q(nt * 256) {
        for (size_t m = 0; m < nt; m++) {
            table_min[m] =
                    *std::min_element(table + m * 256, table + (m + 1) * 256);
            bias += table_min[m];
        }
    }

    /// can the quantized tables be used with this threshold? If it is too
    /// close to the bias, the rounding errors matter.
    bool is_usable(float threshold) const {
        return std::isfinite(threshold) &&
                threshold - bias > 1e-4f * std::abs(threshold);
    }

    /// set the scale for thresholds up to this one
    void quantize(float threshold) {
        max_threshold = threshold;
        // The entries are rounded down, by 0.5 on average: use enough levels
        // for this to be small with respect to the threshold. Entries that do
        // not fit in 8 bits are clipped, the sum is still a lower bound.
        const float levels = 255 * std::max(4.0f, nt / 16.0f);
        scale = levels / (threshold - bias);
        for (size_t m = 0; m < nt; m++) {
            const float* t = table + m * 256;
            for (size_t i = 0; i < 256; i++) {
                q[m * 256 + i] = static_cast<uint8_t>(
                        std::min((t[i] - table_min[m]) * scale, 255.0f));
            }
        }
    }

    uint16_t get_threshold(float threshold) const {
        // the margin covers the rounding errors of the float operations
        float t = (threshold - bias) * scale * (1 + 1e-5f) +
                2e-6f * threshold * scale;
        return static_cast<uint16_t>(std::min(std::ceil(t) + 1, 65535.0f));
    }
};

/** Scan 4-bit or 8-bit codes with early stopping, with one 256-entry table per
 * code byte.
 *
 * A block of vectors advances by step tables at a time, then the vectors that
 * cannot be results are removed from the block: those whose partial distance
 * plus the smallest possible sum of the other tables is above the threshold.
 *
 * With AVX-512 VBMI, most vectors are rejected beforehand with quantized
 * tables. These are not counted as look-ups.
 *
 * Returns the nb of (byte) table look-ups and adds the nb of vectors visited to
 * ncode.
 */
template <SIMDLevel SL, class BlockResultHandler, class SingleResultHandler>
size_t scan_early_stop_bytes(
        const IndexVSPQ& index,
        const VSPQDistanceComputer& dc,
        size_t step,
        const BlockResultHandler& res,
        SingleResultHandler& resi,
        size_t& ncode) {
    const size_t nt = dc.n_byte_tables;
    const float* table = dc.get_byte_tables();
    const size_t ntotal = index.ntotal;
    size_t nlookup = 0;
    uint32_t ofs[kBlock];
    float dis[kBlock];

    // min_rest[m] = lower bound of the sum of tables m..nt-1. It is slightly
    // reduced to be robust to the rounding errors.
    std::vector<float> min_rest(nt + 1, 0);
    float sum = 0;
    for (size_t m = nt; m-- > 0;) {
        sum += *std::min_element(table + m * 256, table + (m + 1) * 256);
        min_rest[m] = sum * (1 - 1e-5f);
    }

    // step >= nt means that all the tables are read
    const bool use_bound = vspq_kernels::has_bound_filter<SL>() && step < nt &&
            !res.sel && ntotal > 4 * kBlock;
    std::unique_ptr<QuantizedTables> qtables;
    if (use_bound) {
        qtables = std::make_unique<QuantizedTables>(nt, table);
    }

    for (size_t i0 = 0; i0 < ntotal; i0 += kBlock) {
        const size_t i1 = std::min(ntotal, i0 + kBlock);
        const uint8_t* codes = index.codes.data() + i0 * index.code_size;
        size_t n = 0;
        // the kernel processes full blocks and reads a bit after their end
        if (use_bound && i0 + 2 * kBlock <= ntotal &&
            (ntotal - i1) * nt >= 16 && qtables->is_usable(resi.threshold)) {
            const float threshold = resi.threshold;
            if (qtables->max_threshold == 0 ||
                threshold < 0.95f * qtables->max_threshold) {
                qtables->quantize(threshold);
            }
            n = vspq_kernels::bound_filter<SL>(
                    kBlock,
                    codes,
                    nt,
                    qtables->q.data(),
                    qtables->get_threshold(threshold),
                    ofs);
            ncode += kBlock;
        } else {
            for (size_t i = i0; i < i1; i++) {
                ofs[n] = static_cast<uint32_t>(i - i0);
                n += res.is_in_selection(i);
            }
            ncode += n;
        }
        std::fill(dis, dis + n, 0.0f);
        for (size_t m0 = 0; m0 < nt && n > 0; m0 += step) {
            const size_t m1 = std::min(nt, m0 + step);
            vspq_kernels::accumulate<SL>(
                    n, codes, index.code_size, ofs, table, m0, m1, dis);
            nlookup += n * (m1 - m0);
            float threshold = resi.threshold;
            if (m1 < nt) {
                threshold = threshold * (1 + 1e-5f) - min_rest[m1];
            }
            n = vspq_kernels::filter<SL>(n, ofs, dis, threshold);
        }
        for (size_t j = 0; j < n; j++) {
            resi.add_result(dis[j], i0 + ofs[j]);
        }
    }
    return nlookup;
}

/// Same for other code sizes, one vector at a time
template <class BlockResultHandler, class SingleResultHandler>
size_t scan_early_stop_generic(
        const IndexVSPQ& index,
        const float* table,
        size_t check_interval,
        const BlockResultHandler& res,
        SingleResultHandler& resi,
        size_t& ncode) {
    const size_t M = index.vspq.M;
    const size_t ksub = index.vspq.ksub;
    size_t nlookup = 0;
    for (idx_t i = 0; i < index.ntotal; i++) {
        if (!res.is_in_selection(i)) {
            continue;
        }
        ncode++;
        PQDecoderGeneric decoder(
                index.codes.data() + i * index.code_size,
                static_cast<int>(index.vspq.nbits));
        const float threshold = resi.threshold;
        float dis = 0;
        size_t m = 0;
        while (m < M) {
            const size_t m1 = std::min(M, m + check_interval);
            for (; m < m1; m++) {
                dis += table[m * ksub + decoder.decode()];
            }
            if (dis >= threshold) {
                break;
            }
        }
        nlookup += m;
        if (dis < threshold) {
            resi.add_result(dis, i);
        }
    }
    return nlookup;
}

/// Scan without early stopping
template <class BlockResultHandler, class SingleResultHandler>
size_t scan_full(
        const IndexVSPQ& index,
        FlatCodesDistanceComputer& dc,
        const BlockResultHandler& res,
        SingleResultHandler& resi,
        size_t& ncode) {
    idx_t ids[4];
    size_t n_buf = 0, n = 0;
    for (idx_t i = 0; i < index.ntotal; i++) {
        if (!res.is_in_selection(i)) {
            continue;
        }
        n++;
        ids[n_buf++] = i;
        if (n_buf == 4) {
            float dis[4];
            dc.distances_batch_4(
                    ids[0],
                    ids[1],
                    ids[2],
                    ids[3],
                    dis[0],
                    dis[1],
                    dis[2],
                    dis[3]);
            for (size_t j = 0; j < 4; j++) {
                resi.add_result(dis[j], ids[j]);
            }
            n_buf = 0;
        }
    }
    for (size_t j = 0; j < n_buf; j++) {
        resi.add_result(dc(ids[j]), ids[j]);
    }
    ncode += n;
    // look-ups are counted only for one stage
    return index.two_stage ? 0 : n * index.vspq.M;
}

/// how many candidates in advance the codes are prefetched
constexpr size_t kPrefetch = 4;

/// Two stages: re-rank the candidates of one query
template <class C>
void rerank(
        TwoStageDistanceComputer& dc,
        size_t n_cand,
        const idx_t* cand,
        size_t k,
        float* distances,
        idx_t* labels) {
    heap_heapify<C>(k, distances, labels);
    for (size_t j = 0; j < n_cand && cand[j] >= 0; j++) {
        if (j + kPrefetch < n_cand && cand[j + kPrefetch] >= 0) {
            dc.prefetch(cand[j + kPrefetch]);
        }
        float dis = dc(cand[j]);
        if (C::cmp(distances[0], dis)) {
            heap_replace_top<C>(k, distances, labels, dis, cand[j]);
        }
    }
    heap_reorder<C>(k, distances, labels);
}

void search_two_stage(
        const IndexVSPQ& index,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        float k_factor,
        const IDSelector* sel) {
    FAISS_THROW_IF_NOT_MSG(k_factor >= 1, "k_factor should be >= 1");
    const size_t d = index.d;
    const idx_t n_cand = std::max(
            k, std::min(idx_t(std::ceil(double(k) * k_factor)), index.ntotal));
    SearchParameters coarse_params;
    coarse_params.sel = const_cast<IDSelector*>(sel);

    const idx_t bs = 1024;
    const size_t nb = std::min(n, bs);
    std::vector<float> y(nb * d), yc(nb * index.coarse.d);
    std::vector<float> cand_dis(nb * n_cand);
    std::vector<idx_t> cand(nb * n_cand);

    for (idx_t i0 = 0; i0 < n; i0 += bs) {
        const idx_t ni = std::min(n - i0, bs);
        const float* xi = x + i0 * d;
        if (index.metric_type == METRIC_L2) {
            center_and_rotate(ni, xi, index.mean, index.rotation, y.data());
        } else {
            index.rotation.apply_noalloc(ni, xi, y.data());
        }
        gather_coarse(index, ni, y.data(), yc.data());
        index.coarse.search(
                ni,
                yc.data(),
                n_cand,
                cand_dis.data(),
                cand.data(),
                sel ? &coarse_params : nullptr);
#pragma omp parallel if (ni > 1)
        {
            TwoStageDistanceComputer dc(index);
#pragma omp for schedule(static)
            for (int64_t q = 0; q < ni; q++) {
                dc.set_rotated_query(xi + q * d, &y[q * d]);
                const idx_t* cq = &cand[q * n_cand];
                float* dq = distances + (i0 + q) * k;
                idx_t* lq = labels + (i0 + q) * k;
                if (index.metric_type == METRIC_L2) {
                    rerank<CMax<float, idx_t>>(dc, n_cand, cq, k, dq, lq);
                } else {
                    rerank<CMin<float, idx_t>>(dc, n_cand, cq, k, dq, lq);
                }
            }
        }
        indexVSPQ_stats.nrerank += ni * n_cand;
    }
    indexVSPQ_stats.nq += n;
    indexVSPQ_stats.ncode += n * index.ntotal;
}

struct Run_search_VSPQ {
    using T = void;

    template <class BlockResultHandler>
    void f(BlockResultHandler& res,
           const IndexVSPQ* index_ptr,
           const float* x,
           bool early_stop,
           size_t check_interval) {
        const IndexVSPQ& index = *index_ptr;
        using SingleResultHandler =
                typename BlockResultHandler::SingleResultHandler;
        std::exception_ptr ex;
        std::atomic<bool> interrupt{false};
        size_t ncode = 0, nlookup = 0;
#pragma omp parallel reduction(+ : ncode, nlookup) if (res.nq > 1)
        {
            std::unique_ptr<FlatCodesDistanceComputer> dc;
            std::unique_ptr<SingleResultHandler> resi;
            try {
                dc.reset(index.get_FlatCodesDistanceComputer());
                resi = std::make_unique<SingleResultHandler>(res);
            } catch (...) {
                omp_capture_exception(ex, [&] { interrupt = true; });
            }
#pragma omp for schedule(dynamic)
            for (int64_t q = 0; q < static_cast<int64_t>(res.nq); q++) {
                if (interrupt.load(std::memory_order_relaxed)) {
                    continue;
                }
                try {
                    resi->begin(q);
                    dc->set_query(x + q * index.d);
                    auto one_stage =
                            dynamic_cast<const VSPQDistanceComputer*>(dc.get());
                    if (!early_stop) {
                        nlookup += scan_full(index, *dc, res, *resi, ncode);
                    } else if (one_stage->n_byte_tables > 0) {
                        // nb of codes per byte
                        const size_t nc = 8 / index.vspq.nbits;
                        constexpr int levels = AVAILABLE_SIMD_LEVELS_AVX2_NEON |
                                (1 << int(SIMDLevel::AVX512));
                        size_t n = with_selected_simd_levels<levels>(
                                [&]<SIMDLevel SL>() {
                                    return scan_early_stop_bytes<SL>(
                                            index,
                                            *one_stage,
                                            (check_interval + nc - 1) / nc,
                                            res,
                                            *resi,
                                            ncode);
                                });
                        nlookup += n * nc;
                    } else {
                        nlookup += scan_early_stop_generic(
                                index,
                                one_stage->table.data(),
                                check_interval,
                                res,
                                *resi,
                                ncode);
                    }
                    resi->end();
                } catch (...) {
                    omp_capture_exception(ex, [&] { interrupt = true; });
                }
            }
        }
        omp_rethrow_if_exception(ex);
        indexVSPQ_stats.nq += res.nq;
        indexVSPQ_stats.ncode += ncode;
        indexVSPQ_stats.nlookup += nlookup;
    }
};

/// search parameters, from params if they are set or from the index
void get_search_params(
        const IndexVSPQ& index,
        const SearchParameters* params,
        bool& early_stop,
        size_t& check_interval) {
    early_stop = index.early_stop;
    int interval = index.check_interval;
    if (auto p = dynamic_cast<const SearchParametersVSPQ*>(params)) {
        early_stop = p->early_stop;
        interval = p->check_interval;
    }
    FAISS_THROW_IF_NOT_MSG(interval >= 1, "check_interval should be >= 1");
    check_interval = interval;
    // inner product terms can be negative, so there is no bound to use
    early_stop =
            early_stop && index.metric_type == METRIC_L2 && !index.two_stage;
}

} // anonymous namespace

FlatCodesDistanceComputer* IndexVSPQ::get_FlatCodesDistanceComputer() const {
    FAISS_THROW_IF_NOT(is_trained);
    if (two_stage) {
        return new TwoStageDistanceComputer(*this);
    }
    return new VSPQDistanceComputer(*this);
}

void IndexVSPQ::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_NOT(is_trained);
    const IDSelector* sel = params ? params->sel : nullptr;
    if (two_stage) {
        auto p = dynamic_cast<const SearchParametersVSPQ*>(params);
        search_two_stage(
                *this,
                n,
                x,
                k,
                distances,
                labels,
                p ? p->k_factor : k_factor,
                sel);
        return;
    }
    bool stop;
    size_t interval;
    get_search_params(*this, params, stop, interval);
    Run_search_VSPQ r;
    dispatch_knn_ResultHandler(
            n,
            distances,
            labels,
            k,
            metric_type,
            sel,
            r,
            this,
            x,
            stop,
            interval);
}

void IndexVSPQ::range_search(
        idx_t /* n */,
        const float* x,
        float radius,
        RangeSearchResult* result,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT(is_trained);
    bool stop;
    size_t interval;
    get_search_params(*this, params, stop, interval);
    Run_search_VSPQ r;
    const IDSelector* sel = params ? params->sel : nullptr;
    dispatch_range_ResultHandler(
            result, radius, metric_type, sel, r, this, x, stop, interval);
}

} // namespace faiss
