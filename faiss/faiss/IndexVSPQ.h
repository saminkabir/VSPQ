/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

#include <faiss/IndexFlatCodes.h>
#include <faiss/IndexPQFastScan.h>
#include <faiss/impl/VariableSubspaceQuantizer.h>
#include <faiss/impl/platform_macros.h>

namespace faiss {

/** Index based on a variable-subspace product quantizer (VSPQ).
 *
 * There are two variants, with the same memory use of M * nbits bits per
 * vector, chosen with the two_stage argument of the constructor.
 *
 * One stage (default): the vectors are encoded with VSPQ and all the codes are
 * scanned. The first subspaces carry most of the distance. In L2, the search
 * therefore accumulates the look-up tables in order and abandons a vector as
 * soon as its partial distance exceeds the current k-th best. The partial
 * distances never decrease, so the results are the same as for the full scan.
 *
 * Two stages: the vectors are rotated with a PCA. The d_coarse components of
 * highest variance are encoded with a 4-bit PQ, that is scanned with SIMD
 * instructions (IndexPQFastScan) to collect k * k_factor candidates. The
 * residual, i.e. the quantization error of these components and all the other
 * components, is encoded with VSPQ. It is used only to re-rank the candidates.
 *
 * In the two-stage variant, codes contains only the residual codes (of size
 * code_size) and the coarse codes are in the coarse index. sa_encode outputs
 * both.
 */
struct IndexVSPQ : IndexFlatCodes {
    VariableSubspaceQuantizer vspq;

    /// abandon vectors early? Only used for METRIC_L2
    bool early_stop = true;

    /// nb of look-up tables accumulated between two checks
    int check_interval = 8;

    /*** Two-stage variant ***/

    /// use the two-stage variant?
    bool two_stage = false;

    /// memory budget, in number of subspaces of nbits bits. With two stages,
    /// it is shared by the coarse codes and the residual codes (vspq.M)
    size_t M_total = 0;

    /// number of 4-bit subquantizers of the first stage (even), 0 = use about
    /// 64% of the bytes. Set before training.
    size_t coarse_M = 0;

    /// number of components used in the first stage (multiple of coarse_M),
    /// 0 = smallest that has at least 80% of the variance. Set before training.
    size_t d_coarse = 0;

    /// the first stage collects k * k_factor candidates
    float k_factor = 10;

    /// training mean and PCA rotation (d -> d), applied before both stages
    std::vector<float> mean;
    LinearTransform rotation;

    /// component encoded in each dimension of the coarse index
    std::vector<int> coarse_ids;

    /// first stage
    IndexPQFastScan coarse;

    /** Constructor.
     *
     * @param d          dimensionality of the input vectors
     * @param M          number of subspaces. With two stages, this is the
     *                   total number of bytes per vector
     * @param nbits      number of bits per subspace (8 with two stages)
     * @param two_stage  use the two-stage variant
     * @param coarse_M   two stages: 4-bit subquantizers of the first stage
     * @param d_coarse   two stages: components used in the first stage
     */
    IndexVSPQ(
            int d,
            size_t M,
            size_t nbits = 8,
            MetricType metric = METRIC_L2,
            bool two_stage = false,
            size_t coarse_M = 0,
            size_t d_coarse = 0);

    IndexVSPQ();

    void train(idx_t n, const float* x) override;

    void add(idx_t n, const float* x) override;

    void reset() override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void range_search(
            idx_t n,
            const float* x,
            float radius,
            RangeSearchResult* result,
            const SearchParameters* params = nullptr) const override;

    /* The standalone codec interface */
    void sa_encode(idx_t n, const float* x, uint8_t* bytes) const override;

    void sa_decode(idx_t n, const uint8_t* bytes, float* x) const override;

    /// size of the codes produced by sa_encode, for both stages
    size_t sa_code_size() const override;

    void add_sa_codes(idx_t n, const uint8_t* x, const idx_t* xids) override;

    void reconstruct_n(idx_t i0, idx_t ni, float* recons) const override;

    size_t remove_ids(const IDSelector& sel) override;

    void check_compatible_for_merge(const Index& otherIndex) const override;

    void merge_from(Index& otherIndex, idx_t add_id = 0) override;

    void permute_entries(const idx_t* perm) override;

    /// With two stages, only the methods that take vector ids are fast,
    /// distance_to_code expects codes from sa_encode.
    FlatCodesDistanceComputer* get_FlatCodesDistanceComputer() const override;

    /// Two stages: number of coarse subquantizers that will be used, also when
    /// coarse_M = 0
    size_t get_coarse_M() const;

    /// Two stages: derive vspq.M and code_size from M_total and coarse_M.
    /// Called by train.
    void set_split();
};

/// override search parameters from the class
struct SearchParametersVSPQ : SearchParameters {
    bool early_stop = true; ///< one stage only
    int check_interval = 8; ///< one stage only
    float k_factor = 10;    ///< two stages only
};

/// statistics are robust to internal threading, but not if
/// IndexVSPQ::search is called by multiple threads
struct IndexVSPQStats {
    size_t nq = 0;      ///< nb of queries run
    size_t ncode = 0;   ///< nb of codes visited
    size_t nlookup = 0; ///< nb of tables read, ncode * M for a full scan.
                        ///< one stage only
    size_t nrerank = 0; ///< nb of candidates re-ranked by the second stage

    void reset() {
        *this = IndexVSPQStats();
    }
};

FAISS_API extern IndexVSPQStats indexVSPQ_stats;

} // namespace faiss
