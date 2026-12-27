/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <vector>

#include <faiss/Clustering.h>
#include <faiss/VectorTransform.h>
#include <faiss/impl/Quantizer.h>

namespace faiss {

/** Variable-Subspace Product Quantizer (VSPQ).
 *
 * The vectors are centered and rotated with a PCA. The principal components,
 * sorted by decreasing variance, are split into M contiguous subspaces of
 * different widths, and each subspace gets its own codebook of 2^nbits
 * centroids. The widths minimize the estimated reconstruction error
 *
 *    sum_m c(e_{m-1}, e_m) + T(e_M)
 *
 * where c(i, e) is the k-means error on components i..e-1 and T(e) is the
 * variance of the components >= e, which are dropped. The optimum over
 * contiguous partitions is found by dynamic programming.
 *
 * Subspaces are stored by decreasing variance, so that the first look-up
 * tables carry most of the distance (see IndexVSPQ for the search).
 */
struct VariableSubspaceQuantizer : Quantizer {
    size_t M;     ///< number of subspaces
    size_t nbits; ///< number of bits per subspace, in [1, 16]
    size_t ksub;  ///< number of centroids per subspace (= 2^nbits)

    /// how to choose the subspace widths
    enum Partition_t {
        Partition_optimal, ///< dynamic program (default)
        Partition_uniform, ///< near-equal widths, all components retained
        Partition_custom,  ///< use the widths set in custom_dims
    };
    Partition_t partition_type = Partition_optimal;

    /// Partition_custom: M widths, in order of decreasing component variance.
    /// Components beyond their sum are dropped.
    std::vector<int> custom_dims;

    /// Partition_optimal: max subspace width, 0 = max(16, 4 * ceil(d / M))
    int max_dsub = 0;

    /// Partition_optimal: vectors per centroid used to estimate the k-means
    /// errors. As many again are held out to measure the error.
    int cost_points_per_centroid = 24;

    /// Partition_optimal: k-means iterations when estimating the errors
    int cost_niter = 8;

    /// If false, the input components are assumed to be decorrelated already:
    /// they are sorted by decreasing variance instead of applying a PCA.
    bool do_pca = true;

    ClusteringParameters cp; ///< parameters used to train the codebooks

    bool verbose = false;

    /*** Set by training ***/

    /// number of retained principal components (<= d)
    size_t d_retained = 0;

    /// training mean, size d
    std::vector<float> mean;

    /// PCA rotation d -> d_retained, without bias (only if do_pca)
    LinearTransform rotation;

    /// input components that are retained, size d_retained (only if !do_pca)
    std::vector<int> component_ids;

    /// variance of all the d (principal) components, decreasing
    std::vector<float> variances;

    /// width of each subspace, size M
    std::vector<int> subspace_dims;

    /// first principal component of each subspace, size M
    std::vector<int> subspace_offsets;

    /// centroids, size d_retained * ksub. The ksub centroids of subspace m,
    /// of size subspace_dims[m], start at ksub * subspace_offsets[m]
    std::vector<float> centroids;

    /**
     * @param d      dimensionality of the input vectors
     * @param M      number of subspaces, <= d
     * @param nbits  number of bits per subspace
     */
    VariableSubspaceQuantizer(size_t d, size_t M, size_t nbits = 8);

    VariableSubspaceQuantizer();

    /// compute derived values when d, M and nbits have been set
    void set_derived_values();

    /// Needs at least max(d, 2^nbits) training vectors
    void train(size_t n, const float* x) override;

    void compute_codes(const float* x, uint8_t* codes, size_t n) const override;

    void decode(const uint8_t* codes, float* x, size_t n) const override;

    /// center and rotate (or permute) n vectors, output size n * d_retained
    void project(size_t n, const float* x, float* y) const;

    /** Look-up table for one query, size M * ksub. For any code, the sum of
     * the M entries is the squared L2 distance between x and the decoded
     * vector. All entries are >= 0.
     *
     * @param transposed_centroids  output of get_transposed_centroids(), to
     *                              not recompute it for each query */
    void compute_distance_table(
            const float* x,
            float* dis_table,
            const float* transposed_centroids = nullptr) const;

    /// Centroids in the layout of the SIMD kernels: component j of centroid i
    /// of subspace m is at ksub * (subspace_offsets[m] + j) + i
    std::vector<float> get_transposed_centroids() const;

    /// Same for the inner product. The entries can have any sign.
    void compute_inner_prod_table(const float* x, float* dis_table) const;

    const float* get_centroids(size_t m) const {
        return centroids.data() + ksub * subspace_offsets[m];
    }

    /** Optimal contiguous partition for given costs.
     *
     * @param d         nb of components
     * @param M         nb of subspaces
     * @param max_width max nb of components per subspace
     * @param costs     size d * max_width, costs[i * max_width + s - 1] is the
     *                  error of a subspace covering components i..i+s-1
     * @param variances component variances, size d
     * @return          M widths. Components beyond their sum are dropped.
     */
    static std::vector<int> optimal_partition(
            size_t d,
            size_t M,
            size_t max_width,
            const std::vector<float>& costs,
            const std::vector<float>& variances);

    /** Estimate the k-means error of all contiguous subspaces, by measuring a
     * few and interpolating.
     *
     * @param n  nb of projected vectors
     * @param y  projected vectors, size n * d
     * @return   costs, laid out as for optimal_partition
     */
    std::vector<float> estimate_costs(
            size_t n,
            const float* y,
            size_t max_width) const;
};

/// train a d * d PCA rotation without bias, components by decreasing variance
void train_centered_pca(
        size_t n,
        size_t d,
        const float* x,
        std::vector<float>& mean,
        LinearTransform& rotation);

/// y = rotation * (x - mean) for n vectors. Centering first is more accurate
/// than adding a bias after the rotation.
void center_and_rotate(
        size_t n,
        const float* x,
        const std::vector<float>& mean,
        const LinearTransform& rotation,
        float* y);

} // namespace faiss
