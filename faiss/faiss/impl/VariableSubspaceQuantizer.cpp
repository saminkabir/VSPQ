/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/VariableSubspaceQuantizer.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>

#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/ProductQuantizer.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/impl/vspq/kernels.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>

namespace faiss {

namespace {

/// run f(i) for i = 0..n-1 in parallel, forwarding exceptions
template <class F>
void parallel_tasks(size_t n, F f) {
    std::exception_ptr ex;
    std::atomic<bool> interrupt{false};
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
        if (interrupt.load(std::memory_order_relaxed)) {
            continue;
        }
        try {
            f(i);
        } catch (...) {
            omp_capture_exception(ex, [&] { interrupt = true; });
        }
    }
    omp_rethrow_if_exception(ex);
}

constexpr int kKernelLevels =
        AVAILABLE_SIMD_LEVELS_AVX2_NEON | (1 << int(SIMDLevel::AVX512));

/// ct[j * K + i] = c[i * w + j]
void transpose_centroids(size_t w, size_t K, const float* c, float* ct) {
    for (size_t i = 0; i < K; i++) {
        for (size_t j = 0; j < w; j++) {
            ct[j * K + i] = c[i * w + j];
        }
    }
}

/// Flat index whose 1-NN search is optimized for narrow vectors, it is used to
/// speed up the k-means
struct NarrowFlatIndex : IndexFlatL2 {
    explicit NarrowFlatIndex(idx_t d_in) : IndexFlatL2(d_in) {}

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override {
        if (k != 1 || params || ntotal == 0) {
            IndexFlatL2::search(n, x, k, distances, labels, params);
            return;
        }
        std::vector<float> ct(ntotal * d);
        transpose_centroids(d, ntotal, get_xb(), ct.data());
        with_selected_simd_levels<kKernelLevels>([&]<SIMDLevel SL>() {
#pragma omp parallel for if (n > 1000)
            for (int64_t i = 0; i < n; i++) {
                labels[i] = vspq_kernels::nearest<SL>(
                        d, ntotal, x + i * d, ct.data(), distances + i);
            }
        });
    }
};

/// extract columns [j0, j0 + w) of rows [i0, i1)
std::vector<float> extract_columns(
        const float* y,
        size_t d,
        size_t i0,
        size_t i1,
        size_t j0,
        size_t w) {
    std::vector<float> out((i1 - i0) * w);
    for (size_t i = i0; i < i1; i++) {
        memcpy(out.data() + (i - i0) * w, y + i * d + j0, w * sizeof(float));
    }
    return out;
}

/// all of 0..n_dense-1, then geometrically spaced values, up to last
std::vector<size_t> make_grid(size_t n_dense, double ratio, size_t last) {
    std::vector<size_t> grid;
    for (size_t i = 0; i < std::min(n_dense, last + 1); i++) {
        grid.push_back(i);
    }
    while (grid.back() < last) {
        size_t next = static_cast<size_t>(std::ceil(grid.back() * ratio));
        grid.push_back(std::min(std::max(next, grid.back() + 1), last));
    }
    return grid;
}

/// linear interpolation of the values v given at sorted positions grid
double interpolate(
        const std::vector<size_t>& grid,
        const std::vector<double>& v,
        size_t x) {
    size_t j = std::lower_bound(grid.begin(), grid.end(), x) - grid.begin();
    if (j == grid.size()) {
        return v.back();
    }
    if (grid[j] == x || j == 0) {
        return v[j];
    }
    double t = double(x - grid[j - 1]) / double(grid[j] - grid[j - 1]);
    return v[j - 1] + t * (v[j] - v[j - 1]);
}

} // namespace

void train_centered_pca(
        size_t n,
        size_t d,
        const float* x,
        std::vector<float>& mean,
        LinearTransform& rotation) {
    PCAMatrix pca(static_cast<int>(d), static_cast<int>(d));
    pca.train(n, x);
    mean = pca.mean;
    rotation = LinearTransform(static_cast<int>(d), static_cast<int>(d), false);
    rotation.A = pca.A;
    rotation.is_trained = true;
    rotation.set_is_orthonormal();
}

void center_and_rotate(
        size_t n,
        const float* x,
        const std::vector<float>& mean,
        const LinearTransform& rotation,
        float* y) {
    const size_t d = rotation.d_in;
    const size_t bs = 4096;
    std::vector<float> xc(std::min(n, bs) * d);
    for (size_t i0 = 0; i0 < n; i0 += bs) {
        size_t i1 = std::min(n, i0 + bs);
        for (size_t i = i0; i < i1; i++) {
            fvec_sub(d, x + i * d, mean.data(), &xc[(i - i0) * d]);
        }
        rotation.apply_noalloc(i1 - i0, xc.data(), y + i0 * rotation.d_out);
    }
}

VariableSubspaceQuantizer::VariableSubspaceQuantizer(
        size_t d_in,
        size_t M_in,
        size_t nbits_in)
        : Quantizer(d_in, 0), M(M_in), nbits(nbits_in) {
    set_derived_values();
}

VariableSubspaceQuantizer::VariableSubspaceQuantizer()
        : M(0), nbits(8), ksub(256) {}

void VariableSubspaceQuantizer::set_derived_values() {
    FAISS_THROW_IF_NOT_FMT(
            M >= 1 && M <= d,
            "the number of subspaces M=%zd must be in [1, d=%zd]",
            M,
            d);
    FAISS_THROW_IF_NOT_FMT(
            nbits >= 1 && nbits <= 16, "nbits=%zd must be in [1, 16]", nbits);
    ksub = size_t(1) << nbits;
    code_size = (M * nbits + 7) / 8;
}

std::vector<int> VariableSubspaceQuantizer::optimal_partition(
        size_t d,
        size_t M,
        size_t max_width,
        const std::vector<float>& costs,
        const std::vector<float>& variances) {
    FAISS_THROW_IF_NOT(M >= 1 && M <= d && max_width >= 1);
    FAISS_THROW_IF_NOT(costs.size() == d * max_width);
    FAISS_THROW_IF_NOT(variances.size() == d);

    // F[e] = lowest error to cover the first e components with m subspaces
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> F(d + 1, inf), F_new(d + 1);
    F[0] = 0;
    // width of the last of the m subspaces in the best solution
    std::vector<int> last_width((M + 1) * (d + 1), 0);

    for (size_t m = 1; m <= M; m++) {
        std::fill(F_new.begin(), F_new.end(), inf);
        for (size_t e = m; e <= std::min(d, m * max_width); e++) {
            for (size_t s = 1; s <= std::min(max_width, e); s++) {
                double v = F[e - s] + costs[(e - s) * max_width + s - 1];
                if (v < F_new[e]) {
                    F_new[e] = v;
                    last_width[m * (d + 1) + e] = static_cast<int>(s);
                }
            }
        }
        std::swap(F, F_new);
    }

    // choose the nb of retained components
    size_t best_e = 0;
    double best = inf, tail = 0;
    for (size_t e = d; e >= M; e--) {
        if (F[e] + tail < best) {
            best = F[e] + tail;
            best_e = e;
        }
        tail += variances[e - 1];
    }
    FAISS_THROW_IF_NOT_MSG(best_e > 0, "costs should be finite");

    std::vector<int> dims(M);
    for (size_t m = M, e = best_e; m > 0; m--) {
        dims[m - 1] = last_width[m * (d + 1) + e];
        e -= dims[m - 1];
    }
    return dims;
}

std::vector<float> VariableSubspaceQuantizer::estimate_costs(
        size_t n,
        const float* y,
        size_t max_width) const {
    FAISS_THROW_IF_NOT(n >= ksub);
    FAISS_THROW_IF_NOT(cost_points_per_centroid >= 1);

    // Random split into a training and a held-out set. When there are too few
    // vectors to do that, they overlap.
    size_t nt = std::max(
            ksub, std::min(n / 2, size_t(cost_points_per_centroid) * ksub));
    size_t ne = std::min(n, nt);
    std::vector<float> yt(nt * d), ye(ne * d);
    {
        std::vector<int> perm(n);
        rand_perm(perm.data(), n, cp.seed + 1);
        for (size_t i = 0; i < nt; i++) {
            memcpy(&yt[i * d], y + perm[i] * d, d * sizeof(float));
        }
        for (size_t i = 0; i < ne; i++) {
            memcpy(&ye[i * d], y + perm[n - 1 - i] * d, d * sizeof(float));
        }
    }

    // cumulative sum of log-variances, floored to avoid log(0)
    std::vector<double> cum_log(d + 1, 0);
    double floor = std::max(double(variances[0]) * 1e-10, 1e-30);
    for (size_t i = 0; i < d; i++) {
        cum_log[i + 1] =
                cum_log[i] + std::log(std::max(double(variances[i]), floor));
    }
    // cost of components i..i+s-1, up to a factor that varies slowly
    auto base_cost = [&](size_t i, size_t s) {
        return s * std::exp((cum_log[i + s] - cum_log[i]) / s);
    };

    // widths and positions that are measured
    std::vector<size_t> widths = make_grid(8, 1.25, max_width - 1);
    for (size_t& w : widths) {
        w++;
    }
    std::vector<std::vector<size_t>> positions(widths.size());
    std::vector<std::vector<double>> factors(widths.size());
    std::vector<std::pair<size_t, size_t>> tasks;
    for (size_t a = 0; a < widths.size(); a++) {
        positions[a] = make_grid(8, 1.25, d - widths[a]);
        factors[a].resize(positions[a].size());
        for (size_t b = 0; b < positions[a].size(); b++) {
            tasks.emplace_back(a, b);
        }
    }

    ClusteringParameters cost_cp = cp;
    cost_cp.niter = cost_niter;
    cost_cp.nredo = 1;
    cost_cp.verbose = false;
    cost_cp.min_points_per_centroid = 1;

    parallel_tasks(tasks.size(), [&](size_t t) {
        auto [a, b] = tasks[t];
        size_t w = widths[a], i = positions[a][b];
        auto xt = extract_columns(yt.data(), d, 0, nt, i, w);
        auto xe = extract_columns(ye.data(), d, 0, ne, i, w);
        Clustering clus(w, ksub, cost_cp);
        NarrowFlatIndex index(w);
        clus.train(nt, xt.data(), index);
        std::vector<float> dis(ne);
        std::vector<idx_t> assign(ne);
        index.search(ne, xe.data(), 1, dis.data(), assign.data());
        double err = std::accumulate(dis.begin(), dis.end(), 0.0) / ne;
        factors[a][b] = err / base_cost(i, w);
    });

    std::vector<float> costs(
            d * max_width, std::numeric_limits<float>::infinity());
    for (size_t s = 1; s <= max_width; s++) {
        size_t a = std::lower_bound(widths.begin(), widths.end(), s) -
                widths.begin();
        for (size_t i = 0; i + s <= d; i++) {
            double f = interpolate(positions[a], factors[a], i);
            if (widths[a] != s) {
                double f0 = interpolate(positions[a - 1], factors[a - 1], i);
                double t = double(s - widths[a - 1]) /
                        double(widths[a] - widths[a - 1]);
                f = f0 + t * (f - f0);
            }
            costs[i * max_width + s - 1] = f * base_cost(i, s);
        }
    }
    return costs;
}

void VariableSubspaceQuantizer::train(size_t n, const float* x) {
    FAISS_THROW_IF_NOT_FMT(
            n >= std::max(d, ksub),
            "VSPQ needs at least max(d, 2^nbits) = %zd training vectors, "
            "got %zd",
            std::max(d, ksub),
            n);

    if (do_pca) {
        train_centered_pca(n, d, x, mean, rotation);
        component_ids.clear();
    } else {
        std::vector<double> sum(d, 0);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < d; j++) {
                sum[j] += x[i * d + j];
            }
        }
        mean.resize(d);
        for (size_t j = 0; j < d; j++) {
            mean[j] = sum[j] / n;
        }
        rotation = LinearTransform();
        component_ids.resize(d);
        std::iota(component_ids.begin(), component_ids.end(), 0);
    }
    d_retained = d;

    // project the vectors that are used to train the codebooks
    size_t ns = n;
    const float* xs = fvecs_maybe_subsample(
            d, &ns, cp.max_points_per_centroid * ksub, x, verbose, cp.seed);
    std::unique_ptr<const float[]> del_xs(xs == x ? nullptr : xs);
    std::vector<float> y(ns * d);
    project(ns, xs, y.data());
    del_xs.reset();

    {
        std::vector<double> sum2(d, 0);
        for (size_t i = 0; i < ns; i++) {
            for (size_t j = 0; j < d; j++) {
                sum2[j] += double(y[i * d + j]) * y[i * d + j];
            }
        }
        variances.resize(d);
        for (size_t j = 0; j < d; j++) {
            variances[j] = sum2[j] / ns;
        }
    }
    if (!do_pca) {
        // sort the components by decreasing variance
        std::stable_sort(
                component_ids.begin(), component_ids.end(), [&](int a, int b) {
                    return variances[a] > variances[b];
                });
        std::sort(variances.begin(), variances.end(), std::greater<float>());
        std::vector<float> row(d);
        for (size_t i = 0; i < ns; i++) {
            float* yi = &y[i * d];
            for (size_t j = 0; j < d; j++) {
                row[j] = yi[component_ids[j]];
            }
            memcpy(yi, row.data(), d * sizeof(float));
        }
    }

    // choose the subspace widths
    std::vector<int> dims;
    if (partition_type == Partition_uniform) {
        dims.resize(M);
        for (size_t m = 0; m < M; m++) {
            // the narrower subspaces come first
            dims[m] = d / M + (m >= M - d % M);
        }
    } else if (partition_type == Partition_custom) {
        dims = custom_dims;
        FAISS_THROW_IF_NOT_FMT(
                dims.size() == M,
                "custom_dims should have size M=%zd, got %zd",
                M,
                dims.size());
        size_t sum = 0;
        for (int w : dims) {
            FAISS_THROW_IF_NOT_MSG(w >= 1, "custom_dims should be >= 1");
            sum += w;
        }
        FAISS_THROW_IF_NOT_FMT(
                sum <= d, "custom_dims sum to %zd, more than d=%zd", sum, d);
    } else {
        FAISS_THROW_IF_NOT(max_dsub >= 0);
        size_t max_width = max_dsub > 0
                ? size_t(max_dsub)
                : std::max(size_t(16), 4 * ((d + M - 1) / M));
        // leave at least one component to each of the other subspaces
        max_width = std::min(max_width, d - M + 1);
        auto costs = estimate_costs(ns, y.data(), max_width);
        dims = optimal_partition(d, M, max_width, costs, variances);
        if (verbose && max_width < d - M + 1 &&
            *std::max_element(dims.begin(), dims.end()) == int(max_width)) {
            printf("VSPQ: a subspace reached the max width %zd, consider "
                   "increasing max_dsub\n",
                   max_width);
        }
    }

    // store the subspaces by decreasing variance
    {
        std::vector<int> offsets(M);
        std::vector<double> sub_var(M);
        size_t ofs = 0;
        for (size_t m = 0; m < M; m++) {
            offsets[m] = static_cast<int>(ofs);
            for (int j = 0; j < dims[m]; j++) {
                sub_var[m] += variances[ofs++];
            }
        }
        d_retained = ofs;
        std::vector<int> order(M);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return sub_var[a] > sub_var[b];
        });
        subspace_dims.resize(M);
        subspace_offsets.resize(M);
        for (size_t m = 0; m < M; m++) {
            subspace_dims[m] = dims[order[m]];
            subspace_offsets[m] = offsets[order[m]];
        }
    }

    // drop the last components
    if (do_pca) {
        rotation.d_out = static_cast<int>(d_retained);
        rotation.A.resize(d_retained * d);
    } else {
        component_ids.resize(d_retained);
    }

    if (verbose) {
        printf("VSPQ: training %zd codebooks of size %zd on %zd vectors, "
               "retaining %zd / %zd components, subspace widths: [",
               M,
               ksub,
               ns,
               d_retained,
               d);
        for (size_t m = 0; m < M; m++) {
            printf("%d ", subspace_dims[m]);
        }
        printf("]\n");
    }

    centroids.resize(d_retained * ksub);
    parallel_tasks(M, [&](size_t m) {
        size_t w = subspace_dims[m];
        auto xsub = extract_columns(y.data(), d, 0, ns, subspace_offsets[m], w);
        Clustering clus(w, ksub, cp);
        NarrowFlatIndex index(w);
        clus.train(ns, xsub.data(), index);
        memcpy(centroids.data() + ksub * subspace_offsets[m],
               clus.centroids.data(),
               ksub * w * sizeof(float));
    });
}

void VariableSubspaceQuantizer::project(size_t n, const float* x, float* y)
        const {
    if (do_pca) {
        center_and_rotate(n, x, mean, rotation, y);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < d_retained; j++) {
            int c = component_ids[j];
            y[i * d_retained + j] = x[i * d + c] - mean[c];
        }
    }
}

std::vector<float> VariableSubspaceQuantizer::get_transposed_centroids() const {
    std::vector<float> ct(centroids.size());
    for (size_t m = 0; m < M; m++) {
        transpose_centroids(
                subspace_dims[m],
                ksub,
                get_centroids(m),
                ct.data() + ksub * subspace_offsets[m]);
    }
    return ct;
}

void VariableSubspaceQuantizer::compute_codes(
        const float* x,
        uint8_t* codes,
        size_t n) const {
    const std::vector<float> ct = get_transposed_centroids();
    const size_t bs = 4096;
    std::vector<float> y(std::min(n, bs) * d_retained);
    for (size_t i0 = 0; i0 < n; i0 += bs) {
        size_t i1 = std::min(n, i0 + bs);
        project(i1 - i0, x + i0 * d, y.data());
        with_selected_simd_levels<kKernelLevels>([&]<SIMDLevel SL>() {
#pragma omp parallel for if (i1 - i0 > 1)
            for (int64_t i = i0; i < static_cast<int64_t>(i1); i++) {
                const float* yi = &y[(i - i0) * d_retained];
                uint8_t* code = codes + i * code_size;
                PQEncoderGeneric encoder(code, static_cast<int>(nbits));
                for (size_t m = 0; m < M; m++) {
                    float dis;
                    encoder.encode(vspq_kernels::nearest<SL>(
                            subspace_dims[m],
                            ksub,
                            yi + subspace_offsets[m],
                            ct.data() + ksub * subspace_offsets[m],
                            &dis));
                }
            }
        });
    }
}

void VariableSubspaceQuantizer::decode(const uint8_t* codes, float* x, size_t n)
        const {
    const size_t bs = 4096;
    std::vector<float> y(std::min(n, bs) * d_retained);
    for (size_t i0 = 0; i0 < n; i0 += bs) {
        size_t i1 = std::min(n, i0 + bs);
        for (size_t i = i0; i < i1; i++) {
            PQDecoderGeneric decoder(
                    codes + i * code_size, static_cast<int>(nbits));
            for (size_t m = 0; m < M; m++) {
                size_t w = subspace_dims[m];
                memcpy(&y[(i - i0) * d_retained + subspace_offsets[m]],
                       get_centroids(m) + decoder.decode() * w,
                       w * sizeof(float));
            }
        }
        if (do_pca) {
            rotation.transform_transpose(i1 - i0, y.data(), x + i0 * d);
        } else {
            memset(x + i0 * d, 0, (i1 - i0) * d * sizeof(float));
            for (size_t i = i0; i < i1; i++) {
                for (size_t j = 0; j < d_retained; j++) {
                    x[i * d + component_ids[j]] = y[(i - i0) * d_retained + j];
                }
            }
        }
        for (size_t i = i0; i < i1; i++) {
            fvec_add(d, x + i * d, mean.data(), x + i * d);
        }
    }
}

void VariableSubspaceQuantizer::compute_distance_table(
        const float* x,
        float* dis_table,
        const float* transposed_centroids) const {
    std::vector<float> xc(d), y(d_retained), buffer;
    if (!transposed_centroids) {
        buffer = get_transposed_centroids();
        transposed_centroids = buffer.data();
    }
    fvec_sub(d, x, mean.data(), xc.data());
    project(1, x, y.data());
    with_selected_simd_levels<kKernelLevels>([&]<SIMDLevel SL>() {
        for (size_t m = 0; m < M; m++) {
            vspq_kernels::l2_table<SL>(
                    subspace_dims[m],
                    ksub,
                    y.data() + subspace_offsets[m],
                    transposed_centroids + ksub * subspace_offsets[m],
                    dis_table + m * ksub);
        }
    });
    // The dropped components of the query contribute a constant
    if (d_retained < d) {
        float dropped = std::max(
                0.0f,
                fvec_norm_L2sqr(xc.data(), d) -
                        fvec_norm_L2sqr(y.data(), d_retained));
        for (size_t j = 0; j < ksub; j++) {
            dis_table[j] += dropped;
        }
    }
}

void VariableSubspaceQuantizer::compute_inner_prod_table(
        const float* x,
        float* dis_table) const {
    std::vector<float> y(d_retained);
    if (do_pca) {
        rotation.apply_noalloc(1, x, y.data());
    } else {
        for (size_t j = 0; j < d_retained; j++) {
            y[j] = x[component_ids[j]];
        }
    }
    for (size_t m = 0; m < M; m++) {
        fvec_inner_products_ny(
                dis_table + m * ksub,
                y.data() + subspace_offsets[m],
                get_centroids(m),
                subspace_dims[m],
                ksub);
    }
    // decoded vector = mean + rotated (or permuted) centroids
    float ip_mean = fvec_inner_product(x, mean.data(), d);
    for (size_t j = 0; j < ksub; j++) {
        dis_table[j] += ip_mean;
    }
}

} // namespace faiss
