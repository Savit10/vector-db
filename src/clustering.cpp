#include "vdb/clustering.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "vdb/flat_index.h"  // l2_sq

namespace vdb {

// ---- Shared building blocks -------------------------------------------------

std::size_t nearest_l2(const float* x, const float* centers, std::size_t nc, std::size_t dim) {
    std::size_t best = 0;
    float best_d = std::numeric_limits<float>::infinity();
    for (std::size_t c = 0; c < nc; ++c) {
        float d = l2_sq(x, centers + c * dim, dim);
        if (d < best_d) { best_d = d; best = c; }
    }
    return best;
}

std::vector<float> random_init(const float* data, std::size_t n, std::size_t dim, std::size_t k,
                               std::mt19937& rng) {
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<float> cent(k * dim);
    for (std::size_t c = 0; c < k; ++c) std::copy_n(data + idx[c] * dim, dim, cent.data() + c * dim);
    return cent;
}

void split_centroid(float* centroids, std::size_t dim, std::size_t donor, std::size_t target) {
    constexpr float kEps = 1.0f / 1024.0f;
    float* src = centroids + donor * dim;
    float* dst = centroids + target * dim;
    for (std::size_t j = 0; j < dim; ++j) {
        float sign = (j % 2 == 0) ? 1.0f : -1.0f;
        dst[j] = src[j] * (1.0f + sign * kEps);
        src[j] = src[j] * (1.0f - sign * kEps);
    }
}

double kmeans_mse(const float* data, std::size_t n, std::size_t dim,
                  const std::vector<float>& centroids) {
    if (n == 0 || dim == 0) return 0.0;
    std::size_t k = centroids.size() / dim;
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float* x = data + i * dim;
        total += l2_sq(x, centroids.data() + nearest_l2(x, centroids.data(), k, dim) * dim, dim);
    }
    return total / static_cast<double>(n);
}

// ---- Lloyd ------------------------------------------------------------------

std::vector<float> kmeans_lloyd(const float* data, std::size_t n, std::size_t dim, std::size_t k,
                                std::size_t max_iters, unsigned seed, ClusteringStats* stats) {
    std::mt19937 rng(seed);
    std::vector<float> cent = random_init(data, n, dim, k, rng);

    std::vector<std::size_t> assign(n, k);  // k = "unassigned"
    std::vector<std::size_t> counts(k);
    std::vector<double> sums(k * dim);      // double: summing ~100k floats loses precision
    ClusteringStats st;

    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        // Assignment step: each point goes to its nearest centroid.
        std::size_t changed = 0;
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t c = nearest_l2(data + i * dim, cent.data(), k, dim);
            if (c != assign[i]) { assign[i] = c; ++changed; }
        }
        if (changed == 0) break;  // converged: centroids would not move
        ++st.iterations;

        // Update step: each centroid moves to the mean of its points.
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(sums.begin(), sums.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t c = assign[i];
            ++counts[c];
            const float* x = data + i * dim;
            double* s = sums.data() + c * dim;
            for (std::size_t j = 0; j < dim; ++j) s[j] += x[j];
        }
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] == 0) continue;
            float* dst = cent.data() + c * dim;
            const double* s = sums.data() + c * dim;
            for (std::size_t j = 0; j < dim; ++j) dst[j] = static_cast<float>(s[j] / counts[c]);
        }

        // Empty clusters: split the currently largest cluster in two, so the
        // next assignment step divides its points between them (as Faiss does).
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] != 0) continue;
            std::size_t big = static_cast<std::size_t>(
                std::max_element(counts.begin(), counts.end()) - counts.begin());
            split_centroid(cent.data(), dim, big, c);
            counts[c] = counts[big] / 2;
            counts[big] -= counts[c];
            ++st.revivals;
        }
    }

    if (stats) *stats = st;
    return cent;
}

// ---- e-means recipe ---------------------------------------------------------

namespace {

std::size_t round_power_of_two(double v) {
    if (v <= 1.0) return 1;
    std::size_t low = std::size_t{1} << static_cast<unsigned>(std::floor(std::log2(v)));
    std::size_t high = 2 * low;
    return (v / static_cast<double>(low) < static_cast<double>(high) / v) ? low : high;
}

}  // namespace

EmeansRecipe emeans_recipe(std::size_t n, std::size_t dim, std::size_t k, double nepochs) {
    const double N = static_cast<double>(n), K = static_cast<double>(k), T = nepochs;

    // Batch law B = C * k^0.134749 * n^0.876473 * T^0.813344. The "quality" law
    // (8x smaller C) is Faiss' auto choice at dim <= 16; "throughput" otherwise.
    const bool quality = dim <= 16;
    const double C = quality ? 0.00439175 : 0.035134;
    std::size_t B = round_power_of_two(C * std::pow(K, 0.134749) * std::pow(N, 0.876473) *
                                       std::pow(T, 0.813344));
    B = std::min(B, quality ? n / 2 : round_power_of_two(N / 2));
    B = std::max<std::size_t>(1, std::min(B, n));

    // Step law alpha0 = 0.8244 * k^-0.4617 * B^0.9003 * n^-0.4498 * T^-0.1057, in [1e-4, 1].
    double a = 0.8244 * std::pow(K, -0.4617) * std::pow(static_cast<double>(B), 0.9003) *
               std::pow(N, -0.4498) * std::pow(T, -0.1057);

    EmeansRecipe r;
    r.batch_size = B;
    r.alpha0 = std::clamp(a, 1e-4, 1.0);
    r.steps_per_epoch = n / B;
    r.total_steps = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(nepochs * static_cast<double>(r.steps_per_epoch))));
    return r;
}

double emeans_alpha(double alpha0, std::size_t step, std::size_t total_steps) {
    constexpr double kMinFactor = 0.1;
    double frac = static_cast<double>(std::min(step, total_steps)) /
                  static_cast<double>(std::max<std::size_t>(1, total_steps));
    double cosine = 0.5 * (1.0 + std::cos(M_PI * frac));
    return alpha0 * (kMinFactor + (1.0 - kMinFactor) * cosine);
}

// ---- e-means ----------------------------------------------------------------

std::vector<float> kmeans_emeans(const float* data, std::size_t n, std::size_t dim, std::size_t k,
                                 double nepochs, unsigned seed, ClusteringStats* stats) {
    // Decisions:
    //  - Rows past the last full batch (n % batch_size) are skipped for that epoch;
    //    each epoch reshuffles, so a different tail is skipped each time.
    //  - "Last epoch" is the final pass of the epoch loop (it may be partial when
    //    nepochs is fractional). A cluster revived during it has its exact
    //    accumulators reset (donor and target), so its final mean only covers
    //    points assigned after the split.
    //  - One mt19937 seeded once drives init, every shuffle and every donor draw.
    const EmeansRecipe r = emeans_recipe(n, dim, k, nepochs);
    const std::size_t B = r.batch_size;
    std::mt19937 rng(seed);
    std::vector<float> cent = random_init(data, n, dim, k, rng);

    // Running EMA state: mass N_j and sum S_j, with c_j = S_j / N_j.
    std::vector<double> N(k, std::ldexp(1.0, -16));
    std::vector<double> S(k * dim);
    for (std::size_t c = 0; c < k; ++c)
        for (std::size_t j = 0; j < dim; ++j) S[c * dim + j] = cent[c * dim + j] * N[c];

    // Per-batch accumulators and exact last-epoch accumulators.
    std::vector<double> bn(k), bs(k * dim);
    std::vector<std::size_t> exact_n(k);
    std::vector<double> exact_s(k * dim);

    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    const std::size_t nepoch_loops = (r.total_steps + r.steps_per_epoch - 1) / r.steps_per_epoch;
    ClusteringStats st;
    std::size_t step = 0;

    auto refresh_centroid = [&](std::size_t c) {
        for (std::size_t j = 0; j < dim; ++j)
            cent[c * dim + j] = static_cast<float>(S[c * dim + j] / N[c]);
    };

    auto revive = [&](bool last_epoch) {
        double total = std::accumulate(N.begin(), N.end(), 0.0);
        double thresh = 0.1 * total / static_cast<double>(k);
        for (std::size_t t = 0; t < k; ++t) {
            if (N[t] >= thresh) continue;
            // Sample a donor in proportion to mass, among healthy clusters.
            double wsum = 0.0;
            for (std::size_t c = 0; c < k; ++c) if (c != t && N[c] >= thresh) wsum += N[c];
            if (wsum <= 0.0) return;
            double u = unif(rng) * wsum;
            std::size_t donor = k;
            for (std::size_t c = 0; c < k; ++c) {
                if (c == t || N[c] < thresh) continue;
                donor = c;
                u -= N[c];
                if (u < 0.0) break;
            }
            split_centroid(cent.data(), dim, donor, t);
            N[donor] *= 0.5;
            N[t] = N[donor];
            for (std::size_t c : {donor, t})
                for (std::size_t j = 0; j < dim; ++j) S[c * dim + j] = cent[c * dim + j] * N[c];
            if (last_epoch) {
                for (std::size_t c : {donor, t}) {
                    exact_n[c] = 0;
                    std::fill_n(exact_s.begin() + c * dim, dim, 0.0);
                }
            }
            ++st.revivals;
        }
    };

    for (std::size_t epoch = 0; epoch < nepoch_loops && step < r.total_steps; ++epoch) {
        const bool last_epoch = epoch + 1 == nepoch_loops;
        std::shuffle(order.begin(), order.end(), rng);
        for (std::size_t b = 0; b < r.steps_per_epoch && step < r.total_steps; ++b) {
            std::fill(bn.begin(), bn.end(), 0.0);
            std::fill(bs.begin(), bs.end(), 0.0);
            for (std::size_t i = b * B; i < (b + 1) * B; ++i) {
                const float* x = data + order[i] * dim;
                std::size_t c = nearest_l2(x, cent.data(), k, dim);
                bn[c] += 1.0;
                double* s = bs.data() + c * dim;
                for (std::size_t j = 0; j < dim; ++j) s[j] += x[j];
                if (last_epoch) {
                    ++exact_n[c];
                    double* e = exact_s.data() + c * dim;
                    for (std::size_t j = 0; j < dim; ++j) e[j] += x[j];
                }
            }

            const double a = emeans_alpha(r.alpha0, step, r.total_steps);
            for (std::size_t c = 0; c < k; ++c) {
                N[c] = (1.0 - a) * N[c] + a * bn[c];
                for (std::size_t j = 0; j < dim; ++j)
                    S[c * dim + j] = (1.0 - a) * S[c * dim + j] + a * bs[c * dim + j];
                refresh_centroid(c);
            }
            ++step;
            if (step % 5 == 0 && step < r.total_steps) revive(last_epoch);
        }
    }

    // Finish with exact last-epoch means where a cluster received points.
    for (std::size_t c = 0; c < k; ++c) {
        if (exact_n[c] == 0) continue;
        for (std::size_t j = 0; j < dim; ++j)
            cent[c * dim + j] = static_cast<float>(exact_s[c * dim + j] / exact_n[c]);
    }

    st.iterations = step;
    if (stats) *stats = st;
    return cent;
}

// ---- Dispatch ---------------------------------------------------------------

std::vector<float> kmeans(const float* data, std::size_t n, std::size_t dim, std::size_t k,
                          const ClusteringParams& params, ClusteringStats* stats) {
    if (k == 0) throw std::invalid_argument("kmeans: k must be > 0");
    if (n < k) throw std::invalid_argument("kmeans: need at least k training vectors");
    switch (params.method) {
        case ClusteringMethod::Lloyd:
            return kmeans_lloyd(data, n, dim, k, params.lloyd_iters, params.seed, stats);
        case ClusteringMethod::Emeans:
            return kmeans_emeans(data, n, dim, k, params.emeans_epochs, params.seed, stats);
    }
    throw std::invalid_argument("kmeans: unknown method");
}

}  // namespace vdb
