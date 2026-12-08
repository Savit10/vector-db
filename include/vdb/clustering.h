// k-means variants used to train coarse quantizers (IVF now, IVF-PQ later).
// All functions cluster under L2 and return k centroids, row-major (k * dim floats).
#pragma once
#include <cstddef>
#include <random>
#include <vector>

namespace vdb {

enum class ClusteringMethod { Lloyd, Emeans };

struct ClusteringParams {
    ClusteringMethod method = ClusteringMethod::Lloyd;
    std::size_t lloyd_iters = 20;  // max Lloyd rounds (stops early on convergence)
    double emeans_epochs = 5.0;    // passes over the data; Faiss default is 5
    unsigned seed = 42;
};

struct ClusteringStats {
    std::size_t iterations = 0;  // Lloyd rounds run, or e-means mini-batch updates
    std::size_t revivals = 0;    // empty/small clusters re-seeded by splitting another
};

// Classic Lloyd k-means: Forgy init, assign-all / recompute-means rounds.
std::vector<float> kmeans_lloyd(const float* data, std::size_t n, std::size_t dim, std::size_t k,
                                std::size_t max_iters, unsigned seed,
                                ClusteringStats* stats = nullptr);

// e-means (Bessa et al. 2026, arXiv:2611.09501; Faiss contrib/e_means):
// mini-batch k-means with per-cluster EMA counts and sums, cosine step decay,
// mass-based revival, and exact last-epoch means.
std::vector<float> kmeans_emeans(const float* data, std::size_t n, std::size_t dim, std::size_t k,
                                 double nepochs, unsigned seed, ClusteringStats* stats = nullptr);

// Dispatches on params.method. Throws std::invalid_argument if k == 0 or n < k.
std::vector<float> kmeans(const float* data, std::size_t n, std::size_t dim, std::size_t k,
                          const ClusteringParams& params, ClusteringStats* stats = nullptr);

// ---- Shared building blocks -------------------------------------------------

// Index of the row in `centers` (nc rows of `dim`) closest to x under L2.
std::size_t nearest_l2(const float* x, const float* centers, std::size_t nc, std::size_t dim);

// Forgy init: k distinct rows of `data`, sampled uniformly without replacement.
std::vector<float> random_init(const float* data, std::size_t n, std::size_t dim, std::size_t k,
                               std::mt19937& rng);

// Splits cluster `donor` in two: `target` becomes a copy of the donor's centroid
// nudged by +eps on even coordinates / -eps on odd ones (relative), and the donor
// is nudged the opposite way, so the next assignment divides the donor's points.
void split_centroid(float* centroids, std::size_t dim, std::size_t donor, std::size_t target);

// Mean squared L2 distance from each point to its nearest centroid (the k-means loss).
double kmeans_mse(const float* data, std::size_t n, std::size_t dim,
                  const std::vector<float>& centroids);

// ---- e-means recipe (Faiss contrib/e_means/base.py) --------------------------

struct EmeansRecipe {
    std::size_t batch_size = 0;
    double alpha0 = 0;             // peak EMA step
    std::size_t steps_per_epoch = 0;  // floor(n / batch_size)
    std::size_t total_steps = 0;      // max(1, round(nepochs * steps_per_epoch))
};

// Batch from the scaling law (the "quality" law for dim <= 16, "throughput" otherwise),
// rounded to a power of two and capped near n/2; alpha0 from the step law, in [1e-4, 1].
EmeansRecipe emeans_recipe(std::size_t n, std::size_t dim, std::size_t k, double nepochs);

// Cosine-annealed step: alpha0 at step 0, down to 0.1 * alpha0 at total_steps.
double emeans_alpha(double alpha0, std::size_t step, std::size_t total_steps);

}  // namespace vdb
