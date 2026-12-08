// Tests for the clustering module (include/vdb/clustering.h).
// The "e-means:" tests fail until kmeans_emeans is implemented; they are its spec.
#include <cmath>
#include <set>

#include "test_util.h"
#include "vdb/clustering.h"
#include "vdb/ivf_index.h"

using namespace vdb;

template <typename F>
static bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

static bool near(double a, double b, double rel = 1e-9) {
    return std::fabs(a - b) <= rel * std::max(1.0, std::fabs(b));
}

// How many training points each centroid receives.
static std::vector<std::size_t> cluster_sizes(const std::vector<float>& data, std::size_t n,
                                              std::size_t dim, const std::vector<float>& cent) {
    std::size_t k = cent.size() / dim;
    std::vector<std::size_t> sizes(k);
    for (std::size_t i = 0; i < n; ++i) ++sizes[nearest_l2(&data[i * dim], cent.data(), k, dim)];
    return sizes;
}

static bool all_finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

static ClusteringParams emeans_params(double epochs = 5.0, unsigned seed = 42) {
    ClusteringParams p;
    p.method = ClusteringMethod::Emeans;
    p.emeans_epochs = epochs;
    p.seed = seed;
    return p;
}

int main() {
    // ---- Building blocks -----------------------------------------------------

    run("random_init picks k distinct training rows", [] {
        const std::size_t n = 200, dim = 6, k = 50;
        auto data = random_vectors(n, dim, 1);
        std::mt19937 rng(3);
        auto cent = random_init(data.data(), n, dim, k, rng);
        CHECK(cent.size() == k * dim);
        std::set<std::size_t> rows;
        for (std::size_t c = 0; c < k; ++c) {
            std::size_t r = nearest_l2(&cent[c * dim], data.data(), n, dim);
            CHECK(l2_sq(&cent[c * dim], &data[r * dim], dim) == 0.0f);  // an exact copy of a row
            rows.insert(r);
        }
        CHECK(rows.size() == k);  // without replacement
    });

    run("kmeans_mse: zero when every point is a centroid; matches a hand computation", [] {
        const std::size_t n = 30, dim = 4;
        auto data = random_vectors(n, dim, 2);
        CHECK(kmeans_mse(data.data(), n, dim, data) == 0.0);

        std::vector<float> pts = {0, 0, 2, 0, 10, 0};  // 3 points in 2-D
        std::vector<float> cent = {1, 0, 10, 0};       // errors 1, 1, 0
        CHECK(near(kmeans_mse(pts.data(), 3, 2, cent), 2.0 / 3.0));
    });

    run("split_centroid: two distinct centroids, symmetric around the donor", [] {
        const std::size_t dim = 5;
        std::vector<float> cent = {1, 2, 3, 4, 5, 0, 0, 0, 0, 0};
        std::vector<float> orig(cent.begin(), cent.begin() + dim);
        split_centroid(cent.data(), dim, 0, 1);
        bool differ = false;
        for (std::size_t j = 0; j < dim; ++j) {
            differ |= cent[j] != cent[dim + j];
            CHECK(std::fabs(0.5f * (cent[j] + cent[dim + j]) - orig[j]) < 1e-5f);
        }
        CHECK(differ);
    });

    // ---- e-means recipe (values from Faiss contrib/e_means/base.py laws) -------

    run("emeans_recipe: SIFT-sized problem (n=100k, d=128, k=1024)", [] {
        auto r = emeans_recipe(100000, 128, 1024, 5.0);
        CHECK(r.batch_size == 8192);
        CHECK(r.steps_per_epoch == 12);
        CHECK(r.total_steps == 60);
        CHECK(std::fabs(r.alpha0 - 0.532876) < 1e-5);

        auto r25 = emeans_recipe(100000, 128, 1024, 25.0);
        CHECK(r25.batch_size == 32768);
        CHECK(r25.alpha0 == 1.0);  // clamped

        auto r_frac = emeans_recipe(100000, 128, 1024, 2.5);  // fractional epochs
        CHECK(r_frac.batch_size == 4096);
        CHECK(r_frac.total_steps == 60);
        CHECK(std::fabs(r_frac.alpha0 - 0.307205) < 1e-5);
    });

    run("emeans_recipe: quality law at d <= 16, batch never exceeds n/2", [] {
        auto low_d = emeans_recipe(4000, 8, 16, 5.0);
        CHECK(low_d.batch_size == 32);
        CHECK(low_d.total_steps == 625);
        CHECK(std::fabs(low_d.alpha0 - 0.105001) < 1e-5);

        auto high_d = emeans_recipe(4000, 32, 8, 5.0);
        CHECK(high_d.batch_size == 256);
        CHECK(std::fabs(high_d.alpha0 - 0.940226) < 1e-5);

        for (std::size_t n : {16, 100, 1000, 50000}) {
            auto r = emeans_recipe(n, 64, 8, 25.0);
            CHECK(r.batch_size >= 1 && r.batch_size <= n / 2 + 1);
            CHECK(r.steps_per_epoch >= 1);
            CHECK(r.alpha0 > 0 && r.alpha0 <= 1.0);
        }
    });

    run("emeans_alpha: cosine from alpha0 down to alpha0/10, monotone", [] {
        const double a0 = 0.6;
        const std::size_t T = 100;
        CHECK(near(emeans_alpha(a0, 0, T), a0));
        CHECK(near(emeans_alpha(a0, T / 2, T), a0 * 0.55));
        CHECK(near(emeans_alpha(a0, T, T), a0 * 0.1));
        CHECK(near(emeans_alpha(a0, 10 * T, T), a0 * 0.1));  // clamps past the end
        double prev = 2.0;
        for (std::size_t s = 0; s <= T; ++s) {
            double a = emeans_alpha(a0, s, T);
            CHECK(a <= prev);
            prev = a;
        }
    });

    // ---- Lloyd ---------------------------------------------------------------

    run("kmeans: rejects k == 0 and n < k", [] {
        auto data = random_vectors(10, 4, 4);
        CHECK(throws([&] { kmeans(data.data(), 10, 4, 0, {}); }));
        CHECK(throws([&] { kmeans(data.data(), 10, 4, 11, {}); }));
        CHECK(throws([&] { kmeans(data.data(), 10, 4, 11, emeans_params()); }));
    });

    // Blob tests use k > #blobs. With k == #blobs, random init often puts two
    // centroids in one blob and none in another, and both Lloyd and e-means stay
    // stuck there (loss 10-80x the noise floor depending on the seed).
    run("Lloyd: recovers well-separated blobs (loss ~ noise variance * dim)", [] {
        const std::size_t n = 4000, dim = 16, k = 32;
        auto data = clustered_vectors(n, dim, 4, 5);
        auto cent = kmeans(data.data(), n, dim, k, {});
        double mse = kmeans_mse(data.data(), n, dim, cent);
        std::printf("    Lloyd mse=%.3f (ideal ~%zu)\n", mse, dim);
        CHECK(mse < 1.2 * dim);
    });

    run("Lloyd: deterministic for a fixed seed", [] {
        const std::size_t n = 1000, dim = 8, k = 16;
        auto data = random_vectors(n, dim, 6);
        CHECK(kmeans(data.data(), n, dim, k, {}) == kmeans(data.data(), n, dim, k, {}));
    });

    // ---- e-means (spec for kmeans_emeans) --------------------------------------

    run("e-means: returns k finite centroids; n == k works", [] {
        const std::size_t dim = 12, k = 20;
        auto data = random_vectors(500, dim, 7);
        auto cent = kmeans(data.data(), 500, dim, k, emeans_params());
        CHECK(cent.size() == k * dim);
        CHECK(all_finite(cent));

        auto tiny = kmeans(data.data(), k, dim, k, emeans_params());
        CHECK(tiny.size() == k * dim);
        CHECK(all_finite(tiny));
    });

    run("e-means: deterministic for a fixed seed, different for another", [] {
        const std::size_t n = 2000, dim = 24, k = 32;
        auto data = random_vectors(n, dim, 8);
        auto a = kmeans(data.data(), n, dim, k, emeans_params(5.0, 1));
        auto b = kmeans(data.data(), n, dim, k, emeans_params(5.0, 1));
        auto c = kmeans(data.data(), n, dim, k, emeans_params(5.0, 2));
        CHECK(a == b);
        CHECK(a != c);
    });

    run("e-means: recovers well-separated blobs like Lloyd", [] {
        const std::size_t n = 4000, dim = 32, k = 32;
        auto data = clustered_vectors(n, dim, 4, 9);
        auto cent = kmeans(data.data(), n, dim, k, emeans_params());
        double mse = kmeans_mse(data.data(), n, dim, cent);
        std::printf("    e-means mse=%.3f (ideal ~%zu)\n", mse, dim);
        CHECK(mse < 1.2 * dim);
    });

    run("e-means: loss within 3% of Lloyd on unstructured data, both d regimes", [] {
        struct Case { std::size_t n, dim, k; };
        for (Case cs : {Case{8000, 32, 64}, Case{8000, 8, 64}}) {
            auto data = random_vectors(cs.n, cs.dim, 10);
            ClusteringStats ls, es;
            auto lc = kmeans(data.data(), cs.n, cs.dim, cs.k, {}, &ls);
            auto ec = kmeans(data.data(), cs.n, cs.dim, cs.k, emeans_params(), &es);
            double lm = kmeans_mse(data.data(), cs.n, cs.dim, lc);
            double em = kmeans_mse(data.data(), cs.n, cs.dim, ec);
            std::printf("    d=%zu: Lloyd %.4f (%zu rounds)  e-means %.4f (%zu steps, %zu revivals)\n",
                        cs.dim, lm, ls.iterations, em, es.iterations, es.revivals);
            CHECK(em <= 1.03 * lm);
            CHECK(es.iterations == emeans_recipe(cs.n, cs.dim, cs.k, 5.0).total_steps);
        }
    });

    run("e-means: no dead clusters after training", [] {
        // Few big blobs, many centroids: random init puts several centroids in one
        // blob, and some get starved. Revival + last-epoch means should leave every
        // centroid with at least one training point.
        const std::size_t n = 6000, dim = 32, k = 64;
        auto data = clustered_vectors(n, dim, 4, 11);
        auto cent = kmeans(data.data(), n, dim, k, emeans_params());
        auto sizes = cluster_sizes(data, n, dim, cent);
        std::size_t empty = 0;
        for (auto s : sizes) empty += s == 0;
        std::printf("    empty clusters: %zu of %zu\n", empty, k);
        CHECK(empty == 0);
    });

    run("e-means IVF: nprobe == nlist still matches FlatIndex exactly", [] {
        const std::size_t n = 2000, dim = 24, nlist = 16, nq = 20, k = 10;
        auto data = random_vectors(n, dim, 12);
        IVFIndex ivf(dim, nlist, Metric::L2, emeans_params());
        ivf.train(data.data(), n);
        ivf.add(data.data(), sequential_ids(n));
        FlatIndex flat(dim);
        flat.add(data.data(), sequential_ids(n));
        auto queries = random_vectors(nq, dim, 13);
        for (std::size_t q = 0; q < nq; ++q) {
            auto a = ivf.search(&queries[q * dim], k, nlist);
            auto b = flat.search(&queries[q * dim], k);
            CHECK(a.size() == b.size());
            for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) CHECK(a[i].id == b[i].id);
        }
    });

    return report();
}
