// Tests for IVFIndex. Expected interface (include/vdb/ivf_index.h):
//
//   IVFIndex(std::size_t dim, std::size_t nlist, Metric metric = Metric::L2);
//   void train(const float* data, std::size_t n);   // k-means; throws if n < nlist
//   bool is_trained() const;
//   void add(const float* data, const std::vector<VectorId>& ids);   // throws std::logic_error if untrained
//   std::vector<SearchResult> search(const float* query, std::size_t k, std::size_t nprobe) const;
//   std::vector<std::vector<SearchResult>>
//       search_batch(const float* queries, std::size_t nq, std::size_t k, std::size_t nprobe) const;
//   std::size_t size() const;
//   std::size_t nlist() const;
//
// Conventions: nprobe == 0 or k == 0 returns no results; nprobe > nlist behaves like nprobe == nlist.
#include <cmath>
#include <set>

#include "test_util.h"
#include "vdb/ivf_index.h"

using namespace vdb;

// `nclusters` well-separated Gaussian blobs: centers ~N(0, 10^2), points = center + N(0, 1).
static std::vector<float> clustered(std::size_t n, std::size_t dim, std::size_t nclusters,
                                    unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd;
    std::vector<float> centers(nclusters * dim);
    for (auto& c : centers) c = 10.0f * nd(rng);
    std::vector<float> v(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t c = i % nclusters;
        for (std::size_t j = 0; j < dim; ++j) v[i * dim + j] = centers[c * dim + j] + nd(rng);
    }
    return v;
}

template <typename F>
static bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

static double recall_vs_flat(const IVFIndex& ivf, const FlatIndex& flat,
                             const std::vector<float>& queries, std::size_t nq, std::size_t dim,
                             std::size_t k, std::size_t nprobe) {
    std::size_t hits = 0, total = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        std::set<VectorId> truth;
        for (auto& r : flat.search(&queries[q * dim], k)) truth.insert(r.id);
        for (auto& r : ivf.search(&queries[q * dim], k, nprobe)) hits += truth.count(r.id);
        total += truth.size();
    }
    return total ? static_cast<double>(hits) / static_cast<double>(total) : 1.0;
}

int main() {
    run("lifecycle: untrained index rejects add/search; train flips is_trained", [] {
        const std::size_t dim = 8, nlist = 4;
        IVFIndex ivf(dim, nlist);
        CHECK(!ivf.is_trained());
        CHECK(ivf.nlist() == nlist);
        CHECK(ivf.size() == 0);

        auto data = random_vectors(100, dim, 1);
        float q[dim] = {};
        CHECK(throws([&] { ivf.add(data.data(), sequential_ids(100)); }));
        CHECK(throws([&] { ivf.search(q, 5, 1); }));

        ivf.train(data.data(), 100);
        CHECK(ivf.is_trained());
        CHECK(ivf.size() == 0); // training does not add vectors
    });

    run("train: throws when there are fewer training points than lists", [] {
        IVFIndex ivf(4, 16);
        auto data = random_vectors(10, 4, 2);
        CHECK(throws([&] { ivf.train(data.data(), 10); }));
        CHECK(!ivf.is_trained());
    });

    run("nprobe == nlist matches FlatIndex exactly (L2)", [] {
        const std::size_t n = 2000, dim = 24, nlist = 16, nq = 25, k = 10;
        auto data = random_vectors(n, dim, 3);
        IVFIndex ivf(dim, nlist);
        ivf.train(data.data(), n);
        ivf.add(data.data(), sequential_ids(n));
        FlatIndex flat(dim);
        flat.add(data.data(), sequential_ids(n));

        auto queries = random_vectors(nq, dim, 4);
        for (std::size_t q = 0; q < nq; ++q) {
            auto a = ivf.search(&queries[q * dim], k, nlist);
            auto b = flat.search(&queries[q * dim], k);
            CHECK(a.size() == b.size());
            for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                CHECK(a[i].id == b[i].id);
                CHECK(std::fabs(a[i].distance - b[i].distance) <= 1e-4f * (1 + std::fabs(b[i].distance)));
            }
        }
    });

    run("nprobe == nlist matches FlatIndex exactly (inner product)", [] {
        const std::size_t n = 1500, dim = 16, nlist = 8, nq = 20, k = 5;
        auto data = random_vectors(n, dim, 5);
        IVFIndex ivf(dim, nlist, Metric::InnerProduct);
        ivf.train(data.data(), n);
        ivf.add(data.data(), sequential_ids(n));
        FlatIndex flat(dim, Metric::InnerProduct);
        flat.add(data.data(), sequential_ids(n));
        auto queries = random_vectors(nq, dim, 6);
        CHECK(recall_vs_flat(ivf, flat, queries, nq, dim, k, nlist) == 1.0);
    });

    run("every added vector lands in exactly one list (size and full scan)", [] {
        const std::size_t dim = 8, nlist = 10;
        IVFIndex ivf(dim, nlist);
        auto train = random_vectors(300, dim, 7);
        ivf.train(train.data(), 300);
        // two add() calls, non-sequential ids, data different from the training set
        ivf.add(random_vectors(120, dim, 8).data(), sequential_ids(120, 1000));
        ivf.add(random_vectors(80, dim, 9).data(), sequential_ids(80, 50000));
        CHECK(ivf.size() == 200);

        float q[dim] = {};
        auto all = ivf.search(q, 1000, nlist); // k > size: should return every vector once
        CHECK(all.size() == 200);
        std::set<VectorId> seen;
        for (auto& r : all) seen.insert(r.id);
        CHECK(seen.size() == 200);
        CHECK(seen.count(1000) && seen.count(1119) && seen.count(50000) && seen.count(50079));
    });

    run("recall never decreases as nprobe grows", [] {
        const std::size_t n = 3000, dim = 16, nlist = 32, nq = 40, k = 10;
        auto data = random_vectors(n, dim, 10);
        IVFIndex ivf(dim, nlist);
        ivf.train(data.data(), n);
        ivf.add(data.data(), sequential_ids(n));
        FlatIndex flat(dim);
        flat.add(data.data(), sequential_ids(n));
        auto queries = random_vectors(nq, dim, 11);

        double prev = -1;
        for (std::size_t nprobe : {1, 2, 4, 8, 16, 32}) {
            double r = recall_vs_flat(ivf, flat, queries, nq, dim, k, nprobe);
            CHECK(r >= prev);
            prev = r;
        }
        CHECK(prev == 1.0); // nprobe == nlist is exhaustive
    });

    run("clustered data: a small nprobe already gives high recall", [] {
        const std::size_t n = 4000, dim = 32, nclusters = 8, nq = 50, k = 10;
        auto data = clustered(n, dim, nclusters, 12);
        IVFIndex ivf(dim, nclusters);
        ivf.train(data.data(), n);
        ivf.add(data.data(), sequential_ids(n));
        FlatIndex flat(dim);
        flat.add(data.data(), sequential_ids(n));
        auto queries = clustered(nq, dim, nclusters, 12); // same centers, fresh noise
        double r = recall_vs_flat(ivf, flat, queries, nq, dim, k, 2);
        std::printf("    recall@%zu with nprobe=2 of %zu: %.3f\n", k, nclusters, r);
        CHECK(r >= 0.8); // k-means should roughly recover the 8 blobs
    });

    run("search_batch matches search for every query", [] {
        const std::size_t n = 2000, dim = 20, nlist = 16, nq = 33, k = 7, nprobe = 4;
        auto data = random_vectors(n, dim, 13);
        IVFIndex ivf(dim, nlist);
        ivf.train(data.data(), n);
        ivf.add(data.data(), sequential_ids(n));
        auto queries = random_vectors(nq, dim, 14);
        auto batch = ivf.search_batch(queries.data(), nq, k, nprobe);
        CHECK(batch.size() == nq);
        for (std::size_t q = 0; q < std::min(nq, batch.size()); ++q) {
            auto ref = ivf.search(&queries[q * dim], k, nprobe);
            CHECK(batch[q].size() == ref.size());
            for (std::size_t i = 0; i < std::min(ref.size(), batch[q].size()); ++i)
                CHECK(batch[q][i].id == ref[i].id);
        }
    });

    run("edge cases: k=0, nprobe=0, nprobe>nlist, empty lists, nq=0", [] {
        const std::size_t dim = 8, nlist = 4;
        IVFIndex ivf(dim, nlist);
        auto data = random_vectors(200, dim, 15);
        ivf.train(data.data(), 200);
        float q[dim] = {};

        CHECK(ivf.search(q, 5, 2).empty()); // trained, but nothing added yet
        ivf.add(data.data(), sequential_ids(200));

        CHECK(ivf.search(q, 0, 2).empty());
        CHECK(ivf.search(q, 5, 0).empty());

        auto clamped = ivf.search(q, 10, 100);
        auto full = ivf.search(q, 10, nlist);
        CHECK(clamped.size() == full.size());
        for (std::size_t i = 0; i < std::min(clamped.size(), full.size()); ++i)
            CHECK(clamped[i].id == full[i].id);

        CHECK(ivf.search_batch(q, 0, 5, 2).empty());
        auto b = ivf.search_batch(q, 1, 0, 2);
        CHECK(b.size() == 1 && b[0].empty());
    });

    return report();
}
