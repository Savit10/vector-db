// Recall/QPS benchmark on SIFT1M.
// Usage: ./bench_sift [nq=1000] [data_dir=data/sift]
//
// Brute force over 1M vectors is slow (~1M x nq distance computations), so the
// default uses the first 1000 of the 10k queries. Approximate indexes (IVF, HNSW)
// get added here as extra rows, so they all go through the same evaluate() code.
//
// Flat scores R@1 ~0.99, not 1.0: SIFT has exact distance ties, and the official
// ground truth breaks them differently. Checked: every R@1 miss is a tie.
// Treat Flat's numbers as the recall ceiling for approximate indexes.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "eval.h"
#include "vdb/flat_index.h"

// IVF rows appear automatically once the header exists.
#if __has_include("vdb/ivf_index.h")
#include "vdb/ivf_index.h"
#define VDB_HAVE_IVF 1
#endif

using namespace vdb;
using namespace vdb::bench;

#ifdef VDB_HAVE_IVF
static double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
#endif

int main(int argc, char** argv) {
    std::size_t nq = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 1000;
    std::string dir = argc > 2 ? argv[2] : "data/sift";

    auto t0 = std::chrono::steady_clock::now();
    FloatMatrix base = read_fvecs(dir + "/sift_base.fvecs");
    FloatMatrix queries = read_fvecs(dir + "/sift_query.fvecs", nq);
    IntMatrix gt = read_ivecs(dir + "/sift_groundtruth.ivecs", nq);
    double load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("SIFT1M: base %zu x %zu, queries %zu, ground truth top-%zu  (loaded in %.1fs)\n\n",
                base.n, base.dim, queries.n, gt.dim, load);

    std::vector<VectorId> ids(base.n);
    for (std::size_t i = 0; i < base.n; ++i) ids[i] = static_cast<VectorId>(i);

    FlatIndex flat(base.dim);
    flat.add(base.data.data(), ids);

    print_header();
    auto e = evaluate(
        [&](const float* q, std::size_t n, std::size_t k) { return flat.search_batch(q, n, k); },
        queries, gt, 100);
    print_row("Flat (exact)", e, queries.n);

#ifdef VDB_HAVE_IVF
    // Train on the separate 100k learn set (never on the base or the queries), then add the base.
    // One IVF per clustering method; only the centroids differ, so any recall/QPS gap is theirs.
    const std::size_t nlist = 1024; // ~sqrt(1M)
    FloatMatrix learn = read_fvecs(dir + "/sift_learn.fvecs");

    auto run_ivf = [&](const char* label, ClusteringParams params) {
        IVFIndex ivf(base.dim, nlist, Metric::L2, params);
        auto t1 = std::chrono::steady_clock::now();
        try {
            ivf.train(learn.data.data(), learn.n);
        } catch (const std::logic_error& e) {
            std::printf("\n%s: skipped (%s)\n", label, e.what());
            return;
        }
        double train_s = seconds_since(t1);
        double mse = kmeans_mse(learn.data.data(), learn.n, learn.dim, ivf.centroids());
        auto t2 = std::chrono::steady_clock::now();
        ivf.add(base.data.data(), ids);
        double add_s = seconds_since(t2);

        // Imbalance: a big list makes every query that probes it slow.
        std::size_t biggest = 0, empty = 0;
        for (std::size_t c = 0; c < nlist; ++c) {
            biggest = std::max(biggest, ivf.list_size(c));
            empty += ivf.list_size(c) == 0;
        }
        const auto& st = ivf.train_stats();
        std::printf("\nIVF%zu %s: train %.1fs (%zu updates, %zu revivals), learn-set MSE %.0f, "
                    "add %.1fs\n  lists: max/mean %.2f, %zu empty\n",
                    nlist, label, train_s, st.iterations, st.revivals, mse, add_s,
                    static_cast<double>(biggest) * nlist / static_cast<double>(ivf.size()), empty);

        print_header();
        for (std::size_t nprobe : {1, 2, 4, 8, 16, 32, 64, 128}) {
            auto r = evaluate(
                [&](const float* q, std::size_t n, std::size_t k) {
                    return ivf.search_batch(q, n, k, nprobe);
                },
                queries, gt, 100);
            char name[64];
            std::snprintf(name, sizeof name, "IVF%zu nprobe=%zu", nlist, nprobe);
            print_row(name, r, queries.n);
        }
    };

    ClusteringParams lloyd;  // 20 rounds max, seed 42
    run_ivf("Lloyd", lloyd);
    for (double epochs : {3.0, 5.0}) {
        ClusteringParams em;
        em.method = ClusteringMethod::Emeans;
        em.emeans_epochs = epochs;
        char label[32];
        std::snprintf(label, sizeof label, "e-means %.0f epochs", epochs);
        run_ivf(label, em);
    }
#else
    std::printf("\n(IVF rows appear once include/vdb/ivf_index.h exists)\n");
#endif
}
