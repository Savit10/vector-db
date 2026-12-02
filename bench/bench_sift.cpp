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
    const std::size_t nlist = 1024; // ~sqrt(1M)
    FloatMatrix learn = read_fvecs(dir + "/sift_learn.fvecs");
    IVFIndex ivf(base.dim, nlist);

    auto t1 = std::chrono::steady_clock::now();
    ivf.train(learn.data.data(), learn.n);
    double train_s = seconds_since(t1);
    auto t2 = std::chrono::steady_clock::now();
    ivf.add(base.data.data(), ids);
    double add_s = seconds_since(t2);
    std::printf("\nIVF nlist=%zu: train %.1fs on %zu vectors, add %.1fs\n", nlist, train_s, learn.n,
                add_s);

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
#else
    std::printf("\n(IVF rows appear once include/vdb/ivf_index.h exists)\n");
#endif
}
