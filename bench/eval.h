// Recall and timing harness. Works with any index: pass a callable
//   (const float* queries, size_t nq, size_t k) -> std::vector<std::vector<vdb::SearchResult>>
// so FlatIndex, IVF, HNSW, or a parameter sweep (e.g. different nprobe) all plug in the same way.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <unordered_set>
#include <vector>

#include "datasets.h"
#include "vdb/flat_index.h"

namespace vdb::bench {

using Results = std::vector<std::vector<SearchResult>>;

// recall@r = |first r returned ids  ∩  first r true ids| / r, averaged over queries.
// Ground-truth ids are row indices into the base set, so add the base with ids 0..n-1.
inline double recall_at(const Results& results, const IntMatrix& gt, std::size_t r) {
    if (results.empty() || r == 0 || r > gt.dim) return 0.0;
    std::size_t hits = 0;
    for (std::size_t q = 0; q < results.size(); ++q) {
        std::unordered_set<VectorId> truth(gt.row(q), gt.row(q) + r);
        std::size_t m = std::min(r, results[q].size());
        for (std::size_t i = 0; i < m; ++i) hits += truth.count(results[q][i].id);
    }
    return static_cast<double>(hits) / static_cast<double>(results.size() * r);
}

struct EvalResult {
    double seconds = 0;
    double qps = 0;
    double recall1 = 0, recall10 = 0, recall100 = 0;
};

// Runs all queries in chunks of `batch`, timing only the search calls.
template <typename SearchFn>
EvalResult evaluate(SearchFn&& search, const FloatMatrix& queries, const IntMatrix& gt,
                    std::size_t k, std::size_t batch = 256) {
    Results all;
    all.reserve(queries.n);
    double secs = 0;
    for (std::size_t start = 0; start < queries.n; start += batch) {
        std::size_t cnt = std::min(batch, queries.n - start);
        auto t0 = std::chrono::steady_clock::now();
        Results part = search(queries.row(start), cnt, k);
        secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (auto& r : part) all.push_back(std::move(r));
    }
    EvalResult e;
    e.seconds = secs;
    e.qps = static_cast<double>(queries.n) / secs;
    e.recall1 = recall_at(all, gt, 1);
    e.recall10 = k >= 10 ? recall_at(all, gt, 10) : 0;
    e.recall100 = k >= 100 ? recall_at(all, gt, 100) : 0;
    return e;
}

inline void print_header() {
    std::printf("%-28s %10s %10s %8s %8s %8s\n", "index", "QPS", "ms/query", "R@1", "R@10",
                "R@100");
}

inline void print_row(const char* name, const EvalResult& e, std::size_t nq) {
    std::printf("%-28s %10.1f %10.3f %8.4f %8.4f %8.4f\n", name, e.qps, 1e3 * e.seconds / nq,
                e.recall1, e.recall10, e.recall100);
}

} // namespace vdb::bench
