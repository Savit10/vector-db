#include "vdb/ivf_index.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>

namespace vdb {

namespace {

constexpr std::size_t kKmeansIters = 20;
constexpr unsigned kSeed = 42;

// Index of the row in `centers` (nc rows of `dim`) closest to x under L2.
std::size_t nearest_l2(const float* x, const float* centers, std::size_t nc, std::size_t dim) {
    std::size_t best = 0;
    float best_d = std::numeric_limits<float>::infinity();
    for (std::size_t c = 0; c < nc; ++c) {
        float d = l2_sq(x, centers + c * dim, dim);
        if (d < best_d) { best_d = d; best = c; }
    }
    return best;
}

}  // namespace

// The coarse quantizer always uses L2, whatever metric_ is. k-means' mean
// update is the L2-optimal centre, and assigning by raw inner product would
// pull most points toward whichever centroid has the largest norm. metric_ is
// only used when scanning vectors inside the probed lists (as FAISS does).
std::size_t IVFIndex::nearest_centroid(const float* x) const {
    return nearest_l2(x, centroids_.data(), nlist_, dim_);
}

std::vector<std::size_t> IVFIndex::probe_lists(const float* query, std::size_t nprobe) const {
    nprobe = std::min(nprobe, nlist_);
    std::vector<std::pair<float, std::size_t>> d(nlist_);
    for (std::size_t c = 0; c < nlist_; ++c) d[c] = {l2_sq(query, centroid(c), dim_), c};
    // Only the nprobe nearest need to be ordered; the rest can stay unsorted.
    std::partial_sort(d.begin(), d.begin() + nprobe, d.end());
    std::vector<std::size_t> out(nprobe);
    for (std::size_t i = 0; i < nprobe; ++i) out[i] = d[i].second;
    return out;
}

void IVFIndex::train(const float* data, std::size_t n) {
    if (nlist_ == 0) throw std::invalid_argument("IVFIndex: nlist must be > 0");
    if (n < nlist_) throw std::invalid_argument("IVFIndex::train: need at least nlist training vectors");

    std::mt19937 rng(kSeed);

    // Init (Forgy): nlist distinct training points become the starting centroids.
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<float> cent(nlist_ * dim_);
    for (std::size_t c = 0; c < nlist_; ++c)
        std::copy_n(data + idx[c] * dim_, dim_, cent.data() + c * dim_);

    std::vector<std::size_t> assign(n, nlist_);  // nlist_ = "unassigned"
    std::vector<std::size_t> counts(nlist_);
    std::vector<double> sums(nlist_ * dim_);     // double: summing ~100k floats loses precision

    for (std::size_t iter = 0; iter < kKmeansIters; ++iter) {
        // Assignment step: each point goes to its nearest centroid.
        std::size_t changed = 0;
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t c = nearest_l2(data + i * dim_, cent.data(), nlist_, dim_);
            if (c != assign[i]) { assign[i] = c; ++changed; }
        }
        if (changed == 0) break;  // converged: centroids would not move

        // Update step: each centroid moves to the mean of its points.
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(sums.begin(), sums.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t c = assign[i];
            ++counts[c];
            const float* x = data + i * dim_;
            double* s = sums.data() + c * dim_;
            for (std::size_t j = 0; j < dim_; ++j) s[j] += x[j];
        }
        for (std::size_t c = 0; c < nlist_; ++c) {
            if (counts[c] == 0) continue;
            float* dst = cent.data() + c * dim_;
            const double* s = sums.data() + c * dim_;
            for (std::size_t j = 0; j < dim_; ++j) dst[j] = static_cast<float>(s[j] / counts[c]);
        }

        // Empty clusters: split the currently largest cluster in two. The empty
        // centroid becomes a slightly perturbed copy of the big one (and the big
        // one is nudged the opposite way), so the next assignment step divides
        // that cluster's points between them. Same trick FAISS uses.
        constexpr float kEps = 1.0f / 1024.0f;
        for (std::size_t c = 0; c < nlist_; ++c) {
            if (counts[c] != 0) continue;
            std::size_t big = static_cast<std::size_t>(
                std::max_element(counts.begin(), counts.end()) - counts.begin());
            float* src = cent.data() + big * dim_;
            float* dst = cent.data() + c * dim_;
            for (std::size_t j = 0; j < dim_; ++j) {
                float sign = (j % 2 == 0) ? 1.0f : -1.0f;
                dst[j] = src[j] * (1.0f + sign * kEps);
                src[j] = src[j] * (1.0f - sign * kEps);
            }
            counts[c] = counts[big] / 2;
            counts[big] -= counts[c];
        }
    }

    centroids_ = std::move(cent);
    lists_.assign(nlist_, InvertedList{});
    ntotal_ = 0;
    trained_ = true;
}

void IVFIndex::add(const float* data, const std::vector<VectorId>& ids) {
    if (!trained_) throw std::logic_error("IVFIndex::add: index is not trained");
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const float* x = data + i * dim_;
        InvertedList& list = lists_[nearest_centroid(x)];
        list.data.insert(list.data.end(), x, x + dim_);
        list.ids.push_back(ids[i]);
    }
    ntotal_ += ids.size();
}

std::vector<SearchResult> IVFIndex::search(const float* query, std::size_t k, std::size_t nprobe) const {
    if (!trained_) throw std::logic_error("IVFIndex::search: index is not trained");
    if (k == 0 || nprobe == 0) return {};

    // Bounded max-heap of the best k seen so far, as in FlatIndex::search.
    std::priority_queue<SearchResult> heap;
    for (std::size_t c : probe_lists(query, nprobe)) {
        const InvertedList& list = lists_[c];
        for (std::size_t i = 0; i < list.ids.size(); ++i) {
            float d = distance(metric_, query, list.data.data() + i * dim_, dim_);
            if (heap.size() < k) {
                heap.push({list.ids[i], d});
            } else if (d < heap.top().distance) {
                heap.pop();
                heap.push({list.ids[i], d});
            }
        }
    }

    std::vector<SearchResult> out(heap.size());
    for (std::size_t i = out.size(); i-- > 0;) {  // heap pops worst first
        out[i] = heap.top();
        heap.pop();
    }
    return out;
}

std::vector<std::vector<SearchResult>> IVFIndex::search_batch(
    const float* queries, std::size_t nq, std::size_t k, std::size_t nprobe) const {
    // Queries probe different lists, so FlatIndex's tiling (every query scans
    // the same rows) doesn't carry over directly. Run them one at a time.
    std::vector<std::vector<SearchResult>> out(nq);
    for (std::size_t q = 0; q < nq; ++q) out[q] = search(queries + q * dim_, k, nprobe);
    return out;
}

}  // namespace vdb
