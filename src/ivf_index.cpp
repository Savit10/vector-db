#include "vdb/ivf_index.h"

#include <algorithm>
#include <limits>
#include <queue>
#include <stdexcept>

namespace vdb {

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
    // kmeans() validates nlist > 0 and n >= nlist, throwing std::invalid_argument.
    ClusteringStats stats;
    centroids_ = kmeans(data, n, dim_, nlist_, clustering_, &stats);
    train_stats_ = stats;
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
