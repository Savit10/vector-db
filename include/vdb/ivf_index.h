#pragma once
#include <cstddef>
#include <vector>

#include "vdb/clustering.h"
#include "vdb/flat_index.h"

namespace vdb {
class IVFIndex {
    private:
        // One inverted list. Vectors are stored contiguously (row-major,
        // dim_ floats each) so a list scan is a linear pass over memory,
        // same layout as FlatIndex. ids[i] belongs to row i.
        struct InvertedList {
            std::vector<float> data;
            std::vector<VectorId> ids;
        };

        std::size_t dim_;
        Metric metric_;
        std::size_t nlist_;
        bool trained_ = false;
        ClusteringParams clustering_;
        ClusteringStats train_stats_;

        std::vector<float> centroids_;      // nlist_ * dim_, row-major
        std::vector<InvertedList> lists_;   // size nlist_ once trained
        std::size_t ntotal_ = 0;            // total vectors across all lists

        const float* centroid(std::size_t c) const { return centroids_.data() + c * dim_; }

        // Index of the centroid closest to x (used by add()).
        std::size_t nearest_centroid(const float* x) const;

        // The min(nprobe, nlist_) closest list indices to `query`, nearest first.
        std::vector<std::size_t> probe_lists(const float* query, std::size_t nprobe) const;

    public:
        IVFIndex(std::size_t dim, std::size_t nlist, Metric metric = Metric::L2,
                 ClusteringParams clustering = {})
            : dim_(dim), metric_(metric), nlist_(nlist), clustering_(clustering) {}

        // Clusters `n` training vectors (clustering.method) to learn the centroids.
        // Throws std::invalid_argument if n < nlist. Does not add vectors.
        void train(const float* data, std::size_t n);
        bool is_trained() const { return trained_; }

        // Assigns each vector to its nearest centroid's list.
        // Throws std::logic_error if the index is not trained.
        void add(const float* data, const std::vector<VectorId>& ids);

        // Top-k over the nprobe nearest lists. k == 0 or nprobe == 0 returns {};
        // nprobe > nlist is clamped to nlist. Throws std::logic_error if untrained.
        std::vector<SearchResult> search(const float* query, std::size_t k, std::size_t nprobe) const;
        std::vector<std::vector<SearchResult>> search_batch(const float* queries, std::size_t nq,
                                                            std::size_t k, std::size_t nprobe) const;

        std::size_t size() const { return ntotal_; }
        std::size_t nlist() const { return nlist_; }
        std::size_t dim() const { return dim_; }

        const std::vector<float>& centroids() const { return centroids_; }  // nlist * dim
        const ClusteringStats& train_stats() const { return train_stats_; }
        // Number of vectors stored in list c (c < nlist; 0 before training).
        std::size_t list_size(std::size_t c) const { return c < lists_.size() ? lists_[c].ids.size() : 0; }
};

}  // namespace vdb
