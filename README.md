# vector-db

A vector database written from scratch in C++17, built to learn the internals.
It uses no FAISS or hnswlib; those may only be used as reference points for recall and speed.

## Build & run

```bash
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure   # all tests
./build/bench_flat 100000 128 100 10          # single-query throughput
./build/bench_batch                           # search() vs search_batch()

./scripts/download_sift.sh                    # SIFT1M into data/sift/ (~160 MB download)
./build/bench_sift 1000                       # recall + QPS on SIFT1M
```

## Layout

```
include/vdb/   headers (yours)
src/           implementations (yours; CMake builds src/flat_index.cpp)
tests/         dependency-free tests (auxiliary)
bench/         benchmarks, .fvecs/.ivecs loaders, recall harness (auxiliary)
scripts/       dataset download
data/          datasets (gitignored)
```

## Results (Apple M2, one core)

| Index | Dataset | QPS | R@1 | R@10 | R@100 |
|---|---|---|---|---|---|
| Flat (exact) | SIFT1M, 1000 queries | 79 | 0.992 | 0.999 | 0.9998 |
| IVF1024 Lloyd, nprobe=8 | SIFT1M, 1000 queries | 6,010 | 0.864 | 0.835 | 0.742 |
| IVF1024 Lloyd, nprobe=32 | SIFT1M, 1000 queries | 1,915 | 0.981 | 0.978 | 0.950 |
| IVF1024 Lloyd, nprobe=64 | SIFT1M, 1000 queries | 998 | 0.991 | 0.994 | 0.988 |
| IVF1024 e-means (5 ep), nprobe=8 | SIFT1M, 1000 queries | 6,081 | 0.878 | 0.841 | 0.753 |
| IVF1024 e-means (5 ep), nprobe=32 | SIFT1M, 1000 queries | 1,789 | 0.982 | 0.975 | 0.953 |
| IVF1024 e-means (5 ep), nprobe=64 | SIFT1M, 1000 queries | 1,026 | 0.990 | 0.994 | 0.989 |

Flat scores below 1.0 only because of exact distance ties in SIFT: every R@1 miss is at the
same distance as the ground-truth neighbor. Flat's row is the recall ceiling.

IVF trains on the 100k SIFT learn set (nlist = 1024). Lloyd (20 rounds) trains in 21.6s with
learn-set MSE 49,590; e-means (5 epochs) trains in 5.4s with MSE 49,285, and its recall is
equal or slightly higher at every nprobe. `./build/bench_sift` prints the full nprobe sweep.

## API the tests and benchmark expect

The tests and benchmark include `vdb/flat_index.h` and use the names below.
If you design it differently, update `tests/` and `bench/` to match.

- `vdb::VectorId`: integer ID type. Avoid the name `id_t`, which clashes with POSIX `id_t` on macOS.
- `vdb::Metric::L2` and `vdb::Metric::InnerProduct`
- `vdb::l2_sq(a, b, dim)` and `vdb::inner_product(a, b, dim)`
- `vdb::distance(metric, a, b, dim)`: lower means closer, so inner product comes back negated.
- `vdb::SearchResult { id, distance }`
- `vdb::FlatIndex(dim, metric = L2)`, with:
  - `add(const float* data, const std::vector<VectorId>& ids)`: data is row-major
  - `search(const float* query, size_t k)`: returns `std::vector<SearchResult>`, closest first, at most k results
  - `size()`
  - `search_batch(const float* queries, size_t nq, size_t k) const`: returns `std::vector<std::vector<SearchResult>>`, where `result[q]` matches `search(&queries[q * dim], k)` (step 2, tested in `tests/test_search_batch.cpp`)

## Roadmap

1. **Flat index**: exact top-k with a bounded heap. *(done)*
2. **Faster distance**: SIMD (NEON on Apple Silicon), and batching queries so the work becomes a matrix multiply. *(multiple accumulators + tiled batch done; register-blocked kernel optional)*
3. **Recall harness**: SIFT1M / random data; measure recall@k against Flat. *(done)*
4. **IVF**: k-means coarse quantizer (Lloyd and e-means), inverted lists, `nprobe` tuning. *(done)*
5. **HNSW**: layered navigable small-world graph (the core of most production vector DBs).
6. **Quantization**: scalar (int8) and product quantization (PQ), IVF-PQ.
7. **Persistence**: on-disk format, mmap, write-ahead log, deletes and tombstones.
8. **Metadata filtering** and a small query API or server.
