// Loaders for the TEXMEX .fvecs / .ivecs formats used by SIFT1M, GIST1M, etc.
//
// Each record is:  int32 d,  then d values (float32 for .fvecs, int32 for .ivecs).
// Every record in a file has the same d.
#pragma once

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace vdb::bench {

template <typename T>
struct Matrix {
    std::vector<T> data; // row-major, n * dim
    std::size_t n = 0;
    std::size_t dim = 0;
    const T* row(std::size_t i) const { return data.data() + i * dim; }
};

using FloatMatrix = Matrix<float>;
using IntMatrix = Matrix<std::int32_t>;

namespace detail {

template <typename T>
Matrix<T> read_vecs(const std::string& path, std::size_t max_n) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path + " (run scripts/download_sift.sh)");

    std::int32_t d = 0;
    if (std::fread(&d, sizeof d, 1, f) != 1 || d <= 0) {
        std::fclose(f);
        throw std::runtime_error("bad header in " + path);
    }
    std::fseek(f, 0, SEEK_END);
    long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);

    const std::size_t record = sizeof(std::int32_t) + static_cast<std::size_t>(d) * sizeof(T);
    if (bytes < 0 || static_cast<std::size_t>(bytes) % record != 0) {
        std::fclose(f);
        throw std::runtime_error("file size of " + path + " is not a multiple of the record size");
    }
    std::size_t n = static_cast<std::size_t>(bytes) / record;
    if (max_n && max_n < n) n = max_n;

    Matrix<T> m;
    m.n = n;
    m.dim = static_cast<std::size_t>(d);
    m.data.resize(n * m.dim);
    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t di = 0;
        if (std::fread(&di, sizeof di, 1, f) != 1 || di != d ||
            std::fread(m.data.data() + i * m.dim, sizeof(T), m.dim, f) != m.dim) {
            std::fclose(f);
            throw std::runtime_error("corrupt record " + std::to_string(i) + " in " + path);
        }
    }
    std::fclose(f);
    return m;
}

} // namespace detail

// max_n = 0 loads every record; otherwise only the first max_n.
inline FloatMatrix read_fvecs(const std::string& path, std::size_t max_n = 0) {
    return detail::read_vecs<float>(path, max_n);
}
inline IntMatrix read_ivecs(const std::string& path, std::size_t max_n = 0) {
    return detail::read_vecs<std::int32_t>(path, max_n);
}

} // namespace vdb::bench
