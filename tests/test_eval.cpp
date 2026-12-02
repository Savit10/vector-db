// Tests for the benchmark tooling: .fvecs/.ivecs loaders and recall@k.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "../bench/eval.h"
#include "test_util.h"

using namespace vdb;
using namespace vdb::bench;

template <typename T>
static std::string write_vecs(const char* name, const std::vector<std::vector<T>>& rows) {
    std::string path = std::string("/tmp/vdb_test_") + name;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    for (auto& r : rows) {
        std::int32_t d = static_cast<std::int32_t>(r.size());
        std::fwrite(&d, sizeof d, 1, f);
        std::fwrite(r.data(), sizeof(T), r.size(), f);
    }
    std::fclose(f);
    return path;
}

int main() {
    run("read_fvecs: round-trips values and shape", [] {
        auto p = write_vecs<float>("a.fvecs", {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
        auto m = read_fvecs(p);
        CHECK(m.n == 3 && m.dim == 3);
        CHECK(m.row(1)[0] == 4.0f && m.row(2)[2] == 9.0f);
        std::remove(p.c_str());
    });

    run("read_fvecs: max_n loads only the first rows", [] {
        auto p = write_vecs<float>("b.fvecs", {{1, 2}, {3, 4}, {5, 6}});
        auto m = read_fvecs(p, 2);
        CHECK(m.n == 2 && m.data.size() == 4 && m.row(1)[1] == 4.0f);
        std::remove(p.c_str());
    });

    run("read_ivecs: round-trips ints", [] {
        auto p = write_vecs<std::int32_t>("c.ivecs", {{10, 20}, {30, 40}});
        auto m = read_ivecs(p);
        CHECK(m.n == 2 && m.dim == 2 && m.row(1)[0] == 30);
        std::remove(p.c_str());
    });

    run("read_vecs: rejects missing and inconsistent files", [] {
        bool threw = false;
        try { read_fvecs("/tmp/vdb_does_not_exist.fvecs"); } catch (const std::exception&) { threw = true; }
        CHECK(threw);

        auto p = write_vecs<float>("d.fvecs", {{1, 2}, {3, 4, 5}}); // second record has d=3
        threw = false;
        try { read_fvecs(p); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
        std::remove(p.c_str());
    });

    run("recall_at: counts overlap with the first r true ids", [] {
        IntMatrix gt;
        gt.n = 2; gt.dim = 3;
        gt.data = {5, 6, 7,   1, 2, 3};
        Results res = {
            {{5, 0}, {9, 0}, {7, 0}}, // q0: 5 and 7 are in truth[0..3)
            {{3, 0}, {2, 0}, {1, 0}}, // q1: all three, order doesn't matter
        };
        CHECK(std::fabs(recall_at(res, gt, 3) - 5.0 / 6.0) < 1e-9);
        CHECK(std::fabs(recall_at(res, gt, 1) - 0.5) < 1e-9); // q0 hit (5), q1 miss (3 != 1)
        CHECK(recall_at(res, gt, 4) == 0.0);                   // r > ground-truth depth
    });

    return report();
}
