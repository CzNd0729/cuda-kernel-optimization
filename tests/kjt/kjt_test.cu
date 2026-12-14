// KJT 正确性测试：block-per-row 与 warp-per-row 对照 CPU double 参考实现。
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "cuda_test_util.h"
#include "kjt/block_per_row/kjt_block.h"
#include "kjt/warp_per_row/kjt_warp.h"

namespace {

using cuda_opt::test::DevBuf;

using SumFn = void (*)(const int*, const float*, float*, int);
using QueryFn = int (*)();
using SmemFn = std::size_t (*)();

struct Variant {
    const char* name;
    SumFn sum;
    QueryFn threads;
    QueryFn rows_per_block;
    SmemFn smem_bytes;
    int expected_threads;
    int expected_rows_per_block;
    std::size_t min_smem_bytes;
};

std::vector<float> reference_row_sums(const std::vector<int>& offsets,
                                      const std::vector<float>& values,
                                      int rows) {
    std::vector<float> out(static_cast<std::size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int i = offsets[static_cast<std::size_t>(r)];
             i < offsets[static_cast<std::size_t>(r) + 1]; ++i) {
            acc += static_cast<double>(values[static_cast<std::size_t>(i)]);
        }
        out[static_cast<std::size_t>(r)] = static_cast<float>(acc);
    }
    return out;
}

// 正常用例：核对每行结果、空行写 0、输入不被修改。
void run_case(const Variant& v, const std::vector<int>& offsets,
              const std::vector<float>& values, int rows) {
    CHECK(rows > 0);
    CHECK(static_cast<int>(offsets.size()) == rows + 1);
    CHECK(offsets.front() == 0);
    CHECK(static_cast<std::size_t>(offsets.back()) == values.size());

    DevBuf<int> d_offsets(offsets.size());
    DevBuf<float> d_values(values.size());
    DevBuf<float> d_out(static_cast<std::size_t>(rows));
    d_offsets.upload(offsets);
    if (!values.empty()) { d_values.upload(values); }
    const std::vector<float> sentinel(static_cast<std::size_t>(rows), 12345.0f);
    d_out.upload(sentinel);

    v.sum(d_offsets.data(), d_values.data(), d_out.data(), rows);
    cuda_opt::cuda_check(cudaDeviceSynchronize(), "kernel synchronize");

    const std::vector<float> got = d_out.download();
    const std::vector<float> want = reference_row_sums(offsets, values, rows);
    const std::string label = std::string(v.name) + " rows=" + std::to_string(rows);
    for (int r = 0; r < rows; ++r) {
        CHECK_NEAR(got[static_cast<std::size_t>(r)],
                   want[static_cast<std::size_t>(r)], 1e-4, 1e-4);
    }
    CHECK_MSG(d_offsets.download() == offsets, label);
    if (!values.empty()) { CHECK_MSG(d_values.download() == values, label); }
}

// rows <= 0：不启动 kernel，out 保持原值。
void run_noop(const Variant& v, int rows) {
    const std::vector<int> offsets = {0};
    const std::vector<float> values;
    const std::vector<float> sentinel = {12345.0f};

    DevBuf<int> d_offsets(offsets.size());
    DevBuf<float> d_out(1);
    d_offsets.upload(offsets);
    d_out.upload(sentinel);

    v.sum(d_offsets.data(), nullptr, d_out.data(), rows);
    cuda_opt::cuda_check(cudaDeviceSynchronize(), "kernel synchronize");

    CHECK_MSG(d_out.download() == sentinel,
              std::string(v.name) + " rows=" + std::to_string(rows));
}

void run_variant(const Variant& v) {
    // 空输入
    run_noop(v, 0);
    run_noop(v, -1);

    // 单空行
    run_case(v, {0, 0}, {}, 1);

    // 空行在头 / 中 / 尾
    run_case(v, {0, 0, 3, 3, 3, 4, 8},
             cuda_opt::test::random_floats(8, 5u), 6);

    // 单元素行
    run_case(v, {0, 1, 2, 3, 4},
             cuda_opt::test::random_floats(4, 7u), 4);

    // 随机变长：8192 行，行长 0..64
    {
        const int rows = 8192;
        std::mt19937 rng(11u);
        std::uniform_int_distribution<int> len_dist(0, 64);
        std::vector<int> offsets(static_cast<std::size_t>(rows) + 1, 0);
        for (int r = 0; r < rows; ++r) {
            offsets[static_cast<std::size_t>(r) + 1] =
                offsets[static_cast<std::size_t>(r)] + len_dist(rng);
        }
        const int total = offsets.back();
        const std::vector<float> values =
            cuda_opt::test::random_floats(static_cast<std::size_t>(total), 13u);
        run_case(v, offsets, values, rows);
    }

    // 大行数：100000 行、总元素 1,000,000，超过 warp 版 grid 上限
    {
        const int rows = 100000;
        std::vector<int> lengths;
        lengths.reserve(static_cast<std::size_t>(rows));
        lengths.insert(lengths.end(), 10000, 0);
        lengths.insert(lengths.end(), 80000, 10);
        lengths.insert(lengths.end(), 10000, 20);
        std::mt19937 rng(17u);
        std::shuffle(lengths.begin(), lengths.end(), rng);

        std::vector<int> offsets(static_cast<std::size_t>(rows) + 1, 0);
        for (int r = 0; r < rows; ++r) {
            offsets[static_cast<std::size_t>(r) + 1] =
                offsets[static_cast<std::size_t>(r)] +
                lengths[static_cast<std::size_t>(r)];
        }
        CHECK(offsets.back() == 1000000);
        const std::vector<float> values = cuda_opt::test::random_floats(
            static_cast<std::size_t>(offsets.back()), 19u);
        run_case(v, offsets, values, rows);
    }

    CHECK_MSG(v.threads() == v.expected_threads, v.name);
    CHECK_MSG(v.rows_per_block() == v.expected_rows_per_block, v.name);
    CHECK_MSG(v.smem_bytes() >= v.min_smem_bytes, v.name);

    std::printf("[ok] kjt %s\n", v.name);
}

}  // namespace

int main() {
    try {
        const Variant variants[] = {
            {"block_per_row", cuda_opt::kjt::block_per_row_sum,
             cuda_opt::kjt::block_per_row_threads,
             cuda_opt::kjt::block_per_row_rows_per_block,
             cuda_opt::kjt::block_per_row_smem_bytes, 256, 1,
             256u * sizeof(float)},
            {"warp_per_row", cuda_opt::kjt::warp_per_row_sum,
             cuda_opt::kjt::warp_per_row_threads,
             cuda_opt::kjt::warp_per_row_rows_per_block,
             cuda_opt::kjt::warp_per_row_smem_bytes, 256, 8, 0},
        };
        for (const Variant& v : variants) { run_variant(v); }
        std::printf("kjt_test: all cases passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
