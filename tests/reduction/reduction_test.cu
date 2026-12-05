// Reduction 正确性测试：每个版本对照 CPU double 参考实现。
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "cuda_test_util.h"
#include "reduction/cub_reduce/cub_reduce.h"
#include "reduction/indexed/indexed.h"
#include "reduction/multi/multi.h"
#include "reduction/naive/naive.h"
#include "reduction/sequential/sequential.h"
#include "reduction/shuffle/shuffle.h"
#include "reduction/vectorized/vectorized.h"

namespace {

using cuda_opt::test::DevBuf;
using cuda_opt::test::sum_double;

using SumFn = void (*)(const float*, long long, float*, float*);
using CountFn = long long (*)(long long);
using BlockFn = int (*)();

struct Variant {
    const char* name;
    SumFn sum;
    CountFn partial_count;
    BlockFn block_size;
};

std::vector<float> integer_floats(std::size_t n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-100, 100);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(dist(rng));
    }
    return out;
}

// 用 exact=true 的用例里，整数和不超过 2^24，FP32 加法结果精确。
void run_case(const Variant& v, long long n, const std::vector<float>& host,
              bool exact) {
    CHECK(static_cast<long long>(host.size()) == n);

    double ref = sum_double(host.data(), host.size());
    DevBuf<float> d(host.size());
    if (!host.empty()) { d.upload(host); }

    const long long count = v.partial_count(n);
    if (n == 0) {
        CHECK_MSG(count == 0, v.name);
    }
    else {
        CHECK_MSG(count >= 1, v.name);
    }

    DevBuf<float> partial(static_cast<std::size_t>(count));
    DevBuf<float> out(1);
    v.sum(d.data(), n, partial.data(), out.data());
    cuda_opt::cuda_check(cudaDeviceSynchronize(), "kernel synchronize");

    const std::vector<float> result = out.download();
    CHECK_MSG(result.size() == 1, v.name);
    if (exact) {
        const float expected = static_cast<float>(ref);
        CHECK_MSG(result[0] == expected, std::string(v.name) + " n=" + std::to_string(n));
    }
    else {
        CHECK_NEAR(result[0], ref, 1e-4, 1e-4);
    }
}

void run_variant(const Variant& v) {
    CHECK_MSG(v.block_size() > 0, v.name);

    const int exact_sizes[] = {0,   1,   2,   3,    31,  32,
                               33,  255, 256, 257,  1000};
    for (int n : exact_sizes) {
        const auto host = integer_floats(static_cast<std::size_t>(n),
                                         static_cast<std::uint32_t>(n) + 7u);
        run_case(v, n, host, true);
    }

    const int random_sizes[] = {100000, 1048577, 4500000, 4500003};
    for (int n : random_sizes) {
        const auto host = cuda_opt::test::random_floats(
            static_cast<std::size_t>(n), static_cast<std::uint32_t>(n) + 11u);
        run_case(v, n, host, false);
    }

    std::printf("[ok] reduction %s\n", v.name);
}

void run_cub_case(int n, bool exact) {
    const auto host =
        exact ? integer_floats(static_cast<std::size_t>(n),
                               static_cast<std::uint32_t>(n) + 7u)
              : cuda_opt::test::random_floats(
                    static_cast<std::size_t>(n),
                    static_cast<std::uint32_t>(n) + 11u);
    const double ref = sum_double(host.data(), host.size());
    DevBuf<float> d(host.size());
    if (!host.empty()) { d.upload(host); }

    const std::size_t temp_bytes = cuda_opt::reduction::cub_temp_bytes(n);
    if (n == 0) {
        CHECK(temp_bytes == 0);
    }
    else {
        CHECK(temp_bytes > 0);
    }
    DevBuf<char> temp(temp_bytes);
    DevBuf<float> out(1);
    cuda_opt::reduction::cub_sum(d.data(), n, temp.data(), temp_bytes,
                                 out.data());
    cuda_opt::cuda_check(cudaDeviceSynchronize(), "kernel synchronize");

    const std::vector<float> result = out.download();
    CHECK(result.size() == 1);
    if (exact) {
        CHECK_MSG(result[0] == static_cast<float>(ref),
                  "cub n=" + std::to_string(n));
    }
    else {
        CHECK_NEAR(result[0], ref, 1e-4, 1e-4);
    }
}

void run_cub() {
    for (int n : {0, 1, 1000}) { run_cub_case(n, true); }
    for (int n : {100000, 1048577, 4500000, 4500003}) {
        run_cub_case(n, false);
    }
    std::printf("[ok] reduction cub\n");
}

}  // namespace

int main() {
    try {
        const Variant variants[] = {
            {"naive", cuda_opt::reduction::naive_sum,
             cuda_opt::reduction::naive_partial_count,
             cuda_opt::reduction::naive_block_size},
            {"indexed", cuda_opt::reduction::indexed_sum,
             cuda_opt::reduction::indexed_partial_count,
             cuda_opt::reduction::indexed_block_size},
            {"sequential", cuda_opt::reduction::sequential_sum,
             cuda_opt::reduction::sequential_partial_count,
             cuda_opt::reduction::sequential_block_size},
            {"multi", cuda_opt::reduction::multi_sum,
             cuda_opt::reduction::multi_partial_count,
             cuda_opt::reduction::multi_block_size},
            {"shuffle", cuda_opt::reduction::shuffle_sum,
             cuda_opt::reduction::shuffle_partial_count,
             cuda_opt::reduction::shuffle_block_size},
            {"vectorized", cuda_opt::reduction::vectorized_sum,
             cuda_opt::reduction::vectorized_partial_count,
             cuda_opt::reduction::vectorized_block_size},
        };
        for (const Variant& v : variants) { run_variant(v); }
        run_cub();
        std::printf("reduction_test: all cases passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
