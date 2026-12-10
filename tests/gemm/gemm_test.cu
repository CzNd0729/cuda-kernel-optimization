// GEMM 正确性测试：每个版本对照 CPU double 参考实现。
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "cuda_test_util.h"
#include "gemm/block_tiled/block_tiled.h"
#include "gemm/cublas/cublas_gemm.h"
#include "gemm/naive/naive.h"
#include "gemm/register_tiled/register_tiled.h"
#include "gemm/tiled/tiled.h"

namespace {

using cuda_opt::test::DevBuf;

using GemmFn = void (*)(const float*, const float*, float*, int, int, int);
using ParamCheckFn = void (*)();

struct Shape {
    int M;
    int N;
    int K;
};

// CPU double 累加的参考实现，按行优先返回 M×N 的 C。
std::vector<float> gemm_reference(const std::vector<float>& A,
                                  const std::vector<float>& B, int M, int N,
                                  int K) {
    std::vector<float> C(static_cast<std::size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(A[static_cast<std::size_t>(m) * K + k]) *
                       static_cast<double>(B[static_cast<std::size_t>(k) * N + n]);
            }
            C[static_cast<std::size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
    return C;
}

struct Variant {
    const char* name;
    GemmFn gemm;
    ParamCheckFn check_params;  // nullptr 表示该版本没有参数查询接口
};

// 正常形状（含 K == 0）：验证数值、C 全量写入、输入不被修改。
void run_normal(const Variant& v, const Shape& s, std::uint32_t seed) {
    const std::size_t an = static_cast<std::size_t>(s.M) * s.K;
    const std::size_t bn = static_cast<std::size_t>(s.K) * s.N;
    const std::size_t cn = static_cast<std::size_t>(s.M) * s.N;

    const std::vector<float> A = cuda_opt::test::random_floats(an, seed);
    const std::vector<float> B = cuda_opt::test::random_floats(bn, seed + 100u);
    const float sentinel = 12345.0f;
    const std::vector<float> C_init(cn, sentinel);

    DevBuf<float> dA(an);
    DevBuf<float> dB(bn);
    DevBuf<float> dC(cn);
    if (!A.empty()) { dA.upload(A); }
    if (!B.empty()) { dB.upload(B); }
    if (!C_init.empty()) { dC.upload(C_init); }

    v.gemm(dA.data(), dB.data(), dC.data(), s.M, s.N, s.K);
    cuda_opt::cuda_check(cudaDeviceSynchronize(), "kernel synchronize");

    const std::vector<float> got = dC.download();
    const std::vector<float> want = gemm_reference(A, B, s.M, s.N, s.K);
    const std::string label = std::string(v.name) + " M=" + std::to_string(s.M) +
                              " N=" + std::to_string(s.N) +
                              " K=" + std::to_string(s.K);
    for (std::size_t i = 0; i < cn; ++i) {
        CHECK_NEAR(got[i], want[i], 1e-4, 1e-4);
    }

    if (!A.empty()) { CHECK_MSG(dA.download() == A, label); }
    if (!B.empty()) { CHECK_MSG(dB.download() == B, label); }
}

// M == 0 或 N == 0：不启动计算，C 不应被写入。
void run_empty(const Variant& v, const Shape& s, std::uint32_t seed) {
    const std::size_t an = static_cast<std::size_t>(s.M) * s.K;
    const std::size_t bn = static_cast<std::size_t>(s.K) * s.N;
    const std::vector<float> A = cuda_opt::test::random_floats(an, seed);
    const std::vector<float> B = cuda_opt::test::random_floats(bn, seed + 100u);

    DevBuf<float> dA(an);
    DevBuf<float> dB(bn);
    DevBuf<float> dC(1);
    if (!A.empty()) { dA.upload(A); }
    if (!B.empty()) { dB.upload(B); }
    const std::vector<float> sentinel = {12345.0f};
    dC.upload(sentinel);

    v.gemm(dA.data(), dB.data(), dC.data(), s.M, s.N, s.K);
    cuda_opt::cuda_check(cudaDeviceSynchronize(), "kernel synchronize");

    CHECK_MSG(dC.download() == sentinel,
              std::string(v.name) + " M=" + std::to_string(s.M) +
                  " N=" + std::to_string(s.N));
}

void run_case(const Variant& v, const Shape& s, std::uint32_t seed) {
    if (s.M == 0 || s.N == 0) {
        run_empty(v, s, seed);
    }
    else {
        run_normal(v, s, seed);
    }
}

void check_naive_params() {
    CHECK(cuda_opt::gemm::naive_block_dim() == 16);
    CHECK(cuda_opt::gemm::naive_block_threads() == 256);
    CHECK(cuda_opt::gemm::naive_smem_bytes() == 0);
}

void check_tiled_params() {
    CHECK(cuda_opt::gemm::tiled_tile_size() == 32);
    CHECK(cuda_opt::gemm::tiled_block_threads() == 1024);
    CHECK(cuda_opt::gemm::tiled_smem_bytes() >=
          2u * 32u * 32u * sizeof(float));
}

void check_block_tiled_params() {
    CHECK(cuda_opt::gemm::block_tiled_block_m() == 32);
    CHECK(cuda_opt::gemm::block_tiled_block_n() == 128);
    CHECK(cuda_opt::gemm::block_tiled_block_k() == 8);
    CHECK(cuda_opt::gemm::block_tiled_thread_tile_n() == 4);
    CHECK(cuda_opt::gemm::block_tiled_threads() == 1024);
    CHECK(cuda_opt::gemm::block_tiled_smem_bytes() >=
          (32u * 8u + 8u * 128u) * sizeof(float));
}

void check_register_tiled_params() {
    CHECK(cuda_opt::gemm::register_block_m() == 64);
    CHECK(cuda_opt::gemm::register_block_n() == 64);
    CHECK(cuda_opt::gemm::register_block_k() == 16);
    CHECK(cuda_opt::gemm::register_thread_tile_m() == 4);
    CHECK(cuda_opt::gemm::register_thread_tile_n() == 4);
    CHECK(cuda_opt::gemm::register_block_threads() == 256);
    CHECK(cuda_opt::gemm::register_smem_bytes() >=
          (64u * 16u + 16u * 64u) * sizeof(float));
}

void run_variant(const Variant& v) {
    const Shape shapes[] = {
        {0, 0, 0},   {0, 5, 3},   {4, 5, 0},   {1, 1, 1},
        {7, 17, 15}, {17, 129, 9}, {31, 31, 7}, {32, 32, 32},
        {33, 33, 33}, {63, 63, 15}, {64, 64, 16}, {65, 65, 17},
        {127, 129, 33}, {128, 128, 32}, {129, 33, 17},
        {191, 193, 47}, {256, 256, 64},
    };
    std::uint32_t seed = 7u;
    for (const Shape& s : shapes) {
        run_case(v, s, seed);
        seed += 1000u;
    }
    if (v.check_params != nullptr) {
        v.check_params();
    }
    std::printf("[ok] gemm %s\n", v.name);
}

}  // namespace

int main() {
    try {
        const Variant variants[] = {
            {"naive", cuda_opt::gemm::naive_gemm, check_naive_params},
            {"tiled", cuda_opt::gemm::tiled_gemm, check_tiled_params},
            {"block_tiled", cuda_opt::gemm::block_tiled_gemm,
             check_block_tiled_params},
            {"register_tiled", cuda_opt::gemm::register_tiled_gemm,
             check_register_tiled_params},
            {"cublas", cuda_opt::gemm::cublas_gemm, nullptr},
        };
        for (const Variant& v : variants) { run_variant(v); }
        std::printf("gemm_test: all cases passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
