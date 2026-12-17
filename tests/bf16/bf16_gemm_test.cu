// BF16 GEMM 正确性测试：BF16 输入 + FP32 输出，对照 double 参考实现。
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "bf16/gemm/bf16_gemm.h"
#include "cuda_test_util.h"

namespace {

using cuda_opt::test::DevBuf;

struct Shape {
    int M;
    int N;
    int K;
};

// 以已舍入到 BF16 的输入为准，double 累加的参考实现。
std::vector<float> bf16_gemm_reference(const std::vector<__nv_bfloat16>& A,
                                       const std::vector<__nv_bfloat16>& B,
                                       int M, int N, int K) {
    std::vector<float> C(static_cast<std::size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const float a =
                    __bfloat162float(A[static_cast<std::size_t>(m) * K + k]);
                const float b =
                    __bfloat162float(B[static_cast<std::size_t>(k) * N + n]);
                acc += static_cast<double>(a) * static_cast<double>(b);
            }
            C[static_cast<std::size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
    return C;
}

// 原始 FP32 输入的参考实现，用于评估 BF16 输入量化带来的误差上界。
std::vector<float> fp32_gemm_reference(const std::vector<float>& A,
                                       const std::vector<float>& B, int M,
                                       int N, int K) {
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

bool same_bf16_bits(const std::vector<__nv_bfloat16>& a,
                    const std::vector<__nv_bfloat16>& b) {
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (__bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i])) {
            return false;
        }
    }
    return true;
}

// ||got - ref||_F / ||ref||_F；ref 全零时退化为绝对误差的 Frobenius 范数。
double rel_fro_error(const std::vector<float>& got,
                     const std::vector<float>& ref) {
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d =
            static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        err2 += d * d;
        ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

void run_normal(const Shape& s, std::uint32_t seed) {
    const std::size_t an = static_cast<std::size_t>(s.M) * s.K;
    const std::size_t bn = static_cast<std::size_t>(s.K) * s.N;
    const std::size_t cn = static_cast<std::size_t>(s.M) * s.N;

    const std::vector<float> host_a = cuda_opt::test::random_floats(an, seed);
    const std::vector<float> host_b =
        cuda_opt::test::random_floats(bn, seed + 100u);
    const std::vector<__nv_bfloat16> A = cuda_opt::test::round_to_bf16(host_a);
    const std::vector<__nv_bfloat16> B = cuda_opt::test::round_to_bf16(host_b);
    const float sentinel = 12345.0f;
    const std::vector<float> C_init(cn, sentinel);

    DevBuf<__nv_bfloat16> dA(an);
    DevBuf<__nv_bfloat16> dB(bn);
    DevBuf<float> dC(cn);
    if (!A.empty()) { dA.upload(A); }
    if (!B.empty()) { dB.upload(B); }
    if (!C_init.empty()) { dC.upload(C_init); }

    cuda_opt::bf16::gemm(dA.data(), dB.data(), dC.data(), s.M, s.N, s.K);
    cuda_opt::cuda_check(cudaDeviceSynchronize(), "kernel synchronize");

    const std::vector<float> got = dC.download();
    const std::vector<float> want = bf16_gemm_reference(A, B, s.M, s.N, s.K);
    const std::string label = "bf16 M=" + std::to_string(s.M) +
                              " N=" + std::to_string(s.N) +
                              " K=" + std::to_string(s.K);
    for (std::size_t i = 0; i < cn; ++i) {
        CHECK_NEAR(got[i], want[i], 1e-3, 1e-3);
    }

    if (s.K > 0) {
        const std::vector<float> ref =
            fp32_gemm_reference(host_a, host_b, s.M, s.N, s.K);
        const double err = rel_fro_error(got, ref);
        CHECK_MSG(err < 2e-2, label + " rel_fro_error=" + std::to_string(err));
    }

    if (!A.empty()) { CHECK_MSG(same_bf16_bits(dA.download(), A), label); }
    if (!B.empty()) { CHECK_MSG(same_bf16_bits(dB.download(), B), label); }
}

// M == 0 或 N == 0：不启动计算，C 不应被写入。
void run_empty(const Shape& s, std::uint32_t seed) {
    const std::size_t an = static_cast<std::size_t>(s.M) * s.K;
    const std::size_t bn = static_cast<std::size_t>(s.K) * s.N;
    const std::vector<float> host_a = cuda_opt::test::random_floats(an, seed);
    const std::vector<float> host_b =
        cuda_opt::test::random_floats(bn, seed + 100u);
    const std::vector<__nv_bfloat16> A = cuda_opt::test::round_to_bf16(host_a);
    const std::vector<__nv_bfloat16> B = cuda_opt::test::round_to_bf16(host_b);

    DevBuf<__nv_bfloat16> dA(an);
    DevBuf<__nv_bfloat16> dB(bn);
    DevBuf<float> dC(1);
    if (!A.empty()) { dA.upload(A); }
    if (!B.empty()) { dB.upload(B); }
    const std::vector<float> sentinel = {12345.0f};
    dC.upload(sentinel);

    cuda_opt::bf16::gemm(dA.data(), dB.data(), dC.data(), s.M, s.N, s.K);
    cuda_opt::cuda_check(cudaDeviceSynchronize(), "kernel synchronize");

    CHECK_MSG(dC.download() == sentinel,
              "bf16 M=" + std::to_string(s.M) + " N=" + std::to_string(s.N));
}

void run_negative_k() {
    DevBuf<__nv_bfloat16> dA(1);
    DevBuf<__nv_bfloat16> dB(1);
    DevBuf<float> dC(1);
    bool threw = false;
    try {
        cuda_opt::bf16::gemm(dA.data(), dB.data(), dC.data(), 1, 1, -1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK_MSG(threw, "K < 0 应抛 std::invalid_argument");
}

void check_params() {
    CHECK(cuda_opt::bf16::block_m() == 64);
    CHECK(cuda_opt::bf16::block_n() == 64);
    CHECK(cuda_opt::bf16::block_k() == 16);
    CHECK(cuda_opt::bf16::thread_tile_m() == 4);
    CHECK(cuda_opt::bf16::thread_tile_n() == 4);
    CHECK(cuda_opt::bf16::block_threads() == 256);
    CHECK(cuda_opt::bf16::smem_bytes() >=
          (64u * 16u + 16u * 64u) * sizeof(__nv_bfloat16));
}

void run_case(const Shape& s, std::uint32_t seed) {
    if (s.M == 0 || s.N == 0) {
        run_empty(s, seed);
    }
    else {
        run_normal(s, seed);
    }
}

}  // namespace

int main() {
    try {
        const Shape shapes[] = {
            {0, 0, 0},   {0, 5, 3},   {4, 5, 0},   {1, 1, 1},
            {7, 17, 15}, {17, 129, 9}, {31, 31, 7}, {32, 32, 32},
            {33, 33, 33}, {63, 63, 15}, {64, 64, 16}, {65, 65, 17},
            {127, 129, 33}, {128, 128, 32}, {129, 33, 17},
            {191, 193, 47}, {256, 256, 64},
        };
        std::uint32_t seed = 7u;
        for (const Shape& s : shapes) {
            run_case(s, seed);
            seed += 1000u;
        }
        run_negative_k();
        check_params();
        std::printf("[ok] bf16 gemm\n");
        std::printf("bf16_gemm_test: all cases passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
