// GEMM 对照：cuBLAS cublasSgemm 实现。
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "common/cuda_utils.h"
#include "gemm/cublas/cublas_gemm.h"

namespace cuda_opt::gemm {
namespace {

void check_cublas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

// 复用同一个 handle，避免把 cublasCreate/Destroy 计入每次调用的耗时。
cublasHandle_t get_handle() {
    static cublasHandle_t handle = [] {
        cublasHandle_t h = nullptr;
        check_cublas(cublasCreate(&h), "cublasCreate");
        check_cublas(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH),
                     "cublasSetMathMode");
        return h;
    }();
    return handle;
}

}  // namespace

void cublas_gemm(const float* A, const float* B, float* C, int M, int N,
                 int K) {
    if (M <= 0 || N <= 0) {
        return;
    }
    if (K == 0) {
        cuda_check(cudaMemset(C, 0,
                              static_cast<std::size_t>(M) *
                                  static_cast<std::size_t>(N) * sizeof(float)),
                   "cudaMemset");
        return;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(cublasSgemm(get_handle(), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                             &alpha, B, N, A, K, &beta, C, N),
                 "cublasSgemm");
}

}  // namespace cuda_opt::gemm
