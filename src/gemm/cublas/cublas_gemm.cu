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

    cublasHandle_t handle = nullptr;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(cublasCreate(&handle), "cublasCreate");
    check_cublas(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH),
                 "cublasSetMathMode");
    check_cublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                             B, N, A, K, &beta, C, N),
                 "cublasSgemm");
    check_cublas(cublasDestroy(handle), "cublasDestroy");
}

}  // namespace cuda_opt::gemm
