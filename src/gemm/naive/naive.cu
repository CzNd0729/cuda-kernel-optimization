// GEMM v0：naive 基线实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "gemm/naive/naive.h"

namespace cuda_opt::gemm {
namespace {

constexpr int kBlockDim = 16;

__global__ void naive_gemm_kernel(const float* A, const float* B, float* C,
                                  int M, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) {
        return;
    }
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[m * K + k] * B[k * N + n];
    }
    C[m * N + n] = acc;
}

}  // namespace

void naive_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    if (M <= 0 || N <= 0) {
        return;
    }
    const dim3 block(kBlockDim, kBlockDim);
    const dim3 grid((N + kBlockDim - 1) / kBlockDim, (M + kBlockDim - 1) / kBlockDim);
    naive_gemm_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cuda_check_last("naive_gemm_kernel launch");
}

int naive_block_dim() { return kBlockDim; }

int naive_block_threads() { return kBlockDim * kBlockDim; }

std::size_t naive_smem_bytes() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, naive_gemm_kernel);
    return attr.sharedSizeBytes;
}

}  // namespace cuda_opt::gemm
