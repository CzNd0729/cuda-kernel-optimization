// GEMM v1：shared memory tiling 实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "gemm/tiled/tiled.h"

namespace cuda_opt::gemm {
namespace {

constexpr int kTile = 32;
constexpr int kThreads = kTile * kTile;

__global__ void tiled_gemm_kernel(const float* A, const float* B, float* C,
                                  int M, int N, int K) {
    __shared__ float As[kTile][kTile];
    __shared__ float Bs[kTile][kTile];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int n = blockIdx.x * blockDim.x + tx;
    const int m = blockIdx.y * blockDim.y + ty;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int ak = k0 + tx;
        const int bk = k0 + ty;
        As[ty][tx] = (m < M && ak < K) ? A[m * K + ak] : 0.0f;
        Bs[ty][tx] = (bk < K && n < N) ? B[bk * N + n] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (m < M && n < N) {
        C[m * N + n] = acc;
    }
}

}  // namespace

void tiled_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    if (M <= 0 || N <= 0) {
        return;
    }
    const dim3 block(kTile, kTile);
    const dim3 grid((N + kTile - 1) / kTile, (M + kTile - 1) / kTile);
    tiled_gemm_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cuda_check_last("tiled_gemm_kernel launch");
}

int tiled_tile_size() { return kTile; }

int tiled_block_threads() { return kThreads; }

std::size_t tiled_smem_bytes() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, tiled_gemm_kernel);
    return attr.sharedSizeBytes;
}

}  // namespace cuda_opt::gemm
