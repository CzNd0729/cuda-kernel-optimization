// GEMM v2：1D block tiling 实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "gemm/block_tiled/block_tiled.h"

namespace cuda_opt::gemm {
namespace {

constexpr int kBlockM = 32;
constexpr int kBlockN = 128;
constexpr int kBlockK = 8;
constexpr int kThreadM = 32;  // blockDim.y
constexpr int kThreadN = 32;  // blockDim.x
constexpr int kThreads = kThreadM * kThreadN;
constexpr int kPerThreadN = 4;  // 每个线程算 4 个相邻列

static_assert(kBlockM == kThreadM, "blockDim.y 与 block tile 高不一致");
static_assert(kBlockN == kThreadN * kPerThreadN,
              "blockDim.x × 每线程列数必须等于 block tile 宽");

__global__ void block_tiled_gemm_kernel(const float* A, const float* B,
                                        float* C, int M, int N, int K) {
    __shared__ float As[kBlockM][kBlockK];
    __shared__ __align__(16) float Bs[kBlockK][kBlockN];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int n0 = blockIdx.x * kBlockN;
    const int m0 = blockIdx.y * kBlockM;

    float acc[kPerThreadN] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < K; k0 += kBlockK) {
        for (int i = tid; i < kBlockM * kBlockK; i += kThreads) {
            const int r = i / kBlockK;
            const int c = i % kBlockK;
            const int gm = m0 + r;
            const int gk = k0 + c;
            As[r][c] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
        }
        for (int i = tid; i < kBlockK * kBlockN; i += kThreads) {
            const int r = i / kBlockN;
            const int c = i % kBlockN;
            const int gk = k0 + r;
            const int gn = n0 + c;
            Bs[r][c] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < kBlockK; ++k) {
            const float a = As[ty][k];
            const float4 b =
                *reinterpret_cast<const float4*>(&Bs[k][tx * kPerThreadN]);
            acc[0] += a * b.x;
            acc[1] += a * b.y;
            acc[2] += a * b.z;
            acc[3] += a * b.w;
        }
        __syncthreads();
    }
    const int gm = m0 + ty;
    #pragma unroll
    for (int i = 0; i < kPerThreadN; ++i) {
        const int gn = n0 + tx * kPerThreadN + i;
        if (gm < M && gn < N) {
            C[gm * N + gn] = acc[i];
        }
    }
}

}  // namespace

void block_tiled_gemm(const float* A, const float* B, float* C, int M, int N,
                      int K) {
    if (M <= 0 || N <= 0) {
        return;
    }
    const dim3 block(kThreadN, kThreadM);
    const dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM);
    block_tiled_gemm_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cuda_check_last("block_tiled_gemm_kernel launch");
}

int block_tiled_block_m() {
    return kBlockM;
}

int block_tiled_block_n() {
    return kBlockN;
}

int block_tiled_block_k() {
    return kBlockK;
}

int block_tiled_thread_tile_n() {
    return kPerThreadN;
}

int block_tiled_threads() {
    return kThreads;
}

std::size_t block_tiled_smem_bytes() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, block_tiled_gemm_kernel);
    return attr.sharedSizeBytes;
}

}  // namespace cuda_opt::gemm
