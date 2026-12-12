// GEMM v3：2D register tiling 实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "gemm/register_tiled/register_tiled.h"

namespace cuda_opt::gemm {
namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 16;
constexpr int kThreadM = 16;  // blockDim.y
constexpr int kThreadN = 16;  // blockDim.x
constexpr int kThreads = kThreadM * kThreadN;
constexpr int kPerThreadM = 4;  // 每个线程算 4 行
constexpr int kPerThreadN = 4;  // 每个线程算 4 列

static_assert(kBlockM == kThreadM * kPerThreadM,
              "block tile 高必须等于线程数 × 每线程行数");
static_assert(kBlockN == kThreadN * kPerThreadN,
              "block tile 宽必须等于线程数 × 每线程列数");

__global__ void register_tiled_gemm_kernel(const float* A, const float* B,
                                           float* C, int M, int N, int K) {
    __shared__ float As[kBlockM][kBlockK];
    __shared__ __align__(16) float Bs[kBlockK][kBlockN];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int n0 = blockIdx.x * kBlockN;
    const int m0 = blockIdx.y * kBlockM;

    float acc[kPerThreadM][kPerThreadN];
    for (int i = 0; i < kPerThreadM; ++i) {
        for (int j = 0; j < kPerThreadN; ++j) {
            acc[i][j] = 0.0f;
        }
    }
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
            float a[kPerThreadM];
            float b[kPerThreadN];
            for (int i = 0; i < kPerThreadM; ++i) {
                a[i] = As[ty * kPerThreadM + i][k];
            }
            const float4 b4 =
                *reinterpret_cast<const float4*>(&Bs[k][tx * kPerThreadN]);
            b[0] = b4.x;
            b[1] = b4.y;
            b[2] = b4.z;
            b[3] = b4.w;
            for (int i = 0; i < kPerThreadM; ++i) {
                for (int j = 0; j < kPerThreadN; ++j) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < kPerThreadM; ++i) {
        for (int j = 0; j < kPerThreadN; ++j) {
            const int gm = m0 + ty * kPerThreadM + i;
            const int gn = n0 + tx * kPerThreadN + j;
            if (gm < M && gn < N) {
                C[gm * N + gn] = acc[i][j];
            }
        }
    }
}

}  // namespace

void register_tiled_gemm(const float* A, const float* B, float* C, int M, int N,
                         int K) {
    if (M <= 0 || N <= 0) {
        return;
    }
    const dim3 block(kThreadN, kThreadM);
    const dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM);
    register_tiled_gemm_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cuda_check_last("register_tiled_gemm_kernel launch");
}

int register_block_m() {
    return kBlockM;
}

int register_block_n() {
    return kBlockN;
}

int register_block_k() {
    return kBlockK;
}

int register_thread_tile_m() {
    return kPerThreadM;
}

int register_thread_tile_n() {
    return kPerThreadN;
}

int register_block_threads() {
    return kThreads;
}

std::size_t register_smem_bytes() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, register_tiled_gemm_kernel);
    return attr.sharedSizeBytes;
}

}  // namespace cuda_opt::gemm
