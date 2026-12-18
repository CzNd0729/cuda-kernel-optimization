// BF16 GEMM（CUDA Core 标量路线）：2D register tiling 实现。
#include <cuda_runtime.h>

#include <stdexcept>

#include "bf16/gemm/bf16_gemm.h"
#include "common/cuda_utils.h"

namespace cuda_opt::bf16 {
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

__global__ void bf16_gemm_kernel(const __nv_bfloat16* A, const __nv_bfloat16* B,
                                 float* C, int M, int N, int K) {
    __shared__ __nv_bfloat16 As[kBlockM][kBlockK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kBlockK][kBlockN];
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
            As[r][c] = (gm < M && gk < K) ? A[gm * K + gk]
                                          : __float2bfloat16(0.0f);
        }
        for (int i = tid; i < kBlockK * kBlockN; i += kThreads) {
            const int r = i / kBlockN;
            const int c = i % kBlockN;
            const int gk = k0 + r;
            const int gn = n0 + c;
            Bs[r][c] = (gk < K && gn < N) ? B[gk * N + gn]
                                          : __float2bfloat16(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < kBlockK; ++k) {
            float a[kPerThreadM];
            float b[kPerThreadN];
            for (int i = 0; i < kPerThreadM; ++i) {
                a[i] = __bfloat162float(As[ty * kPerThreadM + i][k]);
            }
            const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(
                &Bs[k][tx * kPerThreadN]);
            const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(
                &Bs[k][tx * kPerThreadN + 2]);
            const float2 f01 = __bfloat1622float2(b01);
            const float2 f23 = __bfloat1622float2(b23);
            b[0] = f01.x;
            b[1] = f01.y;
            b[2] = f23.x;
            b[3] = f23.y;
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

void gemm(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M,
          int N, int K) {
    if (K < 0) {
        throw std::invalid_argument("gemm: K must be non-negative");
    }
    if (M <= 0 || N <= 0) {
        return;
    }
    if (K == 0) {
        cuda_check(
            cudaMemset(C, 0, static_cast<std::size_t>(M) * N * sizeof(float)),
            "cudaMemset(C)");
        return;
    }
    const dim3 block(kThreadN, kThreadM);
    const dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM);
    bf16_gemm_kernel<<<grid, block>>>(A, B, C, M, N, K);
    cuda_check_last("bf16_gemm_kernel launch");
}

int block_m() { return kBlockM; }

int block_n() { return kBlockN; }

int block_k() { return kBlockK; }

int thread_tile_m() { return kPerThreadM; }

int thread_tile_n() { return kPerThreadN; }

int block_threads() { return kThreads; }

std::size_t smem_bytes() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, bf16_gemm_kernel);
    return attr.sharedSizeBytes;
}

}  // namespace cuda_opt::bf16
