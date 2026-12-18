// BF16 GEMM（CUDA Core 标量路线）：2D register tiling。
//
// 约定：
//   - A、B 为 __nv_bfloat16，C 为 FP32；行优先 C[M*N] = A[M*K] * B[K*N]。
//   - M <= 0 || N <= 0 无操作；K == 0 清零 C；K < 0 抛 std::invalid_argument。
//   - block 负责 64×64 的 C tile，共 16×16 = 256 个线程：
//       threadIdx.y（0..15）对应 4 行；
//       threadIdx.x（0..15）对应 4 列；
//     每线程在寄存器里累加 4×4 = 16 个输出。
//   - 每个 K-tile 的高度是 16；shared memory 以 BF16 暂存 A、B tile，
//     计算前经 __bfloat162float 转 FP32 做 FMA 与 FP32 累加。
#pragma once

#include <cuda_bf16.h>

#include <cstddef>

namespace cuda_opt::bf16 {

void gemm(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M,
          int N, int K);

int block_m();
int block_n();
int block_k();
int thread_tile_m();
int thread_tile_n();
int block_threads();
std::size_t smem_bytes();

}  // namespace cuda_opt::bf16
