// GEMM v2：1D block tiling。
//
// 约定：
//   - 布局同 naive：行优先 C = A * B，A、B、C 均为设备指针。
//   - M == 0 或 N == 0 时直接返回；K == 0 时把 C 全部写成 0。
//   - block 负责 32×128 的 C tile，共 1024 个线程：threadIdx.y 决定行，
//     threadIdx.x 决定 4 个相邻列；每线程在寄存器里累加 4 个输出，
//     shared memory 只放当前 K-tile。
#pragma once

#include <cstddef>

namespace cuda_opt::gemm {

void block_tiled_gemm(const float* A, const float* B, float* C,
                      int M, int N, int K);

int block_tiled_block_m();
int block_tiled_block_n();
int block_tiled_block_k();
int block_tiled_thread_tile_n();
int block_tiled_threads();
std::size_t block_tiled_smem_bytes();

}  // namespace cuda_opt::gemm
