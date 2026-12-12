// GEMM v3：2D register tiling。
//
// 约定：
//   - 布局同 naive：行优先 C = A * B，A、B、C 均为设备指针。
//   - M == 0 或 N == 0 时直接返回；K == 0 时把 C 全部写成 0。
//   - block 负责 64×64 的 C tile，共 16×16 = 256 个线程：
//       threadIdx.y（0..15）对应 4 行；
//       threadIdx.x（0..15）对应 4 列；
//     每线程在寄存器里累加 4×4 = 16 个输出。
//   - 每个 K-tile 的高度是 16。
#pragma once

#include <cstddef>

namespace cuda_opt::gemm {

void register_tiled_gemm(const float* A, const float* B, float* C,
                         int M, int N, int K);

int register_block_m();
int register_block_n();
int register_block_k();
int register_thread_tile_m();
int register_thread_tile_n();
int register_block_threads();
std::size_t register_smem_bytes();

}  // namespace cuda_opt::gemm
