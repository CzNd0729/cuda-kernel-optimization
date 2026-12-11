// GEMM v1：shared memory tiling。
//
// 约定：
//   - 布局同 naive：行优先 C = A * B，A、B、C 均为设备指针。
//   - M == 0 或 N == 0 时直接返回；K == 0 时把 C 全部写成 0。
//   - block 32×32，每 block 负责 C 的一个 32×32 tile；A、B 的 tile
//     先合作载入 shared memory，再从 shared memory 里做内积。
#pragma once

#include <cstddef>

namespace cuda_opt::gemm {

void tiled_gemm(const float* A, const float* B, float* C, int M, int N, int K);

int tiled_tile_size();
int tiled_block_threads();
std::size_t tiled_smem_bytes();

}  // namespace cuda_opt::gemm
