// KJT 变长行求和：warp-per-row。
//
// 约定：
//   - offsets 长度 rows + 1（非降），values 长度 offsets[rows]；均为设备指针。
//   - rows <= 0 无操作；空行写 out[r] = 0.0f；行方向用 grid-stride 循环。
//   - 每 block 256 线程（8 个 warp），每个 warp 负责一行，每 block 处理 8 行；
//     warp 内用 __shfl_down_sync 归约。
#pragma once

#include <cstddef>

namespace cuda_opt::kjt {

inline constexpr int kWarpPerRowThreads = 256;
inline constexpr int kWarpPerRowRowsPerBlock = 8;

void warp_per_row_sum(const int* offsets, const float* values, float* out,
                      int rows);
int warp_per_row_threads();
int warp_per_row_rows_per_block();
std::size_t warp_per_row_smem_bytes();

}  // namespace cuda_opt::kjt
