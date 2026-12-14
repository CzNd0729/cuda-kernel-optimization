// KJT 变长行求和：block-per-row。
//
// 约定：
//   - offsets 长度 rows + 1（非降），values 长度 offsets[rows]；均为设备指针。
//   - rows <= 0 无操作；空行（offsets[r] == offsets[r+1]）写 out[r] = 0.0f。
//   - 每 block 256 线程，每 block 负责 1 行，grid 大小 = rows；行内线程跨步累加后
//     归约写 out[row]。
#pragma once

#include <cstddef>

namespace cuda_opt::kjt {

inline constexpr int kBlockPerRowThreads = 256;
inline constexpr int kBlockPerRowRowsPerBlock = 1;

void block_per_row_sum(const int* offsets, const float* values, float* out,
                       int rows);
int block_per_row_threads();
int block_per_row_rows_per_block();
std::size_t block_per_row_smem_bytes();

}  // namespace cuda_opt::kjt
