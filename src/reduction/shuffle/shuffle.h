// Reduction v4：warp shuffle 归约。
//
// 约定：
//   - 接口语义与 naive 相同：d、partial、out 均为设备指针；n == 0 写 out[0] = 0。
//   - 每 block 256 线程（8 个 warp），每线程 4 个元素（同 multi 的跨步方式）。
//   - warp 内用 __shfl_down_sync(0xffffffffu, v, offset) 归约；warp 0 汇总各 warp
//     的和后写 partial；partial_count 同 multi。
#pragma once

namespace cuda_opt::reduction {

inline constexpr int kShuffleBlock = 256;
inline constexpr int kShuffleItems = 4;

void shuffle_sum(const float* d, long long n, float* partial, float* out);
long long shuffle_partial_count(long long n);
int shuffle_block_size();

}  // namespace cuda_opt::reduction
