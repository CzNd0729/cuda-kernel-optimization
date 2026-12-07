// Reduction v3：每线程多元素。
//
// 约定：
//   - 接口语义与 naive 相同：d、partial、out 均为设备指针；n == 0 写 out[0] = 0。
//   - 每 block 256 线程，每线程 4 个元素：线程 tid 在 block 覆盖区间内按
//     base + k * blockDim.x + tid（k = 0..3）跨步累加，越界跳过。
//   - block 内归约后写一个 partial；partial_count(n) = ceil(n / (256 * 4))。
#pragma once

namespace cuda_opt::reduction {

inline constexpr int kMultiBlock = 256;
inline constexpr int kMultiItems = 4;

void multi_sum(const float* d, long long n, float* partial, float* out);
long long multi_partial_count(long long n);
int multi_block_size();

}  // namespace cuda_opt::reduction
