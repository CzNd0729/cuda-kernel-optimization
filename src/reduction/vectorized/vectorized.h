// Reduction v5：float4 向量化 + grid-stride loop。
//
// 约定：
//   - 接口语义与 naive 相同：d、partial、out 均为设备指针；n == 0 写 out[0] = 0。
//   - 每 block 256 线程，每线程每轮加载一个 float4（4 个 float）。
//   - grid = min(ceil(n / (256 * 4)), 4096)，超出部分由 grid-stride 循环处理。
//   - n % 4 != 0 的尾部用标量守卫处理；partial_count(n) = grid。
#pragma once

namespace cuda_opt::reduction {

inline constexpr int kVectorizedBlock = 256;
inline constexpr int kVectorizedGridCap = 4096;

void vectorized_sum(const float* d, long long n, float* partial, float* out);
long long vectorized_partial_count(long long n);
int vectorized_block_size();

}  // namespace cuda_opt::reduction
