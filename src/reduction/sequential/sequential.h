// Reduction v2：顺序寻址（消除 shared memory bank conflict）。
//
// 约定：
//   - 接口语义与 naive 相同：d、partial、out 均为设备指针；n == 0 写 out[0] = 0。
//   - 每 block 256 线程；stride 从 blockDim.x / 2 减半，tid < stride 的线程累加。
//   - 两阶段归约，每 block 写一个 partial。
#pragma once

namespace cuda_opt::reduction {

inline constexpr int kSequentialBlock = 256;

void sequential_sum(const float* d, long long n, float* partial, float* out);
long long sequential_partial_count(long long n);
int sequential_block_size();

}  // namespace cuda_opt::reduction
