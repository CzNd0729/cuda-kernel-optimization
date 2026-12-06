// Reduction v1：显式索引寻址（消灭 warp divergence，但引入 shared memory bank conflict）。
//
// 约定：
//   - 接口语义与 naive 相同：d、partial、out 均为设备指针；n == 0 写 out[0] = 0。
//   - 每 block 256 线程；stride 从 1 翻倍，活跃线程按 index = 2 * stride * tid 判断，
//     index < blockDim.x 时累加 sdata[index] += sdata[index + stride]。
//   - 活跃线程是连续前缀，但访问步长为 2 * stride，同 warp 活跃线程会撞 bank。
//   - 两阶段归约，每 block 写一个 partial。
#pragma once

namespace cuda_opt::reduction {

inline constexpr int kIndexedBlock = 256;

void indexed_sum(const float* d, long long n, float* partial, float* out);
long long indexed_partial_count(long long n);
int indexed_block_size();

}  // namespace cuda_opt::reduction
