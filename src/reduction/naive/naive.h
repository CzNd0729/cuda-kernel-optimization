// Reduction v0：naive 基线（交错寻址 + 两阶段归约）。
//
// 约定：
//   - d、partial、out 均为设备指针；out 至少 1 个 float。
//   - n == 0 时只把 out[0] 写 0.0f，不启动主 kernel。
//   - 每 block 256 线程，交错寻址（stride 从 1 翻倍），每 block 写一个 partial。
//   - partial 容量由调用方按 naive_partial_count(n) 分配。
#pragma once

namespace cuda_opt::reduction {

inline constexpr int kNaiveBlock = 256;

void naive_sum(const float* d, long long n, float* partial, float* out);
long long naive_partial_count(long long n);
int naive_block_size();

}  // namespace cuda_opt::reduction
