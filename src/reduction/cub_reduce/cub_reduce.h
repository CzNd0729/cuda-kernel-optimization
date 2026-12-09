// Reduction 对照：cub::DeviceReduce::Sum。
//
// 约定：
//   - n 为 long long，与其他版本一致；n == 0 时把 out[0] 写 0.0f 且
//     cub_temp_bytes(0) == 0。
//   - CUB 是两步 API：cub_temp_bytes(n) 先查询所需临时显存字节数，cub_sum 再使用
//     调用方分配的 temp_storage（容量 >= cub_temp_bytes(n)）求和。
#pragma once

#include <cstddef>

namespace cuda_opt::reduction {

void cub_sum(const float* d, long long n, void* temp, std::size_t temp_bytes,
             float* out);
std::size_t cub_temp_bytes(long long n);

}  // namespace cuda_opt::reduction
