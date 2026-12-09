// Reduction 对照：cub::DeviceReduce::Sum 实现。
#include <cuda_runtime.h>

#include <cub/cub.cuh>

#include "common/cuda_utils.h"
#include "reduction/cub_reduce/cub_reduce.h"

namespace cuda_opt::reduction {

void cub_sum(const float* d, long long n, void* temp, std::size_t temp_bytes,
             float* out) {
    if (n == 0) {
        cuda_check(cudaMemsetAsync(out, 0, sizeof(float)), "cub memset out");
        return;
    }
    cuda_check(cub::DeviceReduce::Sum(temp, temp_bytes, d, out, n), "cub DeviceReduce::Sum");
}

std::size_t cub_temp_bytes(long long n) {
    if (n == 0) {
        return 0;
    }
    std::size_t bytes = 0;
    cuda_check(cub::DeviceReduce::Sum(
                   nullptr, bytes, static_cast<const float*>(nullptr),
                   static_cast<float*>(nullptr), n),
               "cub DeviceReduce::Sum query");
    return bytes;
}

}  // namespace cuda_opt::reduction
