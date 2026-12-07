// Reduction v3：每线程多元素实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "reduction/multi/multi.h"

namespace cuda_opt::reduction {
namespace {

constexpr int kBlock = kMultiBlock;
constexpr int kItems = kMultiItems;

__global__ void multi_partial_kernel(const float* d, float* partial,
                                     long long n) {
    __shared__ float sdata[kBlock];
    const int tid = threadIdx.x;
    const long long base = static_cast<long long>(blockIdx.x) * blockDim.x * kItems;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < kItems; k++) {
        const long long i = base + k * blockDim.x + tid;
        if (i < n) {
            sum += d[i];
        }
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial[blockIdx.x] = sdata[0];
    }
}

__global__ void multi_final_kernel(const float* partial, long long count,
                                   float* out) {
    __shared__ float sdata[kBlock];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (long long i = tid; i < count; i += blockDim.x) {
        sum += partial[i];
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = sdata[0];
    }
}

}  // namespace

void multi_sum(const float* d, long long n, float* partial, float* out) {
    if (n == 0) {
        cuda_check(cudaMemsetAsync(out, 0, sizeof(float)), "multi memset out");
        return;
    }
    const long long blocks = multi_partial_count(n);
    multi_partial_kernel<<<static_cast<unsigned>(blocks), kBlock>>>(d, partial, n);
    cuda_check_last("multi_partial launch");
    multi_final_kernel<<<1, kBlock>>>(partial, blocks, out);
    cuda_check_last("multi_final launch");
}

long long multi_partial_count(long long n) {
    return (n + kBlock * kItems - 1) / (kBlock * kItems);
}

int multi_block_size() {
    return kBlock;
}

}  // namespace cuda_opt::reduction
