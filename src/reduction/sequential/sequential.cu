// Reduction v2：顺序寻址实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "reduction/sequential/sequential.h"

namespace cuda_opt::reduction {
namespace {

constexpr int kBlock = kSequentialBlock;

__global__ void sequential_partial_kernel(const float* d, float* partial,
                                          long long n) {
    __shared__ float sdata[kBlock];
    const int tid = threadIdx.x;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    sdata[tid] = (i < n) ? d[i] : 0.0f;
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

__global__ void sequential_final_kernel(const float* partial, long long count,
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

void sequential_sum(const float* d, long long n, float* partial, float* out) {
    if (n == 0) {
        cuda_check(cudaMemsetAsync(out, 0, sizeof(float)), "sequential memset out");
        return;
    }
    const long long blocks = sequential_partial_count(n);
    sequential_partial_kernel<<<static_cast<unsigned>(blocks), kBlock>>>(d, partial, n);
    cuda_check_last("sequential_partial launch");
    sequential_final_kernel<<<1, kBlock>>>(partial, blocks, out);
    cuda_check_last("sequential_final launch");
}

long long sequential_partial_count(long long n) {
    return (n + kBlock - 1) / kBlock;
}

int sequential_block_size() {
    return kBlock;
}

}  // namespace cuda_opt::reduction
