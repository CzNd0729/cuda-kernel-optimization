// Reduction v1：显式索引寻址实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "reduction/indexed/indexed.h"

namespace cuda_opt::reduction {
namespace {

constexpr int kBlock = kIndexedBlock;

__global__ void indexed_partial_kernel(const float* d, float* partial,
                                       long long n) {
    __shared__ float sdata[kBlock];
    const int tid = threadIdx.x;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid;

    sdata[tid] = (i < n) ? d[i] : 0.0f;
    __syncthreads();
    for (int s = 1; s < blockDim.x; s *= 2) {
        const int index = 2 * s * tid;
        if (index < blockDim.x) {
            sdata[index] += sdata[index + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial[blockIdx.x] = sdata[0];
    }
}

__global__ void indexed_final_kernel(const float* partial, long long count,
                                     float* out) {
    __shared__ float sdata[kBlock];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (long long i = tid; i < count; i += blockDim.x) {
        sum += partial[i];
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = 1; s < blockDim.x; s *= 2) {
        const int index = 2 * s * tid;
        if (index < blockDim.x) {
            sdata[index] += sdata[index + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = sdata[0];
    }
}

}  // namespace

void indexed_sum(const float* d, long long n, float* partial, float* out) {
    if (n == 0) {
        cuda_check(cudaMemsetAsync(out, 0, sizeof(float)), "indexed memset out");
        return;
    }
    const long long blocks = indexed_partial_count(n);
    indexed_partial_kernel<<<static_cast<unsigned>(blocks), kBlock>>>(d, partial, n);
    cuda_check_last("indexed_partial launch");
    indexed_final_kernel<<<1, kBlock>>>(partial, blocks, out);
    cuda_check_last("indexed_final launch");
}

long long indexed_partial_count(long long n) {
    return (n + kBlock - 1) / kBlock;
}

int indexed_block_size() {
    return kBlock;
}

}  // namespace cuda_opt::reduction
