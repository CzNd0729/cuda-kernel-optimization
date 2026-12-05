// Reduction v0：naive 基线实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "reduction/naive/naive.h"

namespace cuda_opt::reduction {
namespace {

constexpr int kBlock = kNaiveBlock;

__global__ void naive_partial_kernel(const float* d, float* partial,
                                     long long n) {
    __shared__ float sdata[kBlock];
    const int tid = threadIdx.x;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
    sdata[tid] = (i < n) ? d[i] : 0.0f;
    __syncthreads();
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial[blockIdx.x] = sdata[0];
    }
}

__global__ void naive_final_kernel(const float* partial, long long count,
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
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = sdata[0];
    }
}

}  // namespace

void naive_sum(const float* d, long long n, float* partial, float* out) {
    if (n == 0) {
        cuda_check(cudaMemsetAsync(out, 0, sizeof(float)), "naive memset out");
        return;
    }
    const long long blocks = naive_partial_count(n);
    naive_partial_kernel<<<static_cast<unsigned>(blocks), kBlock>>>(d, partial, n);
    cuda_check_last("naive_partial launch");
    naive_final_kernel<<<1, kBlock>>>(partial, blocks, out);
    cuda_check_last("naive_final launch");
}

long long naive_partial_count(long long n) {
    return (n + kBlock - 1) / kBlock;
}

int naive_block_size() {
    return kBlock;
}

}  // namespace cuda_opt::reduction
