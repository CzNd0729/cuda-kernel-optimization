// Reduction v4：warp shuffle 归约实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "reduction/shuffle/shuffle.h"

namespace cuda_opt::reduction {
namespace {

constexpr int kBlock = kShuffleBlock;
constexpr int kItems = kShuffleItems;
constexpr int kWarps = kBlock / 32;

__device__ float warp_reduce_sum(float v) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void shuffle_partial_kernel(const float* d, float* partial,
                                       long long n) {
    __shared__ float warp_sums[kWarps];
    const int tid = threadIdx.x;
    const int lane = tid % warpSize;
    const int warp = tid / warpSize;
    const long long base = static_cast<long long>(blockIdx.x) * blockDim.x * kItems;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < kItems; k++) {
        const long long i = base + k * blockDim.x + tid;
        if (i < n) {
            sum += d[i];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = (lane < kWarps) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            partial[blockIdx.x] = sum;
        }
    }
}

__global__ void shuffle_final_kernel(const float* partial, long long count,
                                     float* out) {
    __shared__ float warp_sums[kWarps];
    const int tid = threadIdx.x;
    const int lane = tid % warpSize;
    const int warp = tid / warpSize;
    float sum = 0.0f;
    for (long long i = tid; i < count; i += blockDim.x) {
        sum += partial[i];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = (lane < kWarps) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            out[0] = sum;
        }
    }
}

}  // namespace

void shuffle_sum(const float* d, long long n, float* partial, float* out) {
    if (n == 0) {
        cuda_check(cudaMemsetAsync(out, 0, sizeof(float)),
                   "shuffle memset out");
        return;
    }
    const long long blocks = shuffle_partial_count(n);
    shuffle_partial_kernel<<<static_cast<unsigned>(blocks), kBlock>>>(d, partial, n);
    cuda_check_last("shuffle_partial launch");
    shuffle_final_kernel<<<1, kBlock>>>(partial, blocks, out);
    cuda_check_last("shuffle_final launch");
}

long long shuffle_partial_count(long long n) {
    return (n + kBlock * kItems - 1) / (kBlock * kItems);
}

int shuffle_block_size() {
    return kBlock;
}

}  // namespace cuda_opt::reduction
