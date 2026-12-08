// Reduction v5：float4 向量化 + grid-stride loop 实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "reduction/vectorized/vectorized.h"

namespace cuda_opt::reduction {
namespace {

constexpr int kBlock = kVectorizedBlock;
constexpr int kVec = 4;
constexpr int kGridCap = kVectorizedGridCap;
constexpr int kWarps = kBlock / 32;

__device__ float warp_reduce_sum(float v) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void vectorized_partial_kernel(const float4* d4, float* partial,
                                          long long n4, const float* tail,
                                          int tail_count) {
    __shared__ float warp_sums[kWarps];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    const int tid = threadIdx.x;
    const int lane = tid % warpSize;
    const int warp = tid / warpSize;
    float sum = 0.0f;

    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + tid; i < n4; i += stride) {
        const float4 v = d4[i];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    if (blockIdx.x == 0 && tid == 0) {
        for (int i = 0; i < tail_count; ++i) {
            sum += tail[i];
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

__global__ void vectorized_final_kernel(const float* partial, long long count,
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

void vectorized_sum(const float* d, long long n, float* partial, float* out) {
    if (n == 0) {
        cuda_check(cudaMemsetAsync(out, 0, sizeof(float)), "vectorized memset out");
        return;
    }
    const long long n4 = n / kVec;
    const int tail_count = static_cast<int>(n - n4 * kVec);
    const float* tail = d + n4 * kVec;
    const float4* d4 = reinterpret_cast<const float4*>(d);
    const long long blocks = vectorized_partial_count(n);
    vectorized_partial_kernel<<<static_cast<unsigned>(blocks), kBlock>>>(d4, partial, n4, tail, tail_count);
    cuda_check_last("vectorized_partial launch");
    vectorized_final_kernel<<<1, kBlock>>>(partial, blocks, out);
    cuda_check_last("vectorized_final launch");
}

long long vectorized_partial_count(long long n) {
    const long long blocks = (n + kBlock * kVec - 1) / (kBlock * kVec);
    return (blocks < kGridCap) ? blocks : kGridCap;
}

int vectorized_block_size() {
    return kBlock;
}

}  // namespace cuda_opt::reduction
