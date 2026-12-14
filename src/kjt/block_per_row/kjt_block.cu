// KJT 变长行求和：block-per-row 实现。
#include <cuda_runtime.h>

#include "common/cuda_utils.h"
#include "kjt/block_per_row/kjt_block.h"

namespace cuda_opt::kjt {
namespace {

constexpr int kThreads = 256;

__global__ void kjt_row_sum_kernel(const int* offsets, const float* values,
                                   float* out, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const int begin = offsets[row];
    const int end = offsets[row + 1];
    float acc = 0.0f;
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        acc += values[i];
    }
    __shared__ float s[kThreads];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s[threadIdx.x] += s[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[row] = s[0];
    }
}

}  // namespace

void block_per_row_sum(const int* offsets, const float* values, float* out,int rows) {
    if (rows <= 0) {
        return;
    }
    kjt_row_sum_kernel<<<rows, kThreads>>>(offsets, values, out, rows);
    cuda_check_last("kjt_row_sum_kernel launch");
}

int block_per_row_threads() { return kThreads; }

int block_per_row_rows_per_block() { return 1; }

std::size_t block_per_row_smem_bytes() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, kjt_row_sum_kernel);
    return attr.sharedSizeBytes;
}

}  // namespace cuda_opt::kjt
