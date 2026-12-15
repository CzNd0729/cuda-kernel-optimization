// KJT 变长行求和：warp-per-row 实现。
#include <cuda_runtime.h>

#include <algorithm>

#include "common/cuda_utils.h"
#include "kjt/warp_per_row/kjt_warp.h"

namespace cuda_opt::kjt {
namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;
constexpr int kGridCap = 4096;

__global__ void kjt_warp_row_sum_kernel(const int* offsets, const float* values,
                                        float* out, int rows) {
    const int lane = threadIdx.x & 31;
    const int warp_in_grid = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int warps_per_grid = (gridDim.x * blockDim.x) / 32;
    for (int row = warp_in_grid; row < rows; row += warps_per_grid) {
        const int begin = offsets[row];
        const int end = offsets[row + 1];
        float acc = 0.0f;
        for (int i = begin + lane; i < end; i += 32) {
            acc += values[i];
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            out[row] = acc;
        }
    }
}

}  // namespace

void warp_per_row_sum(const int* offsets, const float* values, float* out, int rows) {
    if (rows <= 0) {
        return;
    }
    const int blocks = std::min((rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kGridCap);
    kjt_warp_row_sum_kernel<<<blocks, kThreads>>>(offsets, values, out, rows);
    cuda_check_last("kjt_warp_row_sum_kernel launch");
}

int warp_per_row_threads() {
    return kThreads;
}

int warp_per_row_rows_per_block() {
    return kWarpsPerBlock;
}

std::size_t warp_per_row_smem_bytes() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, kjt_warp_row_sum_kernel);
    return attr.sharedSizeBytes;
}

}  // namespace cuda_opt::kjt
