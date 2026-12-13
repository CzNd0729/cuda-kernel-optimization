// GEMM 对照：cuBLAS cublasSgemm。
//
// 约定：
//   - 布局同 naive：行优先 C = A * B，A、B、C 均为设备指针。
//   - M == 0 或 N == 0 时直接返回；K == 0 时把 C 全部写成 0。
//   - cuBLAS 是列优先的，函数内部完成「行优先 → 列优先」的包装。
//   - 数学模式显式设为 CUBLAS_DEFAULT_MATH，不使用 TF32。
#pragma once

namespace cuda_opt::gemm {

void cublas_gemm(const float* A, const float* B, float* C, int M, int N, int K);

}  // namespace cuda_opt::gemm
