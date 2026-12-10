// GEMM v0：naive 基线（每线程计算 1 个 C 元素）。
//
// 约定：
//   - A、B、C 均为设备指针，行优先连续存储：
//       A: M × K，A[m * K + k]
//       B: K × N，B[k * N + n]
//       C: M × N，C[m * N + n]
//   - 计算 C = A * B（alpha = beta = 1 / 0，不做转置）。
//   - M == 0 或 N == 0 时直接返回；K == 0 时把 C 全部写成 0。
//   - block 16×16，每线程算 1 个 C 元素。
#pragma once

#include <cstddef>

namespace cuda_opt::gemm {

void naive_gemm(const float* A, const float* B, float* C, int M, int N, int K);

int naive_block_dim();
int naive_block_threads();
std::size_t naive_smem_bytes();

}  // namespace cuda_opt::gemm
