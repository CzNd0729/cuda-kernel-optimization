// 公共 CUDA 工具：错误检查。
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace cuda_opt {

// 检查 CUDA API 返回值；失败时抛出带调用点的异常。
inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(err));
    }
}

// 检查上一次 kernel launch 是否报错。
inline void cuda_check_last(const char* what) {
    cuda_check(cudaGetLastError(), what);
}

}  // namespace cuda_opt
