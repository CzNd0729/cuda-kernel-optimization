// 测试工具：断言宏、设备缓冲区、随机数据与 CPU 参考实现。
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/cuda_utils.h"

namespace cuda_opt::test {

namespace detail {

inline std::string format_check_failure(const char* file, int line,
                                        const char* expr, const std::string& msg) {
    std::ostringstream os;
    os << file << ":" << line << ": CHECK failed: " << expr;
    if (!msg.empty()) { os << " — " << msg; }
    return os.str();
}

}  // namespace detail

// 条件不成立时抛出异常，测试进程以非零码退出。
#define CHECK(cond)                                                           \
    do {                                                                      \
        if (!(cond)) {                                                        \
            throw std::runtime_error(cuda_opt::test::detail::                \
                                         format_check_failure(                \
                                             __FILE__, __LINE__, #cond, "")); \
        }                                                                     \
    } while (0)

#define CHECK_MSG(cond, msg)                                                  \
    do {                                                                      \
        if (!(cond)) {                                                        \
            throw std::runtime_error(cuda_opt::test::detail::                \
                                         format_check_failure(                \
                                             __FILE__, __LINE__, #cond,       \
                                             (msg)));                         \
        }                                                                     \
    } while (0)

// 容差 = rel * max(1, |expected|) + abs。
#define CHECK_NEAR(actual, expected, rel, abs)                                \
    do {                                                                      \
        const double actual_ = static_cast<double>(actual);                   \
        const double expected_ = static_cast<double>(expected);               \
        const double tol_ =                                                   \
            (rel) * std::max(1.0, std::fabs(expected_)) + (abs);              \
        if (!(std::fabs(actual_ - expected_) <= tol_)) {                      \
            std::ostringstream oss_;                                          \
            oss_ << "actual=" << actual_ << " expected=" << expected_         \
                 << " diff=" << std::fabs(actual_ - expected_)                \
                 << " tol=" << tol_;                                          \
            throw std::runtime_error(cuda_opt::test::detail::                 \
                                         format_check_failure(                \
                                             __FILE__, __LINE__,              \
                                             #actual " vs " #expected,        \
                                             oss_.str()));                    \
        }                                                                     \
    } while (0)

// 设备缓冲区：构造时分配、析构时释放，禁止拷贝。
template <class T>
class DevBuf {
public:
    explicit DevBuf(std::size_t count = 0) : count_(count) {
        if (count_ > 0) {
            cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr_),
                                  count_ * sizeof(T)),
                       "cudaMalloc");
        }
    }

    ~DevBuf() {
        if (ptr_ != nullptr) { cudaFree(ptr_); }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    DevBuf(DevBuf&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DevBuf& operator=(DevBuf&& other) noexcept {
        if (this != &other) {
            if (ptr_ != nullptr) { cudaFree(ptr_); }
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    std::size_t size() const { return count_; }

    void upload(const std::vector<T>& host) {
        if (host.size() > count_) {
            throw std::invalid_argument("DevBuf::upload: host 数据超过缓冲区容量");
        }
        if (!host.empty()) {
            cuda_check(cudaMemcpy(ptr_, host.data(), host.size() * sizeof(T),
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy(H2D)");
        }
    }

    std::vector<T> download() const {
        std::vector<T> host(count_);
        if (count_ > 0) {
            cuda_check(cudaMemcpy(host.data(), ptr_, count_ * sizeof(T),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy(D2H)");
        }
        return host;
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

// 可复现的均匀分布随机浮点。
inline std::vector<float> random_floats(std::size_t n, std::uint32_t seed,
                                        float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) { out[i] = dist(rng); }
    return out;
}

// CPU double 精度参考求和。
inline double sum_double(const float* h, std::size_t n) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) { sum += static_cast<double>(h[i]); }
    return sum;
}

// 按 __float2bfloat16 的舍入规则把 FP32 输入转成 BF16。
inline std::vector<__nv_bfloat16> round_to_bf16(const std::vector<float>& h) {
    std::vector<__nv_bfloat16> out(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) {
        out[i] = __float2bfloat16(h[i]);
    }
    return out;
}

}  // namespace cuda_opt::test
