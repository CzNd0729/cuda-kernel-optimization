// Bench 公共工具：环境信息、计时、文本与柱状图输出。
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_utils.h"

namespace cuda_opt::bench {

struct EnvInfo {
    std::string gpu;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    std::string cuda_runtime;
    int driver_cuda = 0;
    double bw_gbps = 0.0;
    double fp32_peak_gflops = 0.0;
};

namespace detail {

inline std::string format_cuda_version(int v) {
    std::ostringstream os;
    os << v / 1000 << '.' << (v % 1000) / 10;
    return os.str();
}

inline std::string xml_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default: out += c; break;
        }
    }
    return out;
}

class Event {
public:
    Event() { cuda_check(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() {
        if (event_ != nullptr) { cudaEventDestroy(event_); }
    }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

}  // namespace detail

inline std::string env_markdown(const EnvInfo& env) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(1);
    os << "## 环境\n\n";
    os << "| 项 | 值 |\n";
    os << "| --- | --- |\n";
    os << "| GPU | " << env.gpu << " |\n";
    os << "| 计算能力 | " << env.cc_major << '.' << env.cc_minor << " |\n";
    os << "| SM 数 | " << env.sm_count << " |\n";
    os << "| CUDA runtime | " << env.cuda_runtime << " |\n";
    os << "| 驱动支持的 CUDA | " << detail::format_cuda_version(env.driver_cuda)
       << " |\n";
    os << "| 理论带宽 | " << env.bw_gbps << " GB/s |\n";
    os << "| 理论 FP32 峰值 | " << env.fp32_peak_gflops << " GFLOP/s |\n";
    return os.str();
}

inline EnvInfo query_env() {
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");

    int mem_clock_khz = 0;
    int bus_bits = 0;
    int clock_khz = 0;
    cuda_check(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0),
               "cudaDeviceGetAttribute(memory clock)");
    cuda_check(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0),
               "cudaDeviceGetAttribute(bus width)");
    cuda_check(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0),
               "cudaDeviceGetAttribute(clock)");

    int runtime_version = 0;
    int driver_version = 0;
    cuda_check(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
    cuda_check(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");

    EnvInfo env;
    env.gpu = prop.name;
    env.cc_major = prop.major;
    env.cc_minor = prop.minor;
    env.sm_count = prop.multiProcessorCount;
    env.cuda_runtime = detail::format_cuda_version(runtime_version);
    env.driver_cuda = driver_version;
    env.bw_gbps = 2.0 * static_cast<double>(mem_clock_khz) * 1.0e3 *
                  (static_cast<double>(bus_bits) / 8.0) / 1.0e9;
    const int cores_per_sm = (prop.major >= 8) ? 128 : 64;
    env.fp32_peak_gflops =
        static_cast<double>(prop.multiProcessorCount) * cores_per_sm * 2.0 *
        static_cast<double>(clock_khz) * 1.0e3 / 1.0e9;
    return env;
}

inline double median_ms(const std::function<void()>& launch, int warmup,
                        int iters) {
    if (iters <= 0) {
        throw std::invalid_argument("median_ms: iters 必须大于 0");
    }
    if (warmup < 0) {
        throw std::invalid_argument("median_ms: warmup 不能为负");
    }

    for (int i = 0; i < warmup; ++i) { launch(); }
    cuda_check(cudaDeviceSynchronize(), "warm-up synchronize");

    detail::Event start;
    detail::Event stop;
    std::vector<float> times;
    times.reserve(static_cast<std::size_t>(iters));

    for (int i = 0; i < iters; ++i) {
        cuda_check(cudaEventRecord(start.get()), "cudaEventRecord(start)");
        launch();
        cuda_check(cudaEventRecord(stop.get()), "cudaEventRecord(stop)");
        cuda_check(cudaEventSynchronize(stop.get()),
                   "cudaEventSynchronize(stop)");

        float ms = 0.0f;
        cuda_check(cudaEventElapsedTime(&ms, start.get(), stop.get()),
                   "cudaEventElapsedTime");
        times.push_back(ms);
    }

    std::sort(times.begin(), times.end());
    const std::size_t n = times.size();
    if (n % 2 == 1) { return static_cast<double>(times[n / 2]); }
    return (static_cast<double>(times[n / 2 - 1]) +
            static_cast<double>(times[n / 2])) * 0.5;
}

inline void write_text_file(const std::filesystem::path& path,
                            const std::string& text) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("无法写入文件：" + path.string());
    }
    out << text;
    if (!out) {
        throw std::runtime_error("写入文件失败：" + path.string());
    }
}

inline void write_bar_chart_svg(const std::filesystem::path& path,
                                const std::string& title,
                                const std::string& y_label,
                                const std::vector<std::string>& labels,
                                const std::vector<double>& values,
                                const std::vector<std::string>& value_labels = {}) {
    if (labels.size() != values.size()) {
        throw std::invalid_argument("write_bar_chart_svg: labels 与 values 长度不一致");
    }
    if (!value_labels.empty() && value_labels.size() != values.size()) {
        throw std::invalid_argument(
            "write_bar_chart_svg: value_labels 与 values 长度不一致");
    }

    constexpr double kWidth = 720.0;
    constexpr double kHeight = 360.0;
    constexpr double kLeft = 70.0;
    constexpr double kRight = 20.0;
    constexpr double kTop = 44.0;
    constexpr double kBottom = 66.0;
    const double plot_w = kWidth - kLeft - kRight;
    const double plot_h = kHeight - kTop - kBottom;

    double max_value = 0.0;
    for (double v : values) {
        if (std::isfinite(v) && v > max_value) { max_value = v; }
    }
    if (max_value <= 0.0) { max_value = 1.0; }
    // 把纵轴上限取整到便于读数的刻度。
    const double raw_step = max_value / 4.0;
    const double base =
        std::pow(10.0, std::floor(std::log10(raw_step)));
    double step = base * 10.0;
    for (double mult : {1.0, 2.0, 2.5, 5.0}) {
        if (base * mult * 4.0 >= max_value) {
            step = base * mult;
            break;
        }
    }
    max_value = step * 4.0;

    std::ostringstream os;
    os << std::fixed << std::setprecision(1);
    os << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << kWidth
       << "\" height=\"" << kHeight
       << "\" viewBox=\"0 0 720 360\" font-family=\"Microsoft YaHei, Segoe UI, sans-serif\">\n";
    os << "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n";
    os << "  <text x=\"" << (kWidth / 2.0) << "\" y=\"26\" text-anchor=\"middle\" "
       << "font-size=\"16\" font-weight=\"bold\" fill=\"#222222\">"
       << detail::xml_escape(title) << "</text>\n";

    // 纵轴与网格线
    os << "  <line x1=\"" << kLeft << "\" y1=\"" << kTop << "\" x2=\"" << kLeft
       << "\" y2=\"" << (kTop + plot_h)
       << "\" stroke=\"#444444\" stroke-width=\"1\"/>\n";
    os << "  <line x1=\"" << kLeft << "\" y1=\"" << (kTop + plot_h) << "\" x2=\""
       << (kLeft + plot_w) << "\" y2=\"" << (kTop + plot_h)
       << "\" stroke=\"#444444\" stroke-width=\"1\"/>\n";
    for (int i = 1; i <= 4; ++i) {
        const double frac = static_cast<double>(i) / 4.0;
        const double y = kTop + plot_h * (1.0 - frac);
        os << "  <line x1=\"" << kLeft << "\" y1=\"" << y << "\" x2=\""
           << (kLeft + plot_w) << "\" y2=\"" << y
           << "\" stroke=\"#e5e5e5\" stroke-width=\"1\"/>\n";
        os << "  <text x=\"" << (kLeft - 8) << "\" y=\"" << (y + 4)
           << "\" text-anchor=\"end\" font-size=\"11\" fill=\"#555555\">"
           << (max_value * frac) << "</text>\n";
    }
    os << "  <text x=\"18\" y=\"" << (kTop + plot_h / 2.0) << "\" "
       << "text-anchor=\"middle\" font-size=\"12\" fill=\"#333333\" "
       << "transform=\"rotate(-90 18 " << (kTop + plot_h / 2.0) << ")\">"
       << detail::xml_escape(y_label) << "</text>\n";

    if (!labels.empty()) {
        const double slot = plot_w / static_cast<double>(labels.size());
        const double bar_w = std::min(64.0, slot * 0.62);
        for (std::size_t i = 0; i < labels.size(); ++i) {
            const double v = std::isfinite(values[i]) && values[i] > 0.0
                                 ? values[i]
                                 : 0.0;
            const double bar_h = plot_h * (v / max_value);
            const double x = kLeft + slot * static_cast<double>(i) +
                             (slot - bar_w) / 2.0;
            const double y = kTop + plot_h - bar_h;
            std::string text;
            if (value_labels.empty()) {
                std::ostringstream s;
                s << std::fixed << std::setprecision(1) << v;
                text = s.str();
            }
            else {
                text = value_labels[i];
            }

            os << "  <rect x=\"" << x << "\" y=\"" << y << "\" width=\"" << bar_w
               << "\" height=\"" << bar_h
               << "\" fill=\"#4c78a8\" rx=\"2\"/>\n";
            os << "  <text x=\"" << (x + bar_w / 2.0) << "\" y=\"" << (y - 5)
               << "\" text-anchor=\"middle\" font-size=\"11\" fill=\"#222222\">"
               << detail::xml_escape(text) << "</text>\n";
            os << "  <text x=\"" << (x + bar_w / 2.0) << "\" y=\""
               << (kTop + plot_h + 18)
               << "\" text-anchor=\"middle\" font-size=\"12\" fill=\"#333333\">"
               << detail::xml_escape(labels[i]) << "</text>\n";
        }
    }
    os << "</svg>\n";
    write_text_file(path, os.str());
}

}  // namespace cuda_opt::bench
