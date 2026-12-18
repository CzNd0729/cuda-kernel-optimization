// 统一基准程序：reduction / gemm / kjt / bf16。
//
// 用法：
//   bench.exe [all|reduction|gemm|kjt|bf16] [--out-dir DIR]
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_common.h"
#include "bf16/gemm/bf16_gemm.h"
#include "common/cuda_utils.h"
#include "gemm/block_tiled/block_tiled.h"
#include "gemm/cublas/cublas_gemm.h"
#include "gemm/naive/naive.h"
#include "gemm/register_tiled/register_tiled.h"
#include "gemm/tiled/tiled.h"
#include "kjt/block_per_row/kjt_block.h"
#include "kjt/warp_per_row/kjt_warp.h"
#include "reduction/cub_reduce/cub_reduce.h"
#include "reduction/indexed/indexed.h"
#include "reduction/multi/multi.h"
#include "reduction/naive/naive.h"
#include "reduction/sequential/sequential.h"
#include "reduction/shuffle/shuffle.h"
#include "reduction/vectorized/vectorized.h"

namespace {

using namespace cuda_opt;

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

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }

    void upload(const std::vector<T>& host) {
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

std::string fmt(double v, int precision = 1) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(precision) << v;
    return os.str();
}

std::vector<float> random_floats(std::size_t n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) { out[i] = dist(rng); }
    return out;
}

constexpr int kReductionSize = 16000000;
constexpr int kGemmSize = 1024;
constexpr int kWarmup = 3;
constexpr int kIters = 10;

struct ReductionRow {
    std::string variant;
    double ms = 0.0;
    double gbps = 0.0;
    double pct = 0.0;
    double speedup = 1.0;
};

void run_reduction(const std::filesystem::path& out_dir) {
    const bench::EnvInfo env = bench::query_env();
    const long long n = kReductionSize;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);

    std::vector<float> host = random_floats(static_cast<std::size_t>(n), 42u);
    DevBuf<float> d(host.size());
    d.upload(host);
    DevBuf<float> out(1);

    struct Variant {
        const char* name;
        void (*sum)(const float*, long long, float*, float*);
        long long (*partial_count)(long long);
    };
    const Variant variants[] = {
        {"naive", reduction::naive_sum, reduction::naive_partial_count},
        {"indexed", reduction::indexed_sum, reduction::indexed_partial_count},
        {"sequential", reduction::sequential_sum,
         reduction::sequential_partial_count},
        {"multi", reduction::multi_sum, reduction::multi_partial_count},
        {"shuffle", reduction::shuffle_sum, reduction::shuffle_partial_count},
        {"vectorized", reduction::vectorized_sum,
         reduction::vectorized_partial_count},
    };

    std::vector<ReductionRow> rows;
    auto add_row = [&](const std::string& name, double ms) {
        ReductionRow row;
        row.variant = name;
        row.ms = ms;
        row.gbps = bytes / (ms * 1.0e6);
        row.pct = env.bw_gbps > 0.0 ? row.gbps / env.bw_gbps * 100.0 : 0.0;
        rows.push_back(row);
    };

    std::printf("  %-12s %9s     %8s  %6s\n", "variant", "ms", "GB/s", "%BW");
    for (const Variant& v : variants) {
        const long long partial_count = v.partial_count(n);
        DevBuf<float> partial(static_cast<std::size_t>(partial_count));
        const double ms = bench::median_ms(
            [&] { v.sum(d.data(), n, partial.data(), out.data()); }, kWarmup,
            kIters);
        add_row(v.name, ms);
    }

    {
        const std::size_t temp_bytes = reduction::cub_temp_bytes(n);
        DevBuf<char> temp(temp_bytes);
        const double ms = bench::median_ms(
            [&] {
                reduction::cub_sum(d.data(), n, temp.data(), temp_bytes,
                                   out.data());
            },
            kWarmup, kIters);
        add_row("cub", ms);
    }

    const double naive_ms = rows.front().ms;
    for (ReductionRow& row : rows) {
        row.speedup = naive_ms / row.ms;
        std::printf("  %-12s %9.3f ms  %8.1f GB/s  %6.1f%%  %5.2fx\n",
                    row.variant.c_str(), row.ms, row.gbps, row.pct,
                    row.speedup);
    }

    // CSV
    std::ostringstream csv;
    csv << "variant,ms,gbps,pct_theoretical,speedup\n";
    for (const ReductionRow& row : rows) {
        csv << row.variant << "," << fmt(row.ms, 3) << "," << fmt(row.gbps, 1)
            << "," << fmt(row.pct, 1) << "," << fmt(row.speedup, 2) << "\n";
    }
    bench::write_text_file(out_dir / "reduction.csv", csv.str());

    // Markdown
    std::ostringstream md;
    md << "# Reduction 基准\n\n" << bench::env_markdown(env) << "\n";
    md << "- 输入：n = " << n << " 个 float（" << fmt(bytes / 1.0e6)
       << " MB）\n";
    md << "- 计时：" << kWarmup << " 次 warm-up，" << kIters
       << " 次迭代，取中位数\n\n";
    md << "| 变体 | 中位耗时 (ms) | GB/s | 占理论带宽 | 相对 naive |\n";
    md << "| --- | ---: | ---: | ---: | ---: |\n";
    for (const ReductionRow& row : rows) {
        md << "| " << row.variant << " | " << fmt(row.ms, 3) << " | "
           << fmt(row.gbps, 1) << " | " << fmt(row.pct, 1) << "% | "
           << fmt(row.speedup, 2) << "× |\n";
    }
    bench::write_text_file(out_dir / "reduction.md", md.str());

    // SVG
    std::vector<std::string> labels;
    std::vector<double> pct;
    std::vector<std::string> value_labels;
    for (const ReductionRow& row : rows) {
        labels.push_back(row.variant);
        pct.push_back(row.pct);
        value_labels.push_back(fmt(row.gbps, 1) + " GB/s");
    }
    bench::write_bar_chart_svg(out_dir / "reduction.svg", "Reduction 带宽",
                               "占理论带宽 (%)", labels, pct, value_labels);
}

struct GemmRow {
    std::string variant;
    double ms = 0.0;
    double gflops = 0.0;
    double pct = 0.0;
    double speedup = 1.0;
};

void run_gemm(const std::filesystem::path& out_dir) {
    const bench::EnvInfo env = bench::query_env();
    const int M = kGemmSize;
    const int N = kGemmSize;
    const int K = kGemmSize;
    const std::size_t an = static_cast<std::size_t>(M) * K;
    const std::size_t bn = static_cast<std::size_t>(K) * N;
    const std::size_t cn = static_cast<std::size_t>(M) * N;

    const std::vector<float> host_a = random_floats(an, 123u);
    const std::vector<float> host_b = random_floats(bn, 456u);
    DevBuf<float> dA(an);
    DevBuf<float> dB(bn);
    DevBuf<float> dC(cn);
    dA.upload(host_a);
    dB.upload(host_b);
    cuda_check(cudaMemset(dC.data(), 0, cn * sizeof(float)), "gemm memset C");

    struct Variant {
        const char* name;
        void (*gemm)(const float*, const float*, float*, int, int, int);
    };
    const Variant variants[] = {
        {"naive", gemm::naive_gemm},
        {"tiled", gemm::tiled_gemm},
        {"block_tiled", gemm::block_tiled_gemm},
        {"register_tiled", gemm::register_tiled_gemm},
        {"cublas", gemm::cublas_gemm},
    };

    const double flops = 2.0 * M * N * K;
    std::vector<GemmRow> rows;
    std::printf("  %-15s %9s  %9s  %6s\n", "variant", "ms", "GFLOP/s", "%FP32");
    for (const Variant& v : variants) {
        const double ms = bench::median_ms(
            [&] { v.gemm(dA.data(), dB.data(), dC.data(), M, N, K); }, kWarmup,
            kIters);
        GemmRow row;
        row.variant = v.name;
        row.ms = ms;
        row.gflops = flops / (ms * 1.0e6);
        row.pct = env.fp32_peak_gflops > 0.0
                      ? row.gflops / env.fp32_peak_gflops * 100.0
                      : 0.0;
        rows.push_back(row);
    }

    const double naive_ms = rows.front().ms;
    for (GemmRow& row : rows) {
        row.speedup = naive_ms / row.ms;
        std::printf("  %-15s %9.3f ms  %9.1f  %6.1f%%  %5.2fx\n",
                    row.variant.c_str(), row.ms, row.gflops, row.pct,
                    row.speedup);
    }

    // CSV
    std::ostringstream csv;
    csv << "variant,ms,gflops,pct_fp32_peak,speedup\n";
    for (const GemmRow& row : rows) {
        csv << row.variant << "," << fmt(row.ms, 3) << ","
            << fmt(row.gflops, 1) << "," << fmt(row.pct, 1) << ","
            << fmt(row.speedup, 2) << "\n";
    }
    bench::write_text_file(out_dir / "gemm.csv", csv.str());

    // Markdown
    std::ostringstream md;
    md << "# GEMM 基准\n\n" << bench::env_markdown(env) << "\n";
    md << "- 输入：M = N = K = " << kGemmSize << "，FP32\n";
    md << "- 计时：" << kWarmup << " 次 warm-up，" << kIters
       << " 次迭代，取中位数\n\n";
    md << "| 变体 | 中位耗时 (ms) | GFLOP/s | 占 FP32 峰值 | 相对 naive |\n";
    md << "| --- | ---: | ---: | ---: | ---: |\n";
    for (const GemmRow& row : rows) {
        md << "| " << row.variant << " | " << fmt(row.ms, 3) << " | "
           << fmt(row.gflops, 1) << " | " << fmt(row.pct, 1) << "% | "
           << fmt(row.speedup, 2) << "× |\n";
    }
    bench::write_text_file(out_dir / "gemm.md", md.str());

    // SVG
    std::vector<std::string> labels;
    std::vector<double> pct;
    std::vector<std::string> value_labels;
    for (const GemmRow& row : rows) {
        labels.push_back(row.variant);
        pct.push_back(row.pct);
        value_labels.push_back(fmt(row.gflops, 1) + " GFLOP/s");
    }
    bench::write_bar_chart_svg(out_dir / "gemm.svg", "GEMM 算力",
                               "占 FP32 峰值 (%)", labels, pct, value_labels);
}

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& h) {
    std::vector<__nv_bfloat16> out(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) {
        out[i] = __float2bfloat16(h[i]);
    }
    return out;
}

// ||got - ref||_F / ||ref||_F。
double rel_fro_error(const std::vector<float>& got,
                     const std::vector<float>& ref) {
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d =
            static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        err2 += d * d;
        ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

struct Bf16Row {
    std::string workload;
    std::string variant;
    int M = 0;
    int N = 0;
    int K = 0;
    double ms = 0.0;
    double gflops = 0.0;
    double pct = 0.0;
    double vs_register = 1.0;
    double vs_cublas = 1.0;
    double rel_error = 0.0;
    bool has_error = false;
};

void run_bf16(const std::filesystem::path& out_dir) {
    const bench::EnvInfo env = bench::query_env();

    struct Workload {
        const char* name;
        int M;
        int N;
        int K;
    };
    const Workload workloads[] = {
        {"1024", 1024, 1024, 1024},
        {"256", 256, 256, 256},
    };

    constexpr int kNumVariants = 3;
    struct Variant {
        const char* name;
        bool is_bf16;
    };
    const Variant variants[kNumVariants] = {
        {"bf16", true},
        {"register_tiled", false},
        {"cublas", false},
    };

    std::vector<Bf16Row> rows;
    std::printf("  %-6s %-15s %9s  %9s  %6s  %8s  %8s  %10s\n", "shape",
                "variant", "ms", "GFLOP/s", "%FP32", "vs_reg", "vs_cublas",
                "rel_err");
    for (const Workload& w : workloads) {
        const std::size_t an = static_cast<std::size_t>(w.M) * w.K;
        const std::size_t bn = static_cast<std::size_t>(w.K) * w.N;
        const std::size_t cn = static_cast<std::size_t>(w.M) * w.N;

        const std::vector<float> host_a = random_floats(an, 123u);
        const std::vector<float> host_b = random_floats(bn, 456u);
        const std::vector<__nv_bfloat16> host_a_bf = to_bf16(host_a);
        const std::vector<__nv_bfloat16> host_b_bf = to_bf16(host_b);

        DevBuf<float> dA(an);
        DevBuf<float> dB(bn);
        DevBuf<float> dC(cn);
        DevBuf<__nv_bfloat16> dA_bf(an);
        DevBuf<__nv_bfloat16> dB_bf(bn);
        dA.upload(host_a);
        dB.upload(host_b);
        dA_bf.upload(host_a_bf);
        dB_bf.upload(host_b_bf);

        // 以同输入的 FP32 register_tiled 输出作为误差参考。
        gemm::register_tiled_gemm(dA.data(), dB.data(), dC.data(), w.M, w.N,
                                  w.K);
        cuda_check(cudaDeviceSynchronize(), "bf16 reference synchronize");
        const std::vector<float> ref = dC.download();

        double ms_arr[kNumVariants] = {};
        double err_arr[kNumVariants] = {};
        bool has_err[kNumVariants] = {};
        for (int vi = 0; vi < kNumVariants; ++vi) {
            const Variant& v = variants[vi];
            ms_arr[vi] = bench::median_ms(
                [&] {
                    if (v.is_bf16) {
                        bf16::gemm(dA_bf.data(), dB_bf.data(), dC.data(), w.M,
                                   w.N, w.K);
                    }
                    else if (std::string(v.name) == "register_tiled") {
                        gemm::register_tiled_gemm(dA.data(), dB.data(),
                                                  dC.data(), w.M, w.N, w.K);
                    }
                    else {
                        gemm::cublas_gemm(dA.data(), dB.data(), dC.data(), w.M,
                                          w.N, w.K);
                    }
                },
                kWarmup, kIters);
            if (v.is_bf16) {
                bf16::gemm(dA_bf.data(), dB_bf.data(), dC.data(), w.M, w.N,
                           w.K);
                cuda_check(cudaDeviceSynchronize(), "bf16 output synchronize");
                err_arr[vi] = rel_fro_error(dC.download(), ref);
                has_err[vi] = true;
            }
        }

        const double flops = 2.0 * w.M * w.N * w.K;
        for (int vi = 0; vi < kNumVariants; ++vi) {
            Bf16Row row;
            row.workload = w.name;
            row.variant = variants[vi].name;
            row.M = w.M;
            row.N = w.N;
            row.K = w.K;
            row.ms = ms_arr[vi];
            row.gflops = flops / (row.ms * 1.0e6);
            row.pct = env.fp32_peak_gflops > 0.0
                          ? row.gflops / env.fp32_peak_gflops * 100.0
                          : 0.0;
            row.vs_register = ms_arr[1] / row.ms;
            row.vs_cublas = ms_arr[2] / row.ms;
            row.rel_error = err_arr[vi];
            row.has_error = has_err[vi];
            rows.push_back(row);
            if (row.has_error) {
                std::printf(
                    "  %-6s %-15s %9.3f ms  %9.1f  %6.1f%%  %7.2fx  %7.2fx  "
                    "%10.4f\n",
                    row.workload.c_str(), row.variant.c_str(), row.ms,
                    row.gflops, row.pct, row.vs_register, row.vs_cublas,
                    row.rel_error);
            }
            else {
                std::printf(
                    "  %-6s %-15s %9.3f ms  %9.1f  %6.1f%%  %7.2fx  %7.2fx  "
                    "%10s\n",
                    row.workload.c_str(), row.variant.c_str(), row.ms,
                    row.gflops, row.pct, row.vs_register, row.vs_cublas, "-");
            }
        }
    }

    // CSV
    std::ostringstream csv;
    csv << "workload,M,N,K,variant,ms,gflops,pct_fp32_peak,vs_register_tiled,"
           "vs_cublas,rel_error_vs_fp32\n";
    for (const Bf16Row& row : rows) {
        csv << row.workload << "," << row.M << "," << row.N << "," << row.K
            << "," << row.variant << "," << fmt(row.ms, 3) << ","
            << fmt(row.gflops, 1) << "," << fmt(row.pct, 1) << ","
            << fmt(row.vs_register, 2) << "," << fmt(row.vs_cublas, 2) << ",";
        if (row.has_error) { csv << fmt(row.rel_error, 4); }
        csv << "\n";
    }
    bench::write_text_file(out_dir / "bf16.csv", csv.str());

    // Markdown
    std::ostringstream md;
    md << "# BF16 GEMM 基准\n\n" << bench::env_markdown(env) << "\n";
    md << "- 负载：方阵 1024 与 256（后者算术强度较低）" << "\n";
    md << "- 输入 A、B 为 BF16（存前按 `__float2bfloat16` 从 FP32 舍入），"
          "输出 C 为 FP32\n";
    md << "- 对照：FP32 `register_tiled`（同 64x64 tile / 4x4 寄存器分块 / "
          "K-tile 16）与 cuBLAS `cublasSgemm`\n";
    md << "- 计时：" << kWarmup << " 次 warm-up，" << kIters
       << " 次迭代，取中位数\n";
    md << "- 相对 register_tiled / cuBLAS 列：`对照耗时 / 该变体耗时`，"
          ">1 表示更快\n";
    md << "- 误差：BF16 输出相对同输入 FP32 `register_tiled` 输出的 "
          "Frobenius 相对误差（`||got - ref||_F / ||ref||_F`）\n\n";
    md << "| 负载 | 变体 | 中位耗时 (ms) | GFLOP/s | 占 FP32 峰值 | "
          "相对 register_tiled | 相对 cuBLAS | Frobenius 相对误差 |\n";
    md << "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    for (const Bf16Row& row : rows) {
        md << "| " << row.workload << " | " << row.variant << " | "
           << fmt(row.ms, 3) << " | " << fmt(row.gflops, 1) << " | "
           << fmt(row.pct, 1) << "% | " << fmt(row.vs_register, 2) << "× | "
           << fmt(row.vs_cublas, 2) << "× | ";
        if (row.has_error) { md << fmt(row.rel_error, 4); }
        else { md << "-"; }
        md << " |\n";
    }
    bench::write_text_file(out_dir / "bf16.md", md.str());

    // SVG
    std::vector<std::string> labels;
    std::vector<double> pct;
    std::vector<std::string> value_labels;
    for (const Bf16Row& row : rows) {
        if (row.variant == "cublas") { continue; }
        labels.push_back(row.workload + "/" + row.variant);
        pct.push_back(row.pct);
        value_labels.push_back(fmt(row.gflops, 1) + " GFLOP/s");
    }
    bench::write_bar_chart_svg(out_dir / "bf16.svg", "BF16 GEMM 算力",
                               "占 FP32 峰值 (%)", labels, pct, value_labels);
}

struct KjtWorkload {
    std::string name;
    std::vector<int> offsets;
    std::vector<float> values;

    int rows() const { return static_cast<int>(offsets.size()) - 1; }
    long long elements() const { return offsets.back(); }
};

KjtWorkload make_kjt_workload(const std::string& name,
                              const std::vector<int>& lengths,
                              std::uint32_t seed) {
    KjtWorkload w;
    w.name = name;
    w.offsets.reserve(lengths.size() + 1);
    w.offsets.push_back(0);
    for (int len : lengths) {
        w.offsets.push_back(w.offsets.back() + len);
    }
    w.values = random_floats(static_cast<std::size_t>(w.offsets.back()), seed);
    return w;
}

struct KjtRow {
    std::string workload;
    std::string variant;
    int rows = 0;
    long long elements = 0;
    double ms = 0.0;
    double gbps = 0.0;
    double pct = 0.0;
    double rows_per_s = 0.0;
};

void run_kjt(const std::filesystem::path& out_dir) {
    const bench::EnvInfo env = bench::query_env();

    const std::vector<int> short_lengths(131072, 8);
    const std::vector<int> long_lengths(64, 65536);
    const int pattern[] = {1, 7, 63, 255, 1023};
    std::vector<int> mixed_lengths;
    mixed_lengths.reserve(8192);
    for (int i = 0; i < 8192; ++i) {
        mixed_lengths.push_back(pattern[i % 5]);
    }

    const std::vector<KjtWorkload> workloads = {
        make_kjt_workload("short", short_lengths, 31u),
        make_kjt_workload("long", long_lengths, 37u),
        make_kjt_workload("mixed", mixed_lengths, 41u),
    };

    struct Variant {
        const char* name;
        void (*sum)(const int*, const float*, float*, int);
    };
    const Variant variants[] = {
        {"block_per_row", kjt::block_per_row_sum},
        {"warp_per_row", kjt::warp_per_row_sum},
    };

    std::vector<KjtRow> rows;
    std::printf("  %-6s %-14s %9s  %8s  %6s  %12s\n", "load", "variant", "ms",
                "GB/s", "%BW", "rows/s");
    for (const KjtWorkload& w : workloads) {
        DevBuf<int> d_offsets(w.offsets.size());
        DevBuf<float> d_values(w.values.size());
        DevBuf<float> d_out(static_cast<std::size_t>(w.rows()));
        d_offsets.upload(w.offsets);
        d_values.upload(w.values);

        for (const Variant& v : variants) {
            const double ms = bench::median_ms(
                [&] {
                    v.sum(d_offsets.data(), d_values.data(), d_out.data(),
                          w.rows());
                },
                kWarmup, kIters);

            KjtRow row;
            row.workload = w.name;
            row.variant = v.name;
            row.rows = w.rows();
            row.elements = w.elements();
            row.ms = ms;
            const double bytes =
                (static_cast<double>(w.elements()) + w.rows()) * sizeof(float);
            row.gbps = bytes / (ms * 1.0e6);
            row.pct = env.bw_gbps > 0.0 ? row.gbps / env.bw_gbps * 100.0 : 0.0;
            row.rows_per_s = static_cast<double>(w.rows()) * 1000.0 / ms;
            rows.push_back(row);
            std::printf("  %-6s %-14s %9.3f ms  %8.1f GB/s  %6.1f%%  %12.0f\n",
                        row.workload.c_str(), row.variant.c_str(), row.ms,
                        row.gbps, row.pct, row.rows_per_s);
        }
    }

    // CSV
    std::ostringstream csv;
    csv << "load,variant,rows,elements,ms,gbps,pct_theoretical,rows_per_s\n";
    for (const KjtRow& row : rows) {
        csv << row.workload << "," << row.variant << "," << row.rows << ","
            << row.elements << "," << fmt(row.ms, 3) << ","
            << fmt(row.gbps, 1) << "," << fmt(row.pct, 1) << ","
            << fmt(row.rows_per_s, 0) << "\n";
    }
    bench::write_text_file(out_dir / "kjt.csv", csv.str());

    // Markdown
    std::ostringstream md;
    md << "# KJT 基准\n\n" << bench::env_markdown(env) << "\n";
    md << "- 负载：short 131072 行 × 8 元素；long 64 行 × 65536 元素；"
          "mixed 8192 行，行长循环 {1, 7, 63, 255, 1023}\n";
    md << "- 计时：" << kWarmup << " 次 warm-up，" << kIters
       << " 次迭代，取中位数\n";
    md << "- 带宽口径：`values` 读字节 + `out` 写字节\n\n";
    md << "| 负载 | 变体 | 行数 | 总元素 | 中位耗时 (ms) | GB/s | 占理论带宽 | rows/s |\n";
    md << "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    for (const KjtRow& row : rows) {
        md << "| " << row.workload << " | " << row.variant << " | " << row.rows
           << " | " << row.elements << " | " << fmt(row.ms, 3) << " | "
           << fmt(row.gbps, 1) << " | " << fmt(row.pct, 1) << "% | "
           << fmt(row.rows_per_s, 0) << " |\n";
    }
    bench::write_text_file(out_dir / "kjt.md", md.str());

    // SVG
    std::vector<std::string> labels;
    std::vector<double> pct;
    std::vector<std::string> value_labels;
    for (const KjtRow& row : rows) {
        labels.push_back(row.workload + "/" + row.variant);
        pct.push_back(row.pct);
        value_labels.push_back(fmt(row.gbps, 1) + " GB/s");
    }
    bench::write_bar_chart_svg(out_dir / "kjt.svg", "KJT 带宽",
                               "占理论带宽 (%)", labels, pct, value_labels);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string suite = "all";
        std::filesystem::path out_dir = "results";
        bool suite_set = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--out-dir") {
                if (i + 1 >= argc) { throw std::invalid_argument("--out-dir 缺少路径"); }
                out_dir = argv[++i];
            }
            else if (!arg.empty() && arg[0] == '-') {
                throw std::invalid_argument("未知选项：" + arg);
            }
            else if (!suite_set) {
                suite = arg;
                suite_set = true;
            }
            else {
                throw std::invalid_argument("多余的参数：" + arg);
            }
        }

        const bool known = suite == "all" || suite == "reduction" ||
                           suite == "gemm" || suite == "kjt" || suite == "bf16";
        if (!known) { throw std::invalid_argument("未知套件：" + suite); }

        const bool run_all = suite == "all";
        if (run_all || suite == "reduction") { run_reduction(out_dir); }
        if (run_all || suite == "gemm") { run_gemm(out_dir); }
        if (run_all || suite == "kjt") { run_kjt(out_dir); }
        if (run_all || suite == "bf16") { run_bf16(out_dir); }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench 失败：%s\n", e.what());
        return 1;
    }
}
