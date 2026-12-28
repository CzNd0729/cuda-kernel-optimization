# cuda-kernel-optimization

CUDA Reduction / GEMM / KJT kernel 的性能优化实践。

- **Reduction**：naive → indexed → sequential → multi → shuffle → vectorized，附 CUB `DeviceReduce` 对照
- **GEMM**：naive → tiled → block_tiled → register_tiled，附 cuBLAS 对照
- **KJT（变长求和）**：block-per-row、warp-per-row
- **BF16 GEMM**：CUDA Core 标量路线（BF16 存储 + FP32 累加），2D 寄存器分块，附 FP32 `register_tiled` 与 cuBLAS 对照

## 环境依赖

- Windows 10/11 + PowerShell 5.1+（Linux 下可直接用 CMake 构建）
- Visual Studio Build Tools（安装「使用 C++ 的桌面开发」）
- CMake ≥ 3.24（Visual Studio 自带或单独安装）
- CUDA Toolkit 13.2
- NVIDIA GPU（实测 RTX 3050 4GB Laptop，计算能力 8.6）
- 可选：compute-sanitizer（CUDA 自带）、Nsight Compute / Nsight Systems

不需要手动打开 VS 开发者终端：`scripts/build.ps1` 会通过 vswhere 初始化 MSVC 环境，并自动查找 `nvcc`（`CUDA_PATH` 或默认安装目录）。

## 一键复现

```powershell
git clone https://github.com/CzNd0729/cuda-kernel-optimization.git
cd cuda-kernel-optimization

.\scripts\build.ps1 test              # 编译并运行全部正确性测试
.\scripts\build.ps1 test -Sanitize    # compute-sanitizer memcheck
.\scripts\build.ps1 bench             # 编译并运行全部基准，刷新 results/
```

其他用法：

```powershell
.\scripts\build.ps1 all                    # test + bench
.\scripts\build.ps1 bench -Suite reduction # 只跑单个套件：reduction / gemm / kjt / bf16 / all
.\scripts\build.ps1 test -Arch sm_86       # 默认 -Arch native
.\scripts\build.ps1 clean                  # 删除 build/
```

中间产物在 `build/`（已忽略），基准结果写到 `results/`。

Linux 下用 CMake 直接构建（CMake ≥ 3.24、CUDA Toolkit、支持 C++20 的 GCC/Clang）：

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build
ctest --test-dir build                       # 正确性测试
./build/bin/bench all --out-dir results      # 基准
```

## 基准说明

- 计时：3 次 warm-up，10 次迭代取中位数
- Reduction：16,000,000 个 float，指标为耗时、GB/s、占理论带宽比例（按读入字节计）
- GEMM：1024×1024 方阵，FP32，指标为耗时、GFLOP/s、占 FP32 峰值比例，含 cuBLAS 对照
- KJT：short（131072 行 × 8 元素）、long（64 行 × 65536 元素）、mixed（8192 行，行长循环 `{1, 7, 63, 255, 1023}`），指标为耗时、GB/s、rows/s
- BF16 GEMM：256 与 1024 方阵，A、B 为 BF16，C 为 FP32，指标为耗时、GFLOP/s、占理论 FP32 峰值比例、相对 FP32 `register_tiled` / cuBLAS 的倍率以及 Frobenius 相对误差
- 结果文件：`results/<suite>.csv`、`<suite>.md`、`<suite>.svg`；Profile 证据在 `results/profiles/`

## 目录结构

```
src/<family>/<level>/   # 各优化级别的 kernel 实现
tests/<family>/         # 正确性测试
bench/                  # 统一基准程序 bench.cu
scripts/build.ps1       # Windows 构建、测试、基准入口（调用 CMake）
CMakeLists.txt          # 跨平台构建配置
results/                # 基准数据、图表与 Profile 证据
report/                 # 性能分析报告与 Nsight 截图
```

## 报告

性能分析报告见 [report/report.md](report/report.md)。

## 说明

- `src/` 下的 kernel 实现（`.cu`）均为本人手写；
- `src/` 下的头文件（`.h` 中的接口声明、数据结构与数据约定）以及 `src/common/cuda_utils.h` 等辅助工具由 AI 辅助完成；
- `tests/` 与 `bench/` 的测试、基准代码在 AI 辅助下完成；
- 部分文档（包括本 README 与报告）使用 AI 优化过表达，所有数据均来自本仓库代码的实测结果。
