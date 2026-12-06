# 性能分析

## 环境

| 项 | 值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3050 4GB Laptop GPU |
| 计算能力 | 8.6 |
| SM 数 | 20 |
| CUDA runtime | 13.2 |
| 驱动支持的 CUDA | 13.2 |
| 理论带宽 | 112.0 GB/s |
| 理论 FP32 峰值 | 6988.8 GFLOP/s |

## Reduction

### reduction naive

bench：1.805 ms，35.5 GB/s（31.7% 理论带宽）。

![Instruction Statistics](images/reduction_naive_instruction_stats.png)
![Speed Of Light](images/reduction_naive_speed_of_light.png)
![Compute Workload Analysis](images/reduction_naive_compute_workload.png)
![Warp Stall](images/reduction_naive_warp_stall.png)

- Compute 75.0%、DRAM 32.7%，是指令受限不是带宽受限
- 指令 1.448 亿条（每元素约 290 条，FP32 加法只占 2.8%），都花在 `tid % (2*s)`、分支、8 层 shared 归约树和 `__syncthreads` 上
- stall 是 wait 3.50、not_selected 2.22、barrier 2.21，long_scoreboard 只有 1.54，不在等显存

