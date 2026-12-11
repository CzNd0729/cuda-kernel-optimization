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

### reduction indexed

bench：1.192 ms，53.7 GB/s（1.51×）。

![Instruction Statistics](images/reduction_indexed_instruction_stats.png)
![Speed Of Light](images/reduction_indexed_speed_of_light.png)
![Compute Workload Analysis](images/reduction_indexed_compute_workload.png)
![Warp Stall](images/reduction_indexed_warp_stall.png)

- 把 `tid % (2*s) == 0` 换成 `index = 2*s*tid`，去掉取模和 warp 分歧
- 指令 1.448 亿 → 6031 万，Duration 1.77 → 1.16 ms，math_pipe_throttle 1.33 → 0.23
- 瓶颈转到 LSU：LSU 86.3%、L1/TEX 86.0%，DRAM 只有 50%
- barrier 2.21 → 6.14、short_scoreboard 2.06 → 3.53、mio_throttle 0.53 → 3.04，`indexed.cu:23` 的 LDS/STS 还在，跨步访问还有 bank conflict

### reduction sequential

bench：1.150 ms，55.7 GB/s（1.57×）。

![Instruction Statistics](images/reduction_sequential_instruction_stats.png)
![Speed Of Light](images/reduction_sequential_speed_of_light.png)
![Compute Workload Analysis](images/reduction_sequential_compute_workload.png)
![Warp Stall](images/reduction_sequential_warp_stall.png)

- 归约树改成顺序寻址（`tid < stride` 时 `sdata[tid] += sdata[tid + stride]`），消除 indexed 的 bank conflict
- 指令 6031 万 → 5181 万，耗时 1.16 → 1.11 ms，只快 4%
- LSU 89.6%、L1/TEX 89.7%、DRAM 51.9%，barrier 6.14 → 7.02，瓶颈还是 shared memory 归约树本身

### reduction multi

bench：0.608 ms，105.2 GB/s（2.97×）。

![Instruction Statistics](images/reduction_multi_instruction_stats.png)
![Speed Of Light](images/reduction_multi_speed_of_light.png)
![Compute Workload Analysis](images/reduction_multi_compute_workload.png)
![Warp Stall](images/reduction_multi_warp_stall.png)

- 每线程处理 4 个元素，block 数降到 1/4（62500 → 15625），摊薄归约树开销
- 指令 5181 万 → 1620 万，耗时 1.11 ms → 595 µs
- DRAM 96.94%（108.4 GB/s），Compute 46.7%，瓶颈回到显存带宽，long_scoreboard 4.45 → 34.85（占 stall 76.5%）

### reduction shuffle

bench：0.608 ms，105.3 GB/s（2.97×）。

![Instruction Statistics](images/reduction_shuffle_instruction_stats.png)
![Speed Of Light](images/reduction_shuffle_speed_of_light.png)
![Compute Workload Analysis](images/reduction_shuffle_compute_workload.png)
![Warp Stall](images/reduction_shuffle_warp_stall.png)

- warp shuffle 替代 shared memory 归约树，去掉 `__syncthreads` 和 LDS/STS
- barrier 3.35 → 1.40，指令 1620 万 → 1342 万
- 耗时 594.7 µs、DRAM 97.05%（108.5 GB/s）与 multi 相同，SOL 里只有 Compute 46.7% → 20.8%、L1/TEX 47.0% → 18.5% 在变；long_scoreboard 34.85 → 45.19，已经打满带宽

### reduction vectorized

bench：0.602 ms，106.3 GB/s（3.00×）。

![Instruction Statistics](images/reduction_vectorized_instruction_stats.png)
![Speed Of Light](images/reduction_vectorized_speed_of_light.png)
![Compute Workload Analysis](images/reduction_vectorized_compute_workload.png)
![Warp Stall](images/reduction_vectorized_warp_stall.png)

- float4 向量化加载 + grid-stride loop，grid 上限 4096，每线程每轮读 4 个 float
- 指令 1342 万 → 590 万
- 耗时 591.7 µs、DRAM 97.23%（108.7 GB/s）与 shuffle 相同，SOL 里只有 Compute 20.8% → 9.19%、L1/TEX 18.5% → 12.48% 在变；long_scoreboard 105.69，纯粹卡在显存带宽

### reduction cub（对照）

bench：0.600 ms，106.7 GB/s（3.01×）。

![Instruction Statistics](images/reduction_cub_instruction_stats.png)
![Compute Workload Analysis](images/reduction_cub_compute_workload.png)
![Warp Stall](images/reduction_cub_warp_stall.png)

- CUB DeviceReduce::Sum 对照
- 指令只有 146 万，Compute 2.30%
- SOL 与 vectorized 相同（DRAM 97.43% / 108.9 GB/s、Duration 592.2 µs、L1/TEX 12.52%），只有 Compute 9.19% → 2.30%，不再重复贴图
- long_scoreboard 432.98，同样卡在显存带宽，和手写版本一个水平

### 小结

- naive 1.81 ms → multi 0.608 ms（2.97×），之后 shuffle / vectorized / cub 基本不变
- 瓶颈从指令发射（Compute 75%、DRAM 33%）转到显存带宽（DRAM 97%）
- CUB 同样停在 97% DRAM，0.6 ms / ~106 GB/s 已是这块卡（理论 112 GB/s）的上限

### 基准数据

- 输入：n = 16000000 个 float（64.0 MB）
- 计时：3 次 warm-up，10 次迭代，取中位数

| 变体 | 中位耗时 (ms) | GB/s | 占理论带宽 | 相对 naive |
| --- | ---: | ---: | ---: | ---: |
| naive | 1.805 | 35.5 | 31.7% | 1.00× |
| indexed | 1.192 | 53.7 | 47.9% | 1.51× |
| sequential | 1.150 | 55.7 | 49.7% | 1.57× |
| multi | 0.608 | 105.2 | 94.0% | 2.97× |
| shuffle | 0.608 | 105.3 | 94.0% | 2.97× |
| vectorized | 0.602 | 106.3 | 94.9% | 3.00× |
| cub | 0.600 | 106.7 | 95.2% | 3.01× |

![Reduction 带宽](../results/reduction.svg)

## GEMM

### gemm naive

bench：4.358 ms，492.8 GFLOP/s（7.1% FP32 峰值）。

![Speed Of Light](images/gemm_naive_speed_of_light.png)
![Compute Workload Analysis](images/gemm_naive_compute_workload.png)

- 每个 FMA 要读 A、B 各一个 float，算术强度只有 0.25 FLOP/B
- 卡在 LSU：L1/TEX 98.18%、LSU 管线 98.0%，`naive.cu:21` 的 LDG.E 有 6711 万条
- DRAM 只有 50.3%，FMA 管线 27.2%，是每条 FMA 配两次全局 load，load 指令吞吐先被打满

