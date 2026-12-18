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

### gemm tiled

bench：4.084 ms，525.8 GFLOP/s（7.5%，1.07×）。

![Speed Of Light](images/gemm_tiled_speed_of_light.png)
![Compute Workload Analysis](images/gemm_tiled_compute_workload.png)

- shared memory tiling，block 内协作把 A、B 的 tile 搬进 shared memory
- DRAM 50.3% → 30.4%，指令 1.57 亿 → 1.01 亿
- 每个 FMA 还是要读两次 shared memory，L1/TEX 79.5%、mio_throttle 20.9，瓶颈从全局 load 换成 shared load
- ncu 中耗时 5.02 → 4.39 ms，1.15×

### gemm block_tiled

bench：3.046 ms，705.1 GFLOP/s（10.1%，1.43×）。

![Speed Of Light](images/gemm_block_tiled_speed_of_light.png)
![Compute Workload Analysis](images/gemm_block_tiled_compute_workload.png)

- 1D block tiling，一个线程算同一行/列的多个输出，把 shared load 在寄存器里复用
- DRAM 30.4% → 16.2%，指令 1.01 亿 → 9450 万
- Compute 25.6%、Memory 40.6%，ncu 标 Latency Issue，barrier 7.5、long_scoreboard 7.3、mio_throttle 6.7 分散
- ncu 中耗时 4.39 → 3.54 ms，只快了 1.40×

### gemm register_tiled

bench：0.732 ms，2933.3 GFLOP/s（42.0%，5.95×）。

![Speed Of Light](images/gemm_register_tiled_speed_of_light.png)
![Compute Workload Analysis](images/gemm_register_tiled_compute_workload.png)

- 2D register tiling，每线程算 4×4 输出块（16 个累加器），A、B 在寄存器里各复用 4 次，Bs 用 float4（LDS.128）加载、As 标量加载
- 指令 9450 万 → 6039 万，IPC 1.00 → 2.61，Issue Slots 23.0% → 64.0%，ncu 中耗时 3.54 ms → 864 µs
- Compute 64.0%、Memory 65.5% 持平，Shared FMA Heavy 40.3%、LSU 53.6%
- stall 主要是 not_selected 3.22，算力和访存都吃上了

### gemm cublas

bench：0.479 ms，4487.4 GFLOP/s（64.2%，9.11×）；nsys 里 kernel 0.459 ms（约 67% 峰值），与 bench 基本一致。

![Speed Of Light](images/gemm_cublas_speed_of_light.png)
![Compute Workload Analysis](images/gemm_cublas_compute_workload.png)

- cuBLAS 对照（`ampere_sgemm_128x64_nn`）
- block 128、122 个寄存器，occupancy 30.6%，但 IPC 2.84、Issue Slots 69.8%、FMA 59.1%、DRAM 62.6%，stall 只剩 not_selected 1.62
- 和 register_tiled 比（ncu）：523.7 vs 864.3 µs，指令 3980 万 vs 6039 万，差在 LSU 指令偏多、FMA 没喂满

### 小结

- naive 4.36 ms → register_tiled 0.732 ms（5.95×，42% FP32 峰值），cuBLAS 0.479 ms（64% 峰值）
- 瓶颈从全局 load 打满 LSU → shared load 打满 LSU → Latency Issue → register_tiled 算力/访存平衡


### 差距分析

- 差距：`register_tiled` 0.732 ms vs cuBLAS 0.479 ms；ncu 下 864 vs 524 µs，约 1.65×。
- 拆分：指令数 60.39M vs 39.80M（1.52×），IPC 2.61 vs 2.84（1.09×），1.52 × 1.09 ≈ 1.65 与耗时比一致，差距主要在指令数而不是单条指令的执行速度。
- 多出来的指令主要来自：
  - 每线程只算 4×4 输出块，寄存器级复用率低于 cuBLAS（128×64 block、122 个寄存器），每个 FMA 需要配更多 shared load；
  - 搬运阶段有逐元素边界判断和地址计算，每个 k-tile 两次 `__syncthreads()`，且没有 double buffering，搬运和计算串行。
- 进一步优化方向：减少每个 FMA 附带的指令——更大的每线程输出块、向量化并去掉搬运中的边界判断、double buffering。

### 基准数据

- 输入：M = N = K = 1024，FP32
- 计时：3 次 warm-up，10 次迭代，取中位数

| 变体 | 中位耗时 (ms) | GFLOP/s | 占 FP32 峰值 | 相对 naive |
| --- | ---: | ---: | ---: | ---: |
| naive | 4.358 | 492.8 | 7.1% | 1.00× |
| tiled | 4.084 | 525.8 | 7.5% | 1.07× |
| block_tiled | 3.046 | 705.1 | 10.1% | 1.43× |
| register_tiled | 0.732 | 2933.3 | 42.0% | 5.95× |
| cublas | 0.479 | 4487.4 | 64.2% | 9.11× |

![GEMM 算力](../results/gemm.svg)

## BF16 GEMM

### bf16 gemm vs FP32 gemm

bench：1024³ 0.842 ms，2551.1 GFLOP/s（36.5% FP32 峰值），相对同结构 FP32 `register_tiled` 0.86×；输出相对 FP32 参考的 Frobenius 相对误差 0.0021。

BF16：

![bf16 Speed Of Light](images/bf16_speed_of_light.png)
![bf16 Memory Workload Analysis](images/bf16_memory_workload.png)

FP32 `register_tiled`：

![register_tiled Speed Of Light](images/bf16_register_tiled_speed_of_light.png)
![register_tiled Memory Workload Analysis](images/bf16_register_tiled_memory_workload.png)

- 结构与 `gemm register_tiled` 相同（64×64 block、K-tile 16、每线程 4×4 输出），只把 A、B 换成 `__nv_bfloat16` 存储，计算前转 FP32；输出仍为 FP32
- 带宽：DRAM 读 26.263 vs 52.205 MB（0.50×），L2 流量 74.3 vs 138.7 MB，DRAM 吞吐 26.0% vs 58.6%；DRAM 写 4.425 vs 4.446 MB 不变（输出 FP32）
- 算力：Compute 67.8% vs 64.0%，仍是 FP32 FMA + 转换，另有 shared load 2-way bank conflict（潜在开销 11.2%），ncu 中 1024³ 耗时 1.063 vs 0.873 ms（0.82×），没有更快
- 误差：输入 BF16 舍入、FP32 累加，1024³ 和 256³ 的 Frobenius 相对误差均为 0.0021

### 基准数据

- 输入：A、B 为 BF16，C 为 FP32；1024³ 与 256³ 方阵
- 对照：FP32 `register_tiled`（同结构）、FP32 cuBLAS `cublasSgemm`
- 计时：3 次 warm-up，10 次迭代，取中位数
- 误差：相对同输入 FP32 `register_tiled` 输出的 Frobenius 相对误差

| 负载 | 变体 | 中位耗时 (ms) | GFLOP/s | 占 FP32 峰值 | 相对 register_tiled | 相对 cuBLAS | Frobenius 相对误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | bf16 | 0.842 | 2551.1 | 36.5% | 0.86× | 0.58× | 0.0021 |
| 1024 | register_tiled | 0.728 | 2950.2 | 42.2% | 1.00× | 0.67× | - |
| 1024 | cublas | 0.485 | 4424.4 | 63.3% | 1.50× | 1.00× | - |
| 256 | bf16 | 0.036 | 936.2 | 13.4% | 1.07× | 1.04× | 0.0021 |
| 256 | register_tiled | 0.038 | 873.8 | 12.5% | 1.00× | 0.97× | - |
| 256 | cublas | 0.037 | 902.0 | 12.9% | 1.03× | 1.00× | - |

![BF16 GEMM 算力](../results/bf16.svg)

图中只对比 `bf16` 与本结构 FP32 `register_tiled`；`cublas` 为 FP32 `cublasSgemm` 对照，仅列在表中。

## KJT

三种负载：short 为 131072 行 × 8 元素（行多、行长极短），long 为 64 行 × 65536 元素（行少、行长极长），mixed 为 8192 行，行长在 {1, 7, 63, 255, 1023} 间循环。

ncu 指标（`--set full`，取自 `results/profiles/kjt_ncu_metrics.csv`）：

| 负载 | 变体 | Duration (ms) | DRAM | L1/TEX | Compute | 指令数 | IPC | Occupancy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | block_per_row | 2.460 | 2.05% | 88.78% | 88.72% | 112,984,064 | 1.69 | 91.37% |
| short | warp_per_row | 0.150 | 33.69% | 60.82% | 59.98% | 6,946,816 | 1.74 | 95.69% |
| long | block_per_row | 0.161 | 94.95% | 12.09% | 6.78% | 841,600 | 0.19 | 53.21% |
| long | warp_per_row | 0.161 | 95.90% | 31.04% | 6.19% | 307,776 | 0.18 | 17.15% |
| mixed | block_per_row | 0.172 | 48.93% | 83.36% | 82.53% | 7,469,366 | 1.62 | 92.48% |
| mixed | warp_per_row | 0.090 | 93.07% | 16.07% | 15.76% | 825,676 | 0.36 | 65.09% |

### kjt block_per_row

bench：short 1.962 ms，2.4 GB/s（2.1%）；long 0.164 ms，102.4 GB/s（91.4%）；mixed 0.146 ms，60.8 GB/s（54.3%）。

- short：每 block 256 线程只处理 8 个元素，瓶颈在 LSU 和 shared memory 归约；指令 1.13 亿条，是 warp 版的 16 倍
- long：已吃满带宽，occupancy 53.21%、IPC 0.19，受显存延迟限制
- mixed：短行占比高，仍受 LSU 和归约开销限制

### kjt warp_per_row

bench：short 0.135 ms，34.9 GB/s（31.2%）；long 0.164 ms，102.6 GB/s（91.6%）；mixed 0.108 ms，81.8 GB/s（73.0%）。

- short：指令 695 万条，每 warp 只读 8 个 float，访存请求不够密，打不满带宽
- long：occupancy 只有 17.15%（64 行只够 8 个 block），但长循环足以掩盖延迟
- mixed：接近带宽上限

### 小结

- warp-per-row 在 short（14.5×）和 mixed（1.35×）明显更快，long 持平
- block-per-row 在短行下每 block 只有少量线程有效，同步和归约开销占主导；warp-per-row 每 warp 一行，线程利用率高
- long 两者都到达带宽上限（~100 GB/s）

### 基准数据

- 计时：3 次 warm-up，10 次迭代，取中位数
- 带宽口径：`values` 读字节 + `out` 写字节

| 负载 | 变体 | 行数 | 总元素 | 中位耗时 (ms) | GB/s | 占理论带宽 | rows/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short | block_per_row | 131072 | 1048576 | 1.962 | 2.4 | 2.1% | 66806390 |
| short | warp_per_row | 131072 | 1048576 | 0.135 | 34.9 | 31.2% | 969696962 |
| long | block_per_row | 64 | 4194304 | 0.164 | 102.4 | 91.4% | 390625 |
| long | warp_per_row | 64 | 4194304 | 0.164 | 102.6 | 91.6% | 391313 |
| mixed | block_per_row | 8192 | 2209670 | 0.146 | 60.8 | 54.3% | 56140351 |
| mixed | warp_per_row | 8192 | 2209670 | 0.108 | 81.8 | 73.0% | 75549654 |

![KJT 带宽](../results/kjt.svg)
