# CUDA Kernel 性能优化实验报告

## 1 问题背景

本项目的目标是在手写 CUDA kernel 上完成从正确基线到接近硬件上限的优化过程：每一级只引入一个主要改动，用基准计时和 Nsight Compute 指标确认瓶颈变化，并以 CUB、cuBLAS 等库实现作为对照，验证手写版本距离硬件上限还有多远。

项目覆盖四类负载：

| 负载 | 计算内容 | 规模 | 瓶颈类型 | 理论上限 |
| --- | --- | --- | --- | --- |
| Reduction | FP32 求和 | 1600 万个 float（64 MB 读） | 访存受限 | 112.0 GB/s → 约 0.57 ms |
| GEMM | FP32 矩阵乘 | 1024×1024 方阵（2.15 GFLOP） | 计算受限 | 6988.8 GFLOP/s → 约 0.31 ms |
| KJT | 变长行求和 | short / long / mixed 三种行长分布 | 线程映射与访存效率 | 以带宽上限为参照 |
| BF16 GEMM | BF16 存储、FP32 累加的矩阵乘 | 1024³、256³ 方阵 | 访存与转换开销的权衡 | 以 FP32 峰值和带宽为参照 |

其中 Reduction 和 GEMM 分别代表两类典型并行模式：前者访存密集，优化目标是打满显存带宽；后者计算密集，优化目标是提高数据复用和算力利用率。KJT 考察不规则行长下的线程映射与负载均衡；BF16 GEMM 是低精度延伸，A、B 以 BF16 存储使读流量减半，但仍走 CUDA Core 标量路线（BF16 存储、FP32 累加），用来观察存储节省能否转化为实际加速。

实验环境为 NVIDIA GeForce RTX 3050 4GB Laptop GPU（计算能力 8.6，20 个 SM，CUDA 13.2），理论带宽 112.0 GB/s，理论 FP32 峰值 6988.8 GFLOP/s。受 4 GB 显存限制，GEMM 与 BF16 GEMM 主测 1024³ 方阵。

## 2 方案设计

### 2.1 Reduction

设计主线：先消除指令和同步开销，再摊薄归约树成本，最后用向量化把访存吞吐推到带宽上限。

| 级别 | 改动 | 设计意图 |
| --- | --- | --- |
| naive | 每 block 256 线程，两阶段 shared memory 归约树，`tid % (2*s) == 0` 选择活跃线程 | 正确基线 |
| indexed | 用 `index = 2*s*tid` 显式索引 | 消除取模运算和由此产生的 warp 分歧 |
| sequential | 归约树改为 `tid < s` 的顺序寻址 | 消除跨步访问的 shared memory bank conflict |
| multi | 每线程处理 4 个元素 | block 数降为 1/4，摊薄归约树与 `__syncthreads` 开销 |
| shuffle | warp 内用 `__shfl_down_sync` 归约，warp 间仍用 shared memory | 去掉大部分 `__syncthreads` 与 LDS/STS |
| vectorized | float4 向量化加载 + grid-stride loop，grid 上限 4096 | 减少指令数、提高每线程访存效率 |
| cub | CUB `DeviceReduce::Sum` | 库实现对照，验证带宽上限 |

### 2.2 GEMM

设计主线：不断提高每个字节数据的复用次数，让瓶颈从全局内存 load 转到 shared memory load，再到算力与访存平衡。

| 级别 | 改动 | 设计意图 |
| --- | --- | --- |
| naive | 每线程计算一个输出，直接读全局 A、B | 正确基线，算术强度 0.25 FLOP/B |
| tiled | 32×32 block，A、B tile 协作搬入 shared memory，每线程仍计算一个输出 | 用 shared memory 复用全局读，降低全局流量 |
| block_tiled | 32×128 输出 tile、K-tile 8；每线程计算同一行 4 个相邻输出，B 用 float4 从 shared memory 读 | 一维寄存器复用，减少 shared load |
| register_tiled | 64×64 输出 tile、K-tile 16；每线程计算 4×4 输出（16 个累加器），A 标量、B float4 从 shared memory 读 | 二维寄存器复用，A、B 各复用 4 次 |
| cublas | cuBLAS `cublasSgemm` | 库实现对照 |

### 2.3 KJT

设计主线：行长差异大，线程映射粒度需要与行长匹配，因此用两种映射分别覆盖“行多且短”和“行少且长”两端。

| 级别 | 改动 | 设计意图 |
| --- | --- | --- |
| block_per_row | 每 block 256 线程处理一行，block 内用 shared memory 归约 | 适合长行，线程都能参与计算 |
| warp_per_row | 每 warp 处理一行，warp 内用 shuffle 归约，grid 上限 4096 | 适合短行，减少线程浪费与同步开销 |

两种实现都在 short、long、mixed 三种行长分布上运行，用来观察行长变化对线程利用率和带宽的影响。

### 2.4 BF16 GEMM

设计主线：与 FP32 `register_tiled` 保持相同的分块和线程映射（64×64 tile、K-tile 16、每线程 4×4 输出），只把 A、B 的存储与 shared memory 改为 `__nv_bfloat16`，计算前在寄存器中转成 FP32，结果仍为 FP32。目的是把 A、B 的全局读流量减半，观察在计算仍为 FP32 FMA 的前提下，存储节省能否转化为实际加速。

| 项 | FP32 `register_tiled` | BF16 GEMM |
| --- | --- | --- |
| 输入 / 输出 | FP32 / FP32 | BF16 / FP32 |
| 分块与线程映射 | 64×64 tile、K-tile 16、每线程 4×4 | 相同 |
| shared memory | `float`，B 用 float4 读 | `__nv_bfloat16`，B 用 `__nv_bfloat162` 读 |
| 计算 | FP32 FMA | 转 FP32 后做 FP32 FMA |

## 3 关键代码说明

### 3.1 Reduction

**归约树寻址的演进**。naive 用取模判断活跃线程，indexed 改为显式计算下标，sequential 再改成顺序寻址：

```cuda
// naive
if (tid % (2 * s) == 0) {
    sdata[tid] += sdata[tid + s];
}

// indexed
const int index = 2 * s * tid;
if (index < blockDim.x) {
    sdata[index] += sdata[index + s];
}

// sequential
if (tid < s) {
    sdata[tid] += sdata[tid + s];
}
```

naive 的取模会在一个 warp 内产生分歧，只有部分线程执行加法；indexed 用显式下标去掉取模和分支判断；sequential 让相邻线程访问相邻的 shared memory 元素，消除跨步访问带来的 bank conflict。

**每线程多元素**。multi 在进入归约树之前，先让每个线程把 4 个全局元素累加到一个寄存器：

```cuda
float sum = 0.0f;
#pragma unroll
for (int k = 0; k < kItems; k++) {
    const long long i = base + k * blockDim.x + tid;
    if (i < n) {
        sum += d[i];
    }
}
sdata[tid] = sum;
```

这样每个 block 负责 4 倍的数据量，block 数降为原来的 1/4，归约树和 `__syncthreads` 的次数随之减少。

**warp shuffle 归约**。shuffle 在 warp 内用 `__shfl_down_sync` 完成归约，不再经过 shared memory：

```cuda
__device__ float warp_reduce_sum(float v) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}
```

每个 warp 先把 lane 0 的部分和写入 shared memory 中的 `warp_sums`，再由 warp 0 做一次 warp 内归约。这样只有 warp 之间的汇总需要一次 `__syncthreads`，去掉了 shared memory 归约树的多次同步和 LDS/STS。

**向量化加载与 grid-stride loop**。vectorized 把输入视为 `float4`，每个线程每次循环读 4 个 float，并用 grid-stride loop 控制 grid 规模：

```cuda
for (long long i = blockIdx.x * blockDim.x + tid; i < n4; i += stride) {
    const float4 v = d4[i];
    sum += (v.x + v.y) + (v.z + v.w);
}
if (blockIdx.x == 0 && tid == 0) {
    for (int i = 0; i < tail_count; ++i) {
        sum += tail[i];
    }
}
```

`n4 = n / 4`，不足 4 个元素的尾部由 block 0 的线程 0 单独处理。grid 上限设为 4096，避免元素数很大时启动过多 block。

### 3.2 GEMM

**shared memory tiling**。tiled 让 block 内线程协作把 A、B 的一个 32×32 tile 搬进 shared memory，再各自计算一个输出：

```cuda
As[ty][tx] = (m < M && ak < K) ? A[m * K + ak] : 0.0f;
Bs[ty][tx] = (bk < K && n < N) ? B[bk * N + n] : 0.0f;
__syncthreads();
#pragma unroll
for (int k = 0; k < kTile; ++k) {
    acc += As[ty][k] * Bs[k][tx];
}
__syncthreads();
```

每个全局元素被 block 内多个线程复用，全局读流量明显下降；但每次 FMA 仍要读两次 shared memory，瓶颈转移到 shared load。

**一维寄存器复用**。block_tiled 把输出 tile 扩到 32×128，每个线程计算同一行 4 个相邻列，B 用 float4 一次读入：

```cuda
const float a = As[ty][k];
const float4 b =
    *reinterpret_cast<const float4*>(&Bs[k][tx * kPerThreadN]);
acc[0] += a * b.x;
acc[1] += a * b.y;
acc[2] += a * b.z;
acc[3] += a * b.w;
```

一个 A 值配 4 个 B 值，把 shared load 的次数摊薄到 4 个 FMA 上。K-tile 取 8。

**二维寄存器分块**。register_tiled 把 tile 设为 64×64、K-tile 16，16×16 个线程，每个线程维护 4×4 共 16 个累加器：

```cuda
float a[kPerThreadM];
float b[kPerThreadN];
for (int i = 0; i < kPerThreadM; ++i) {
    a[i] = As[ty * kPerThreadM + i][k];
}
const float4 b4 =
    *reinterpret_cast<const float4*>(&Bs[k][tx * kPerThreadN]);
b[0] = b4.x;
b[1] = b4.y;
b[2] = b4.z;
b[3] = b4.w;
for (int i = 0; i < kPerThreadM; ++i) {
    for (int j = 0; j < kPerThreadN; ++j) {
        acc[i][j] += a[i] * b[j];
    }
}
```

每个 A 值在寄存器里复用 4 次，每个 B 值也复用 4 次，16 条 FMA 只需要 4+4 次 shared load；B 用 float4（LDS.128）宽指令加载，进一步减少访存指令数。

### 3.3 KJT

warp-per-row 让每个 warp 独立处理一行，通过 grid-stride 方式跨行循环，行内用 shuffle 归约：

```cuda
const int lane = threadIdx.x & 31;
const int warp_in_grid = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
const int warps_per_grid = (gridDim.x * blockDim.x) / 32;
for (int row = warp_in_grid; row < rows; row += warps_per_grid) {
    const int begin = offsets[row];
    const int end = offsets[row + 1];
    float acc = 0.0f;
    for (int i = begin + lane; i < end; i += 32) {
        acc += values[i];
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        out[row] = acc;
    }
}
```

对比之下，block-per-row 用 256 个线程处理一行，行内元素按 `threadIdx.x` 跨步分配，最后经过 shared memory 归约树汇总。行长很短时，block-per-row 的大部分线程无效，还要付出同步和归约开销；warp-per-row 的 32 个线程粒度更细，短行下利用率更高。

### 3.4 BF16 GEMM

BF16 版本沿用 `register_tiled` 的分块和线程映射，shared memory 中存 `__nv_bfloat16`，在计算前转成 FP32：

```cuda
float a[kPerThreadM];
float b[kPerThreadN];
for (int i = 0; i < kPerThreadM; ++i) {
    a[i] = __bfloat162float(As[ty * kPerThreadM + i][k]);
}
const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(
    &Bs[k][tx * kPerThreadN]);
const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(
    &Bs[k][tx * kPerThreadN + 2]);
const float2 f01 = __bfloat1622float2(b01);
const float2 f23 = __bfloat1622float2(b23);
b[0] = f01.x;
b[1] = f01.y;
b[2] = f23.x;
b[3] = f23.y;
for (int i = 0; i < kPerThreadM; ++i) {
    for (int j = 0; j < kPerThreadN; ++j) {
        acc[i][j] += a[i] * b[j];
    }
}
```

B 按 `__nv_bfloat162` 成对加载，再经 `__bfloat1622float2` 一次转换两个元素；累加器 `acc` 始终为 FP32，最后写入的 C 也是 FP32。

## 4 实验数据与对比分析

### 4.1 Reduction

#### reduction naive

bench：1.805 ms，35.5 GB/s（31.7% 理论带宽）。

![Instruction Statistics](report/images/reduction_naive_instruction_stats.png)
![Speed Of Light](report/images/reduction_naive_speed_of_light.png)
![Compute Workload Analysis](report/images/reduction_naive_compute_workload.png)
![Warp Stall](report/images/reduction_naive_warp_stall.png)

- Compute 75.0%、DRAM 32.7%，是指令受限不是带宽受限
- 指令 1.448 亿条（每元素约 290 条，FP32 加法只占 2.8%），都花在 `tid % (2*s)`、分支、8 层 shared 归约树和 `__syncthreads` 上
- stall 是 wait 3.50、not_selected 2.22、barrier 2.21，long_scoreboard 只有 1.54，不在等显存

#### reduction indexed

bench：1.192 ms，53.7 GB/s（1.51×）。

![Instruction Statistics](report/images/reduction_indexed_instruction_stats.png)
![Speed Of Light](report/images/reduction_indexed_speed_of_light.png)
![Compute Workload Analysis](report/images/reduction_indexed_compute_workload.png)
![Warp Stall](report/images/reduction_indexed_warp_stall.png)

- 把 `tid % (2*s) == 0` 换成 `index = 2*s*tid`，去掉取模和 warp 分歧
- 指令 1.448 亿 → 6031 万，Duration 1.77 → 1.16 ms，math_pipe_throttle 1.33 → 0.23
- 瓶颈转到 LSU：LSU 86.3%、L1/TEX 86.0%，DRAM 只有 50%
- barrier 2.21 → 6.14、short_scoreboard 2.06 → 3.53、mio_throttle 0.53 → 3.04，`indexed.cu:23` 的 LDS/STS 还在，跨步访问还有 bank conflict

#### reduction sequential

bench：1.150 ms，55.7 GB/s（1.57×）。

![Instruction Statistics](report/images/reduction_sequential_instruction_stats.png)
![Speed Of Light](report/images/reduction_sequential_speed_of_light.png)
![Compute Workload Analysis](report/images/reduction_sequential_compute_workload.png)
![Warp Stall](report/images/reduction_sequential_warp_stall.png)

- 归约树改成顺序寻址（`tid < stride` 时 `sdata[tid] += sdata[tid + stride]`），消除 indexed 的 bank conflict
- 指令 6031 万 → 5181 万，耗时 1.16 → 1.11 ms，只快 4%
- LSU 89.6%、L1/TEX 89.7%、DRAM 51.9%，barrier 6.14 → 7.02，瓶颈还是 shared memory 归约树本身

#### reduction multi

bench：0.608 ms，105.2 GB/s（2.97×）。

![Instruction Statistics](report/images/reduction_multi_instruction_stats.png)
![Speed Of Light](report/images/reduction_multi_speed_of_light.png)
![Compute Workload Analysis](report/images/reduction_multi_compute_workload.png)
![Warp Stall](report/images/reduction_multi_warp_stall.png)

- 每线程处理 4 个元素，block 数降到 1/4（62500 → 15625），摊薄归约树开销
- 指令 5181 万 → 1620 万，耗时 1.11 ms → 595 µs
- DRAM 96.94%（108.4 GB/s），Compute 46.7%，瓶颈回到显存带宽，long_scoreboard 4.45 → 34.85（占 stall 76.5%）

#### reduction shuffle

bench：0.608 ms，105.3 GB/s（2.97×）。

![Instruction Statistics](report/images/reduction_shuffle_instruction_stats.png)
![Speed Of Light](report/images/reduction_shuffle_speed_of_light.png)
![Compute Workload Analysis](report/images/reduction_shuffle_compute_workload.png)
![Warp Stall](report/images/reduction_shuffle_warp_stall.png)

- warp shuffle 替代 shared memory 归约树，去掉 `__syncthreads` 和 LDS/STS
- barrier 3.35 → 1.40，指令 1620 万 → 1342 万
- 耗时 594.7 µs、DRAM 97.05%（108.5 GB/s）与 multi 相同，SOL 里只有 Compute 46.7% → 20.8%、L1/TEX 47.0% → 18.5% 在变；long_scoreboard 34.85 → 45.19，已经打满带宽

#### reduction vectorized

bench：0.602 ms，106.3 GB/s（3.00×）。

![Instruction Statistics](report/images/reduction_vectorized_instruction_stats.png)
![Speed Of Light](report/images/reduction_vectorized_speed_of_light.png)
![Compute Workload Analysis](report/images/reduction_vectorized_compute_workload.png)
![Warp Stall](report/images/reduction_vectorized_warp_stall.png)

- float4 向量化加载 + grid-stride loop，grid 上限 4096，每线程每轮读 4 个 float
- 指令 1342 万 → 590 万
- 耗时 591.7 µs、DRAM 97.23%（108.7 GB/s）与 shuffle 相同，SOL 里只有 Compute 20.8% → 9.19%、L1/TEX 18.5% → 12.48% 在变；long_scoreboard 105.69，纯粹卡在显存带宽

#### reduction cub（对照）

bench：0.600 ms，106.7 GB/s（3.01×）。

![Instruction Statistics](report/images/reduction_cub_instruction_stats.png)
![Compute Workload Analysis](report/images/reduction_cub_compute_workload.png)
![Warp Stall](report/images/reduction_cub_warp_stall.png)

- CUB DeviceReduce::Sum 对照
- 指令只有 146 万，Compute 2.30%
- SOL 与 vectorized 相同（DRAM 97.43% / 108.9 GB/s、Duration 592.2 µs、L1/TEX 12.52%），只有 Compute 9.19% → 2.30%，不再重复贴图
- long_scoreboard 432.98，同样卡在显存带宽，和手写版本一个水平

#### 小结

- naive 1.81 ms → multi 0.608 ms（2.97×），之后 shuffle / vectorized / cub 基本不变
- 瓶颈从指令发射（Compute 75%、DRAM 33%）转到显存带宽（DRAM 97%）
- CUB 同样停在 97% DRAM，0.6 ms / ~106 GB/s 已是这块卡（理论 112 GB/s）的上限

#### 基准数据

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

![Reduction 带宽](results/reduction.svg)

### 4.2 GEMM

#### gemm naive

bench：4.358 ms，492.8 GFLOP/s（7.1% FP32 峰值）。

![Speed Of Light](report/images/gemm_naive_speed_of_light.png)
![Compute Workload Analysis](report/images/gemm_naive_compute_workload.png)

- 每个 FMA 要读 A、B 各一个 float，算术强度只有 0.25 FLOP/B
- 卡在 LSU：L1/TEX 98.18%、LSU 管线 98.0%，`naive.cu:21` 的 LDG.E 有 6711 万条
- DRAM 只有 50.3%，FMA 管线 27.2%，是每条 FMA 配两次全局 load，load 指令吞吐先被打满

#### gemm tiled

bench：4.084 ms，525.8 GFLOP/s（7.5%，1.07×）。

![Speed Of Light](report/images/gemm_tiled_speed_of_light.png)
![Compute Workload Analysis](report/images/gemm_tiled_compute_workload.png)

- shared memory tiling，block 内协作把 A、B 的 tile 搬进 shared memory
- DRAM 50.3% → 30.4%，指令 1.57 亿 → 1.01 亿
- 每个 FMA 还是要读两次 shared memory，L1/TEX 79.5%、mio_throttle 20.9，瓶颈从全局 load 换成 shared load
- ncu 中耗时 5.02 → 4.39 ms，1.15×

#### gemm block_tiled

bench：3.046 ms，705.1 GFLOP/s（10.1%，1.43×）。

![Speed Of Light](report/images/gemm_block_tiled_speed_of_light.png)
![Compute Workload Analysis](report/images/gemm_block_tiled_compute_workload.png)

- 1D block tiling，一个线程算同一行/列的多个输出，把 shared load 在寄存器里复用
- DRAM 30.4% → 16.2%，指令 1.01 亿 → 9450 万
- Compute 25.6%、Memory 40.6%，ncu 标 Latency Issue，barrier 7.5、long_scoreboard 7.3、mio_throttle 6.7 分散
- ncu 中耗时 4.39 → 3.54 ms，只快了 1.40×

#### gemm register_tiled

bench：0.732 ms，2933.3 GFLOP/s（42.0%，5.95×）。

![Speed Of Light](report/images/gemm_register_tiled_speed_of_light.png)
![Compute Workload Analysis](report/images/gemm_register_tiled_compute_workload.png)

- 2D register tiling，每线程算 4×4 输出块（16 个累加器），A、B 在寄存器里各复用 4 次，Bs 用 float4（LDS.128）加载、As 标量加载
- 指令 9450 万 → 6039 万，IPC 1.00 → 2.61，Issue Slots 23.0% → 64.0%，ncu 中耗时 3.54 ms → 864 µs
- Compute 64.0%、Memory 65.5% 持平，Shared FMA Heavy 40.3%、LSU 53.6%
- stall 主要是 not_selected 3.22，算力和访存都吃上了

#### gemm cublas

bench：0.479 ms，4487.4 GFLOP/s（64.2%，9.11×）；nsys 里 kernel 0.459 ms（约 67% 峰值），与 bench 基本一致。

![Speed Of Light](report/images/gemm_cublas_speed_of_light.png)
![Compute Workload Analysis](report/images/gemm_cublas_compute_workload.png)

- cuBLAS 对照（`ampere_sgemm_128x64_nn`）
- block 128、122 个寄存器，occupancy 30.6%，但 IPC 2.84、Issue Slots 69.8%、FMA 59.1%、DRAM 62.6%，stall 只剩 not_selected 1.62
- 和 register_tiled 比（ncu）：523.7 vs 864.3 µs，指令 3980 万 vs 6039 万，差在 LSU 指令偏多、FMA 没喂满

#### 小结

- naive 4.36 ms → register_tiled 0.732 ms（5.95×，42% FP32 峰值），cuBLAS 0.479 ms（64% 峰值）
- 瓶颈从全局 load 打满 LSU → shared load 打满 LSU → Latency Issue → register_tiled 算力/访存平衡


#### 差距分析

- 差距：`register_tiled` 0.732 ms vs cuBLAS 0.479 ms；ncu 下 864 vs 524 µs，约 1.65×。
- 拆分：指令数 60.39M vs 39.80M（1.52×），IPC 2.61 vs 2.84（1.09×），1.52 × 1.09 ≈ 1.65 与耗时比一致，差距主要在指令数而不是单条指令的执行速度。
- 多出来的指令主要来自：
  - 每线程只算 4×4 输出块，寄存器级复用率低于 cuBLAS（128×64 block、122 个寄存器），每个 FMA 需要配更多 shared load；
  - 搬运阶段有逐元素边界判断和地址计算，每个 k-tile 两次 `__syncthreads()`，且没有 double buffering，搬运和计算串行。
- 进一步优化方向：减少每个 FMA 附带的指令——更大的每线程输出块、向量化并去掉搬运中的边界判断、double buffering。

#### 基准数据

- 输入：M = N = K = 1024，FP32
- 计时：3 次 warm-up，10 次迭代，取中位数

| 变体 | 中位耗时 (ms) | GFLOP/s | 占 FP32 峰值 | 相对 naive |
| --- | ---: | ---: | ---: | ---: |
| naive | 4.358 | 492.8 | 7.1% | 1.00× |
| tiled | 4.084 | 525.8 | 7.5% | 1.07× |
| block_tiled | 3.046 | 705.1 | 10.1% | 1.43× |
| register_tiled | 0.732 | 2933.3 | 42.0% | 5.95× |
| cublas | 0.479 | 4487.4 | 64.2% | 9.11× |

![GEMM 算力](results/gemm.svg)

### 4.3 BF16 GEMM

#### bf16 gemm vs FP32 gemm

bench：1024³ 0.842 ms，2551.1 GFLOP/s（36.5% FP32 峰值），相对同结构 FP32 `register_tiled` 0.86×；输出相对 FP32 参考的 Frobenius 相对误差 0.0021。

BF16：

![bf16 Speed Of Light](report/images/bf16_speed_of_light.png)
![bf16 Memory Workload Analysis](report/images/bf16_memory_workload.png)

FP32 `register_tiled`：

![register_tiled Speed Of Light](report/images/bf16_register_tiled_speed_of_light.png)
![register_tiled Memory Workload Analysis](report/images/bf16_register_tiled_memory_workload.png)

- 结构与 `gemm register_tiled` 相同（64×64 block、K-tile 16、每线程 4×4 输出），只把 A、B 换成 `__nv_bfloat16` 存储，计算前转 FP32；输出仍为 FP32
- 带宽：DRAM 读 26.263 vs 52.205 MB（0.50×），L2 流量 74.3 vs 138.7 MB，DRAM 吞吐 26.0% vs 58.6%；DRAM 写 4.425 vs 4.446 MB 不变（输出 FP32）
- 算力：Compute 67.8% vs 64.0%，仍是 FP32 FMA + 转换，另有 shared load 2-way bank conflict（潜在开销 11.2%），ncu 中 1024³ 耗时 1.063 vs 0.873 ms（0.82×），没有更快
- 误差：输入 BF16 舍入、FP32 累加，1024³ 和 256³ 的 Frobenius 相对误差均为 0.0021

#### 基准数据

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

![BF16 GEMM 算力](results/bf16.svg)

图中只对比 `bf16` 与本结构 FP32 `register_tiled`；`cublas` 为 FP32 `cublasSgemm` 对照，仅列在表中。

### 4.4 KJT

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

#### kjt block_per_row

bench：short 1.962 ms，2.4 GB/s（2.1%）；long 0.164 ms，102.4 GB/s（91.4%）；mixed 0.146 ms，60.8 GB/s（54.3%）。

- short：每 block 256 线程只处理 8 个元素，瓶颈在 LSU 和 shared memory 归约；指令 1.13 亿条，是 warp 版的 16 倍
- long：已吃满带宽，occupancy 53.21%、IPC 0.19，受显存延迟限制
- mixed：短行占比高，仍受 LSU 和归约开销限制

#### kjt warp_per_row

bench：short 0.135 ms，34.9 GB/s（31.2%）；long 0.164 ms，102.6 GB/s（91.6%）；mixed 0.108 ms，81.8 GB/s（73.0%）。

- short：指令 695 万条，每 warp 只读 8 个 float，访存请求不够密，打不满带宽
- long：occupancy 只有 17.15%（64 行只够 8 个 block），但长循环足以掩盖延迟
- mixed：接近带宽上限

#### 小结

- warp-per-row 在 short（14.5×）和 mixed（1.35×）明显更快，long 持平
- block-per-row 在短行下每 block 只有少量线程有效，同步和归约开销占主导；warp-per-row 每 warp 一行，线程利用率高
- long 两者都到达带宽上限（~100 GB/s）

#### 基准数据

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

![KJT 带宽](results/kjt.svg)

## 5 遇到的问题与解决过程

### 5.1 cuBLAS 计时混入 host 侧开销

**现象**：最初测得的 cuBLAS 耗时明显偏高，按 bench 结果换算只有约 972 GFLOP/s（13.9% FP32 峰值），甚至慢于手写的 `register_tiled`，与 cuBLAS 应有的水平不符。

**原因**：最初的 `cublas_gemm` 每次调用都在函数内部完成 `cublasCreate`、`cublasSetMathMode`、`cublasSgemm` 和 `cublasDestroy`。bench 用 CUDA event 包住整个调用，start event 记录之后、kernel 真正提交之前，GPU 需要等待 host 侧创建 handle；kernel 结束后，stop event 又要等 host 完成销毁才能记录。这段 host 侧的执行间隙被计入了 event 间隔，导致测到的是“host 初始化 + kernel 执行”的总时间，而不是 kernel 本身的时间。

**解决**：在 AI 辅助下把 handle 改为进程内只创建一次并复用，将创建和销毁移出计时区间：

```cuda
cublasHandle_t get_handle() {
    static cublasHandle_t handle = [] {
        cublasHandle_t h = nullptr;
        check_cublas(cublasCreate(&h), "cublasCreate");
        check_cublas(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH),
                     "cublasSetMathMode");
        return h;
    }();
    return handle;
}
```

修复后 bench 测得 cuBLAS 0.479 ms、4487.4 GFLOP/s（64.2% FP32 峰值），与 nsys 中该 kernel 的 0.459 ms 基本一致，也与 cuBLAS 的相对位置相符。

### 5.2 BF16 GEMM 没有带来加速

**现象**：BF16 版本与 FP32 `register_tiled` 使用相同的分块和线程映射，A、B 的读流量也确实减半（1024³ 下 DRAM 读 26.263 MB vs 52.205 MB，L2 流量 74.3 MB vs 138.7 MB），但 bench 耗时反而是 0.842 ms vs 0.728 ms（0.86×），ncu 下为 1.063 ms vs 0.873 ms（0.82×），没有加速。

**原因**：这个负载的瓶颈不在 DRAM。BF16 版本 Compute 为 67.8%（FP32 版本 64.0%），仍然受 FP32 FMA、shared memory 加载和指令吞吐限制；同时计算前多了 BF16→FP32 的转换指令，shared memory 中的 BF16 访问还存在 2-way bank conflict（ncu 估计潜在开销 11.2%）。省下来的访存时间没有成为关键路径，新增的转换和 bank conflict 反而抵消了收益。输出保持 FP32、DRAM 写流量不变，也限制了总流量的下降幅度。

**结论**：在当前 CUDA Core 标量路线下，BF16 存储的主要收益是降低访存流量，只有访存受限的 kernel 才能直接转化为加速；对于 1024³ 这种计算和 shared load 占主导的 GEMM，仅把存储换成 BF16 不足以提速。该实现的精度符合预期，1024³ 和 256³ 的 Frobenius 相对误差均为 0.0021。

## 6 结论与反思

### 6.1 主要结果

| 负载 | 基线 → 最好手写版本 | 加速比 | 最终水平 | 瓶颈迁移 |
| --- | --- | --- | --- | --- |
| Reduction | naive → vectorized | 3.00× | 106.3 GB/s，94.9% 理论带宽（CUB 95.2%） | 指令/同步 → LSU/shared → DRAM 带宽 |
| GEMM | naive → register_tiled | 5.95× | 42.0% FP32 峰值（cuBLAS 64.2%） | 全局 load → shared load → 算力/访存平衡 |
| KJT | block-per-row → warp-per-row | short 14.5×、mixed 1.35× | long 均约 102 GB/s（91% 带宽） | 短行利用率 → 接近带宽上限 |
| BF16 GEMM | FP32 register_tiled → BF16 | 0.86× | 36.5% FP32 峰值，误差 0.0021 | 仍受计算/shared load 限制，未从访存减半受益 |

### 6.2 不足与后续方向

- 实验只在一块 RTX 3050 4GB 上完成，GEMM 主测 1024³，KJT 只有三种固定行长分布，结论在其他 GPU 和规模上需要重新验证。
- GEMM 与 cuBLAS 的差距主要在指令数：后续可以增大每线程输出块、在搬运阶段使用向量化加载并去掉逐元素边界判断，以及引入 double buffering，减少每个 FMA 附带的指令。
- KJT 可以在处理前先探测行长分布，再决定采用 block-per-row 还是 warp-per-row，或按行长自适应选择映射策略，避免单一策略在长短行悬殊时退化。
