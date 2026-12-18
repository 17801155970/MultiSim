# MultiSim · Ascend 950PR 9579

支持 AIC 矩阵乘、AIV 向量算子和 AIC → AIV 串行执行、双流并发。Python 标准库实现确定性离散事件仿真，Ascend C 探针独立采样。入口为 [分层报告](report.html)、[逐项误差](errors.csv) 和 [原始预测](prediction.csv)。下载后用浏览器打开 HTML，保留同目录的 SVG。

![模型架构](architecture.svg)

## 架构图

更完整的五层架构、软件模块、执行时间线和验证闭环见 [架构总览](architecture.html)：

- [图 1 · 五层总览](architecture_overview.svg)（[2× PNG](architecture_overview.png)）
- [图 2 · 软件架构与数据流](architecture_software.svg)（[2× PNG](architecture_software.png)）
- [图 3 · 执行流程与时间推进（注释版）](architecture_execution.svg)（[2× PNG](architecture_execution.png)）
- [图 4 · 验证、标定与误差口径](architecture_validation.svg)（[2× PNG](architecture_validation.png)）

上方 `architecture.svg` 是原有简化块图，仍供 `report.html` 引用。

## 分层算子实测（2026-12-17）

[报告](layer_report.html) · [21 样本原始计时](layer_measured.csv) · [msprof 管道占用](layer_pipeline.csv) · [仿真对比](layer_results.csv) · [逐算子汇总](layer_summary.csv) · [实测/仿真流水 AIV](trace_compare_aiv_sub.svg) · [AIC](trace_compare_aic.svg) · [CV 融合](layer_report.html#cv) · [复杂算子样本](complex_measured.csv) · [复杂算子汇总](complex_summary.csv) · [内置融合算子流水](layer_report.html#fused-pipe)

本轮新增 14 个 AIV 算子（abs / relu / neg / log / sqrt / reciprocal / sigmoid / tanh / silu / sub / div / max / min / copy）、3 个 AIC 形状（128×128×64、64×128×128、128×256×64）、5 个 AIC+AIV CV 融合算子（mm+add / mm+relu / mm+sigmoid / mm+tanh / mm+silu），以及 13 个参考 GTSim 类型的复杂算子（MHA BHSD/BSHD/inference、GQA forward/decode、Attention Sink、mHC pre/post/Sinkhorn、routed MoE、split-K GEMM、SwiGLU MLP）。简单算子每个配置预热 5 次、记录 21 次取平均；复杂算子 10 次预热、21 次采样取中位数。共 118 个配置、2478 条正式样本。新 AIV/AIC SoC 配置 MAPE 6.59%，其中 AIV 5.97%、AIC 新形状 9.26%；CV 单块模型 MAPE 3.73%。卡 1 在 100 MHz 下结果慢约 16 倍，本轮固定用卡 2（`collect.py --device 2`），并用原 `extended` 基线交叉核对。

`layer_pipeline.csv` 是 CANN `msprof --aic-metrics=PipeUtilization` 的 1 核结果；`layer_report.html` 用实测管道占比、SYS_CNT 时间戳实测阶段流水和模型事件流水展示同一层级。`trace_probe.asc` 用 `GetSystemCycle()` 记录 AIV 的读/计算/写和 AIC 的 MTE2/MTE1/MAC/Fixpipe 阶段；时间线现在同时启动 **8 个核**，每个过程组内 core 0–7 各一行（每行 4 个 tile），校准约 1 GHz（1 tick ≈ 1 ns），阶段间以 `PipeBarrier` 同步，因此实测时间线是串行化阶段时间线。`layer_report.html` 同时给出同算子的仿真流水和 `trace_compare_*.svg` 对照图；流水图的 Canvas 时间轴支持滚轮缩放、拖动平移、双击/按钮重置。

CV 融合部分新增 `cv_probe_kernel.cpp` / `cv_probe_host.cpp` / `build_cv.sh`：`KERNEL_TYPE_MIX_AIC_1_2` 单 kernel 中 AIC 做 128×128×64 GEMM，写 GM 临时区后通过 `CrossCoreSetFlag/WaitFlag` 交给两个 AIV，按行做 Add/ReLU/Sigmoid/Tanh/SiLU。blocks=1/8/28，tiles=4；1/8/28 blocks 首末 block 与 CPU LUT 参考一致。CV 段为块内顺序 AIC→AIV，尚未做逐 tile 跨核流水重叠。原始样本和汇总见 `cv_measured.csv` / `cv_summary.csv`。

复杂算子部分新增 `complex_measure.py`：在卡 2 上用 `torch_npu` 调用 CANN 的 `npu_fusion_attention`（MHA/GQA/Attention Sink）、`npu_mhc_pre` / `npu_mhc_post` / `npu_mhc_sinkhorn`、`npu_grouped_matmul`（routed MoE）以及 `torch.matmul` 的 4-way split-K 和 SwiGLU MLP 链，输出 `complex_measured.csv`（13×21 条样本）和 `complex_summary.csv`。表中给出实测中位数与 950PR 的 roofline 下界（378.5 TFLOP/s、1600 GB/s、2 µs launch）；复杂算子不计入第 5 节的简单算子 SoC MAPE。当前 128×128×64 单块模型缺少跨 tile 的 A/B 复用，直接外推会把大 GEMM 高估 4–9 倍，报告第 2.6 节说明了该边界。GTSim 主分支（2dc569a）经检索没有 AscendC 实现，只提供 PPU/H100 的 TileLang TIR 和模拟器；950PR 侧使用的是 CANN 内置 AscendC 算子，不是 GTSim 源码。

内置融合算子流水补充：在卡 2 上用 `msprof op --aic-metrics=PipeTimeline` 单 kernel replay 采集了 `FlashAttentionScore`（MHA BHSD）和 `MhcPost`（mHC post）的 core0 组时间线，kernel task 分别为 11.283 / 121.283 µs。`fused_pipe_bench.py` 是可复现的负载入口；`fused_pipe_*_trace.json.gz` 是原始 trace，`fused_pipe_build.py` 把 trace 归一化为 `fused_pipe.json` / `fused_pipe_summary.csv`。报告第 3.4 节给出实测与仿真流水：MHA 用 MultiSim 单 head 的 QK→softmax→PV 阶段模型（13.523 µs，对照 core0 轨迹 13.777 µs），mHC post 因暂无专用融合模型，使用 56×35 swiglu 等效 AIV tile 代理（143.224 µs，加权模型 133.620 µs，对照 kernel task 121.283 µs）。这里明确区分 kernel task、core0 trace 跨度和 2.6 的整次调用 event 三个窗口；仿真不是融合 kernel 的逐指令模型。

新增算子的 `vector_cost` 已写入 `pr9579.json`；`Stream` / `predict` 支持 `hot`，并预留 `mmad_issue_cycles` 参数（默认 0，本轮不改已验证基线）。详见报告第 6 节误差来源与第 7 节优化内容。

回归验证：重跑原有 `validate`、`validate --blind`、`extended --check`、`cvbench --test` 和 `report`，输出数值与提交版本一致（仅 CSV 行尾差异）；新增扩展没有改变原有 49 / 52 / 34 / 51 / 51 / 192 路径。

复现：

```sh
bisheng -O2 --npu-arch=dav-3510 layer_probe.asc -o layer -lascendcl -lruntime -lstdc++ -lm
python3 collect.py layer --device 2
bisheng -O2 --npu-arch=dav-3510 trace_probe.asc -o trace_probe -lascendcl -lruntime -lstdc++ -lm
./trace_probe 2
bash build_cv.sh
./cv_probe 2
python layers.py
python cv_analyze.py
~/.venvs/swiglu950/bin/python complex_measure.py
python complex_analyze.py
msprof op --kernel-name=FlashAttentionScore --replay-mode=kernel --warm-up=0 --launch-count=1 --aic-metrics=PipeTimeline --output=/tmp/mha_pipe python fused_pipe_bench.py mha
msprof op --kernel-name=MhcPost --replay-mode=kernel --warm-up=0 --launch-count=1 --aic-metrics=PipeTimeline --output=/tmp/mhc_pipe python fused_pipe_bench.py mhc_post
python fused_pipe_build.py --attn-output=/tmp/mha_pipe --mhc-output=/tmp/mhc_pipe
python layer_report.py
```

## 最新双流专项

[测试设计、参数、误差和复现命令](CV.md) · [独立验证](cv_test_summary.csv) · [逐组结果](cv_test_results.csv)

新增 192 组设备测试，开发和验证各 96 组。在 24 个独立核数与块数组合上，双流 MAPE 从 15.94% 降至 5.15%，串行从 6.54% 降至 3.24%，加速比从 9.28% 降至 4.58%。34 项 Python 测试通过。当前 17 场景的两套历史结果已用新参数回归，MAPE 为 4.10% 和 4.94%。下方记录为此前版本的评估。

## 上一版设备测试和功能覆盖

[完整覆盖清单和复现命令](COVERAGE.md) · [开发集](extended_results.csv) · [新增独立验证](check_grid_results.csv) · [CPU 计算图检查](graph_checks.csv)

上一版新增 102 组实测，当时 51 组独立验证整体 MAPE 为 6.12%，双流子集为 20.18%。下文的 49/52/34 组是此前版本的专项数据，单独保留以便回归。

## 950PR 9579 分层误差优化 · 2026-12-14

CANN 9.1.0，物理 2 卡。原始 49 组及扩展 52 组用于开发。固定参数后评估另外 34 组，AIC 用 48 块、AIV 用 96 块，并改变并发核数。所有 34 组的核数与分块数组合都未用于调参。每组先预热 3 次，记录 11 次设备事件中位数，每组最后一次输出检查通过。该验证只覆盖同设备同类算子，不能外推到其他芯片或任意计算图。

### 独立验证

[汇总](blind_validation.csv) · [各差分及总耗时](blind_deltas.csv) · [每组预测](blind_predictions.csv) · [AIC 原始样本](blind_c_measured.csv) · [AIV 原始样本](blind_v_measured.csv)

| 指标 | 差分对数 | MAE 旧 → 新 (µs) | MAPE 旧 → 新 | WAPE 旧 → 新 |
|---|---:|---:|---:|---:|
| AIC 热地址并发增量 | 6 | 2.46 → 0.95 | 98.23% → 35.31% | 98.19% → 38.06% |
| AIV 热地址并发增量 | 9 | 8.90 → 1.73 | 80.04% → 15.15% | 77.91% → 15.18% |
| AIC 扫描减复用 | 7 | 6.24 → 3.29 | 86.49% → 45.50% | 56.34% → 29.73% |
| AIV 扫描减复用 | 10 | 12.09 → 6.58 | 46.06% → 29.56% | 12.66% → 6.89% |

两版使用同一组实测中位数和同一定义。MAE 取绝对误差均值，WAPE 等于绝对误差之和除以实测绝对值之和。两项均保留非正差值。MAPE 只统计正差值，接近零的实测仍可能将其放大。存储指标报告所有工作集，另列 ≥128 MiB 子集，与旧报告的核数筛选口径不同。NoC 代理仍混有调度、同步、缓存和尾部等待，未取得物理 NoC 计数器。

- 22 AIC（132 MiB）扫描差分实测 21.87 µs，预测 30.80 µs。26 AIC（156 MiB）实测 37.54 µs，预测 47.09 µs，该点比旧版 43.59 µs 更差。容量附近仍需独立测量读写分配。
- 24 AIV 并发差实测 15.90 µs，预测 9.09 µs。第一轮扩展测试的 52 AIV × 128 块复用中位数为 242.24 µs，整轮复测为 144.24 µs。原样本完整保留，复测见 repeat_v.csv，未替换主结果。空闲检查无法排除后续干扰，波动原因未确认。
- 原 49 组的 AIC/AIV 并发代理 MAPE 分别为 2.45% / 3.24%，存储差分为 0.92% / 0.26%。这些是校准集结果。AIC → AIV 端到端 MAPE 从 8.92% 变为 8.13%，AIV 双算子从 7.11% 变为 1.53%。新验证集只测单算子。

### 模型变化

1. 保留原 XY 链路、端口和组仲裁。加入核函数完成尾延迟，按核数饱和项、向量侧固定启动项和随核数增加的每块增量建模。该项作用于完成时刻与下游依赖，不改路由，不产生额外字节。其参数是差分残差拟合，不能解读成硬件单跳时间。
2. 对同一负载分别仿真全驻留和流式两种服务情况。按 w = 1 / (1 + (中心系数 × L2 容量 / 工作集)^指数) 插值得到期望时延与带宽统计。AIC 系数 1.03、指数 6，AIV 系数 0.94、指数 4。w 表示流式情形权重，不能当作计数器未命中率。模型未模拟逐缓存行替换。
3. 流式路径计入未被排队掩盖的等待，AIV 根据每轮请求字节数与 HBM 吞吐估算重叠比例。AIC 单独配置 DMA 和 L1→L0 有效带宽。completion_ns 和 exposed_ns 为关键路径附加时间，已包含在 us 内。

### 复现与版本

旧版 [c8a5a87](https://github.com/17801155970/MultiSim/tree/c8a5a87) 的配置、预测和误差保存在 v1/。旧配置禁用所有新增时延并使用二值容量阈值。pilot/ 保存首次扩展试验的配置及结果。扩展测试发现短序列向量启动成本不能完全按块数缩放，随后加入固定项并调整容量曲线。独立集未参与上述修改。

### AIC 工作负载

每个 AIC 运行 64 块独立的 128×128×128 MatMul，1/8/16/28 核各测复用和扫描模式。每块从 GM 读取两份 NZ 格式 FP16 矩阵到 L1，经 LoadData 进入 L0A/B，B 加载时转置。MMAD 采用 FP32 累加，Fixpipe 从 L0C 写回行主序 FP32。模型按 512 个分形加 25 周期启动估算，另计屏障与 L1→L0 的 800 GB/s 有效吞吐假设。单核热地址再测 17 次重复 MMAD，以 16×64 作差分除数。每个核函数有 4×32 KiB/块外存逻辑流量。

mm_add 在同一流上启动相同数量的 AIV，读取一次 C，执行 C+C 后写出 D。两阶段共用 Fabric 和时间轴，未模拟两类核同时执行。矩阵输入按行和列构造 1/2 两值模式，逐元素比对解析结果，可检查行列布局及交接，无法排除 K 维重排错误。当前覆盖固定尺寸，不能外推任意形状的通用 GEMM。

### 更早的 v1 建模记录

- [原始模型 d3164e9](https://github.com/17801155970/MultiSim/tree/d3164e9) 的 AIV 预测、配置与回算误差见 baseline/。早期模型把组带宽直接用于每路并限制端口，单算子 MAPE 达 90.32%。基于同批 Add 实测调整发射节奏和共享仲裁，分离单路与组上限，采用 2.28 周期的等效向量成本。链路 2500、端口 4000 GB/s 是聚合模型调参值，不能当作芯片规格。
- baseline/before_capacity.csv 记录容量边界变更前结果。16 AIC 扫描占 128 MiB，原先预测全命中，实测比复用慢 35.76 µs。改为达到容量即按未命中计算，预测差为 49.05 µs。后续应按复用距离和写分配建模。
- 此次用实测调过参数和容量边界，未做独立盲测。AIV 核差分尤其接近标定值。需要用独立形状、地址映射和硬件计数器验证泛化能力。

## 快速复现

在仓库根目录使用 Python 3.10+。离线仿真无需 CANN 或 NPU。

```sh
& $py -m unittest -v
python multisim.py --config pr9579.json --output prediction.csv
python validate.py
python validate.py --blind
python report.py
```

49 个用例本地复跑耗时 23.68 秒，预测文件与优化前 SHA-256 一致。仿真时间受分片和用例数影响。纯向量单算子触发 3 × 分块数 × 核数 × (32768 / burst) 次分片服务，chain 翻倍。修改配置做对照时保留原始 prediction.csv，使用 --output 指定独立结果。

## 模型如何工作

1. SoC 按设备流发射，初始所有参与核 同步就绪。事件堆按时间、入队次序仲裁。在纯向量场景下每核每块读两份 8192 元素的 FP32 向量，执行 Add 或 Mul 后写一份。显式屏障限制相邻阶段重叠，UB 使用 96 KiB。核时延按向量宽度、每次重复周期和频率计算，当前 Add 与 Mul 使用相同吞吐假设。
2. 每两路 AIV 共用读写接口。分片按核号、块号、分片序号轮转到逻辑端口，读从端口路由至核组，写反向，均先 X 后 Y。每个分片在组接口、有向边、端口和必要的 HBM 分区全部可用时发射。各资源按字节数除以带宽单独释放，最大服务时间加跳数延迟决定返回时刻。下一分片可在传播期间发射。这是整路径预留近似，未建模逐跳缓冲、虚通道和真实地址哈希。
3. 稳态工作集按输入输出不同缓冲区总量判定。地址复用只计首块，扫描计全部块。两种服务情形按工作集和 L2 容量加权，八个逻辑端口共用一个 HBM 服务队列。chain 的四个缓冲区共同判定，未模拟中间结果部分驻留、写回策略或其他进程占用。每次传输只收一次服务费用。
4. 每个核等待最后返回分片后再推进，最慢核决定核函数完成时间。chain 在同一流串行调用 Add 和 Mul，计算 (a+b)×b。各 wait_ns 是所有请求的累计排队时间，按最后释放的瓶颈归因，不能直接相加作为墙钟时间。byte_hops 是逻辑字节跳数。

## 参数证据与可替换部分

| 来源 | 使用范围 |
|---|---|
| 950PR 板卡查询及 CANN 9.1.0 的 x86_64-linux/data/platform_config/Ascend950PR_9579.ini | 28 Cube、56 Vector、1650 MHz 标称频率、UB 253952 B |
| [TileSim](https://github.com/tilesim/tilesim) 本地 046295d 的 core/config/arc_config/950PR_9579 | 128 MiB L2、256 B 向量宽度、1600 GB/s 共享上限、原组读写 165/211 GB/s 作为 AIV 单路速率起点。AIC 读 165，写回命中 118、未命中 53 GB/s。cube_950PR_9579.yaml 提供 FP16 的 16³ 分形和 25 周期启动值 |
| [wse-sim](https://github.com/17801155970/wse-sim/tree/wse-sim_noHBM_vs_950DT) 734f11f 的 fixed_ep64/mesh.py | 借鉴确定性 XY 路由，网格尺寸独立设置 |
| [VfSimulator](https://github.com/17801155970/VfSimulator/tree/wch/VfSimulator-refactor) a92f21f | 参考核内时序边界。当前自行实现向量重复和屏障成本，未链接外部模拟器 |

pr9579.json 中的网格、端口、链路、跳延迟、发射、DMA、分片、屏障和重复周期均为待标定假设。未确认芯片物理拓扑。目前双流仅覆盖独立 BMM 和 Add，暂不支持核内融合混合流水、任意计算图、多卡互联和指令级执行。可单独修改 link_GBs、hbm_GBs、l2_mib 做敏感性分析。

## 设备采样

在 Linux CANN 9.1 环境执行，设备编号使用物理编号，勿设置重映射。collect.py 检查 1、2 卡的型号、健康、利用率与进程，仅对反复核验空闲的首张 9579 运行一次。查询失败或没有空闲卡时退出。检查不提供排他锁。

```sh
source /usr/local/Ascend/cann/set_env.sh
bisheng -O2 --npu-arch=dav-3510 probe.asc -o probe -lascendcl -lruntime -lstdc++
bisheng -O2 --npu-arch=dav-3510 cube.asc -o cube -lascendcl -lruntime -lstdc++
python3 collect.py
python3 collect.py cube
# 重采会替换对应 CSV，建议在独立副本执行。
for kind in sweep blind; do
  bisheng -O2 -D${kind^^} --npu-arch=dav-3510 cube.asc -o ${kind}_c -lascendcl -lruntime -lstdc++
  bisheng -O2 -D${kind^^} --npu-arch=dav-3510 probe.asc -o ${kind}_v -lascendcl -lruntime -lstdc++
  python3 collect.py ${kind}_c
  python3 collect.py ${kind}_v
done
python3 validate.py
python3 validate.py --blind
python3 report.py
```

AIV 探针预分配四个 224 MiB 缓冲区，按 1/8/28/56 核、128 块测试。每组预热 3 次，11 次 ACL 事件计时，每组最后一次校验全部有效输出。地址复用会反复覆盖同一块。计时覆盖设备流，不含主机初始化、数据准备和回读。仅在程序成功后分别生成 measured.csv 和 cube_measured.csv。离线复算可将其放入仓库根目录。缺失、重复、非正或非有限样本会被拒绝。无实测时误差留空。

| 层级 | 计算口径 | 解释限制 |
|---|---|---|
| 核 | 单核热地址 Add 的 17 或 65 轮减 1 轮，除以额外轮数与 128 | 包含循环和屏障开销 |
| NoC 代理 | 热地址多核 Add 减单核 Add | 包含 L2、组接口、调度，无法隔离物理链路 |
| 存储代理 | 28/56 核顺序扫描减热地址 Add | 工作集变化伴随地址映射变化 |
| SoC | 独立 Add、Mul 事件时间 | 含设备发射和尾部等待 |
| 端到端 | 同流两算子整体事件窗口 | 不代表整网推理 |

每组先取中位数再差分。逐项有符号误差为 100 × (仿真 − 实测) / 实测，分层 MAPE 取有效百分比误差绝对值的算术平均。非正差分不计百分比，小差分可能放大噪声。保留原始样本便于复核。后续标定需要独立留出用例。
