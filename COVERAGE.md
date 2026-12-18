# 功能覆盖与验证边界

2026-12-14 · 950PR 9579 · CANN 9.1.0 · 物理 2 卡。每次运行前检查 1、2 卡健康、利用率、进程与 SKU。每组预热 3 次并采样 11 次，计时使用设备流事件。每组最后一次输出回读后逐元素检查。CPU 输入准备和校验不在计时窗口内。

## 当前版本

[双流专项](CV.md) 另含 192 组，原有 237 组与之合计 429 组测试记录，4719 条正式计时，不含 repeat_v.csv。按 cores、tiles、hot、op、rounds 五元组去重为 413 个配置，重复测量仍分别保留。下方 17 场景的开发和独立数据在本轮作为回归，旧误差对应历史预测文件。

## 设备配置清单

| 入口 | 负载 | 组数 | 原始数据 |
|---|---|---:|---|
| probe.asc / cube.asc | Add、Mul、Add→Mul、MMAD、MatMul→Add，多核、重复计算、热地址和扫描 | 49 | measured.csv、cube_measured.csv |
| SWEEP | 核数与分块数扩展 | 52 | sweep_c_measured.csv、sweep_v_measured.csv |
| BLIND | 未用于原版标定的核数与块数 | 34 | blind_c_measured.csv、blind_v_measured.csv |
| extended.asc | 17 个场景 × 1、8、28 核，各 32 块 | 51 | [extended_measured.csv](extended_measured.csv) |
| CHECK_GRID | 同场景 × 4、16、24 核，各 24 块 | 51 | [check_grid_measured.csv](check_grid_measured.csv) |

上表合计 237 组，2607 条正式计时。另有一轮 28 组 AIV 复测，保存在 repeat_v.csv，不重复计入配置数。

## 17 个新增场景

| 功能 | 设备测试 | 测试范围 |
|---|---|---|
| AIV 数学 | exp、sum_broadcast、softmax | 每块 8192 个 FP32 值。归约在寄存器内累加 128 个向量，水平求和后广播。Softmax 直接对有界输入求指数，不覆盖极大值稳定性 |
| AIV 归一化 | rmsnorm、layernorm | 单行、无仿射变换，epsilon 为 1e-5 |
| 门控激活 | swiglu | SiLU(x) × gate，逐元素 |
| NoC / 访存 | contiguous、lane_major、shared_read、permuted、mixed | 双输入 Add。变化首个输入的块地址，分别为轮转、核内连续、共享同一块、确定性仿射置换和冷热交替。第二输入和输出独立。覆盖块级跨步，不覆盖块内随机 gather |
| 批量矩阵乘 | bmm64、bmm128x64x128、bmm128 | M×K×N 为 64³、128×64×128、128³。独立批次，NZ 格式 FP16 输入，FP32 输出。K 维变化，按周期表逐元素比对 |
| 非对齐 | padded61x59x63 | 主机将 61×59×63 零填充到 64³，含尾部零值检查。计时不包含填充 |
| CV 串并行 | serial、parallel | 同一批独立的 BMM128 与 Add，n 个 AIC 和 2n 个 AIV。串行同流，双流共享起始事件并在结束前汇合，两个输出均校验。此处没有跨流数据依赖，实际重叠比例未用 profiler 确认 |

首次使用标量读取归约结果的版本发生地址异常。最终采用 MicroAPI 向量归约与广播。失败采样未纳入结果。开发集和独立集均通过检查。

## 优化结果

- 扩展模型复用原有路由、仲裁和容量曲线，新增不同矩阵形状、按向量算子设置的等效计算成本、短矩阵最低服务时间与双流事件成本。双流统一按事件到达顺序调度，读接口、链路、端口和 HBM 共享，Fixpipe 与 MTE3 写回接口分离。逻辑端口映射和带宽是仿真假设。
- [开发集初版](v1/extended_uncalibrated.csv) MAPE 18.14%，[调整后](v1/pre_cv_extended_results.csv) 4.38%。初版是在本轮新场景接入后统一按一次向量操作估算的对照版本，旧仓库本身没有这些场景。开发集不是盲测。
- 固定参数后，[独立 51 组](v1/pre_cv_check_grid_results.csv) MAPE 6.12%。双流 3 组的 MAPE 为 20.18%，最大误差为 16 AIC + 32 AIV 双流，实测 57.689 µs，预测 76.314 µs，高估 32.29%。该组工作集为 120 MiB，靠近容量边界，模型对两条流共用一个驻留权重，仍需进一步分离缓存行为与调度开销。独立集与开发集来自同机同类探针。
- 每轮对相同计算、不同地址模式复用两种服务情形，按各自容量权重合成。缓存限定在单一参数配置内。原始 49 组复跑耗时 23.68 秒，原专项组和旧独立组双版本对照分别为 30.48、20.16 秒。新增两组分别约 9、7 秒。时间受本机负载影响。原始预测文件 SHA-256 保持一致，旧验证输出无变化。

## 软件和计算图覆盖

[原有 9 个模型/报告模块的覆盖报告](coverage.txt) 由 coverage.py 7.10.7 生成。当前共有 34 项 Python 测试；其中新增的 `test_layer_ops` 覆盖新增 AIV 算子、AIC 形状、`hot` 足迹、`mmad_issue_cycles` 和事件流水辅助函数，`test_cv_summary` 检查 CV 汇总与校验数据，`test_trace_cores` 检查 8 核时间戳数据，`test_complex_ops` 检查复杂算子样本、汇总和 roofline 定义，`test_fused_pipe` 检查内置融合算子的实测/仿真流水数据。`coverage.txt` 生成于 2026-12-14，尚未计入本轮新增的 `layers.py` / `layer_report.py`，因此不能把旧的 100% 数字理解为整个仓库的完整覆盖率。

2026-12-17 的新增算子、管道与误差结果见 [分层实测报告](layer_report.html)、[21 样本原始计时](layer_measured.csv)、[msprof 管道占用](layer_pipeline.csv) 和 [仿真对比](layer_results.csv)。新增测量使用卡 2（100 MHz 的卡 1 已排除）和 5 次预热 / 21 次事件采样取平均。`trace_probe.asc` 通过 `GetSystemCycle()`（校准约 1 GHz，1 tick ≈ 1 ns）记录 SYS_CNT 实测阶段时间戳；时间为 **8 核 × 4 tile**，每个过程组（read/compute/write 或 read/MTE1/MAC/write）内 core 0–7 各一行。报告第 3 节把 AIV sub/sigmoid 与 AIC `bmm128x128x64` 的实测流水与同层级仿真流水并排展示；`trace_ticks.csv`、`trace_calibration.csv` 和 `trace_compare_*.svg` 是原始时间戳与对照图。

CV 融合部分见 `cv_probe_kernel.cpp`、`cv_probe_host.cpp` 与 `build_cv.sh`：5 个 `KERNEL_TYPE_MIX_AIC_1_2` 单 kernel 算子（mm+add / mm+relu / mm+sigmoid / mm+tanh / mm+silu），AIC 先把 GEMM 写到 GM 临时区，再经 `CrossCoreSetFlag/WaitFlag` 交给两个 AIV 激活；1/8/28 blocks、4 tiles、首末 block 与 CPU LUT 参考一致。报告第 4 节给出实测和 AIC/AIV 分段模型；流水图支持滚轮缩放、拖动平移与重置。原始数据是 `cv_measured.csv` / `cv_validation.csv`，汇总为 `cv_summary.csv`。

复杂算子补充见 `complex_measure.py` / `complex_model.py` / `complex_analyze.py`：在 950PR 卡 2 上用 `torch_npu` 测量 MHA BHSD/BSHD/inference、GQA forward/decode、Attention Sink（含 128-key window）、mHC pre/post/Sinkhorn、routed MoE、split-K GEMM 和 SwiGLU MLP（多数对准参考 GTSim 的 case 形状，SwiGLU MLP 为同类补充），共 13 个配置、273 条样本。由于现有 128×128×64 单块 AIC 模型缺少跨 tile 的 A/B 复用，不能直接逐块外推大 GEMM；报告第 2.6 节给出实测中位数和基于 950PR 峰值算力/带宽的 roofline 下界（378.5 TFLOP/s、1600 GB/s、2 µs launch），并明确它不计入简单算子的 SoC MAPE。GTSim 主分支（2dc569a）没有 AscendC 实现，只有 PPU/H100 的 TileLang TIR/模拟器；950PR 侧使用 CANN 内置 AscendC 算子。复杂算子的细粒度 tile-reuse 仿真仍是后续工作。

内置融合算子流水补充：`msprof op --aic-metrics=PipeTimeline` 在卡 2 上采到 `FlashAttentionScore`（MHA BHSD）和 `MhcPost`（mHC post）的 core0 组时间线，kernel task 为 11.283 / 121.283 µs；`fused_pipe_bench.py` 复现负载，原始 trace 保存为 `fused_pipe_*_trace.json.gz`，`fused_pipe_build.py` 生成 `fused_pipe.json` 和 `fused_pipe_summary.csv`。报告第 3.4 节将实测流水与 MultiSim 对照：MHA 用单 head 的 QK→softmax→PV 阶段模型（13.523 µs，对照 core0 轨迹 13.777 µs），mHC post 用 56×35 swiglu 等效 AIV tile 代理（143.224 µs，加权模型 133.620 µs，对照 task 121.283 µs）。三种窗口（kernel task / core0 trace / 整次调用 event）在正文和表中分别列出；mHC post 代理只用于检查流量与 AIV 流水形状，现有 MultiSim 仍没有融合 kernel 的指令级调度或 AIC/AIV 跨核重叠模型。

[graphs.py](graphs.py) 用 NumPy 比较分块 Attention、FlashAttention 风格在线归一化、门控 MLP、Top-1 MoE 和带交叉注意力的 Transformer 子层与参考实现。固定种子、FP64、128 行查询和 256 行键值，另含尾块。最大绝对差低于 4.0e-15。[结果](graph_checks.csv) 中的时延是等效阶段成本相加，不含完整融合、格式转换和路由通信。这些图没有在 NPU 上执行，不计入设备误差。尚未覆盖任意计算图、真实物理 NoC 计数器、多卡互联和融合内核的逐指令执行。

## 复现

Python 3.12，基础仿真只用标准库，计算图与覆盖率检查需 NumPy 和 coverage。主套件的旧数据复现见 README。以下命令使用仓库数据，不访问设备。

```sh
& $py -m pip install numpy==2.3.5 coverage==7.10.7
python multisim.py --smoke
python multisim.py
python validate.py
python validate.py --blind
python cvbench.py
python cvbench.py --test
python extended.py
python extended.py --check
python graphs.py
python complex_analyze.py
python report.py
& $py -m coverage run --branch --source=. -m unittest
& $py -m coverage report -m --fail-under=100
```

在 CANN Linux 环境中重新采集会替换对应的 CSV。使用独立工作目录保留历史测量。采集前确保设备编号未重映射。

```sh
source /usr/local/Ascend/cann/set_env.sh
bisheng -O2 --npu-arch=dav-3510 extended.asc -o extended -lascendcl -lruntime -lstdc++ -lm
bisheng -O2 -DCHECK_GRID --npu-arch=dav-3510 extended.asc -o check_grid -lascendcl -lruntime -lstdc++ -lm
python3 collect.py extended
python3 collect.py check_grid
~/.venvs/swiglu950/bin/python complex_measure.py
msprof op --kernel-name=FlashAttentionScore --replay-mode=kernel --warm-up=0 --launch-count=1 --aic-metrics=PipeTimeline --output=/tmp/mha_pipe python fused_pipe_bench.py mha
msprof op --kernel-name=MhcPost --replay-mode=kernel --warm-up=0 --launch-count=1 --aic-metrics=PipeTimeline --output=/tmp/mhc_pipe python fused_pipe_bench.py mhc_post
python fused_pipe_build.py --attn-output=/tmp/mha_pipe --mhc-output=/tmp/mhc_pipe
```
