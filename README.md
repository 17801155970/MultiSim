# MultiSim · Ascend 950PR 9579

首版面向 AIV 向量算子。Python 标准库实现确定性离散事件仿真，Ascend C 探针独立采样。入口为 [分层报告](report.html)、[逐项误差](errors.csv) 和 [原始预测](prediction.csv)。下载后用浏览器打开 HTML，保留同目录的 SVG。

![模型架构](architecture.svg)

## 快速复现

在仓库根目录使用 Python 3.10+。离线仿真无需 CANN 或 NPU。

```sh
& $py -m unittest -v
python multisim.py --config pr9579.json --output prediction.csv
python report.py
```

32 个用例的本机单次运行记录为 22.07 秒。仿真时间受分片和用例数影响。每个算子触发 3 × 分块数 × 核数 × (32768 / burst) 次分片服务，chain 翻倍。修改配置做对照时保留原始 prediction.csv，使用 --output 指定独立结果。

## 模型如何工作

1. SoC 按设备流发射，初始所有 AIV 同步就绪。事件堆按时间、入队次序仲裁。每核每块读两份 8192 元素的 FP32 向量，执行 Add 或 Mul 后写一份。显式屏障限制相邻阶段重叠，UB 使用 96 KiB。核时延按向量宽度、每次重复周期和频率计算，当前 Add 与 Mul 使用相同吞吐假设。
2. 每两路 AIV 共用读写接口。分片按核号、块号、分片序号轮转到逻辑端口，读从端口路由至核组，写反向，均先 X 后 Y。每个分片在组接口、有向边、端口和必要的 HBM 分区全部可用时发射。各资源按字节数除以带宽单独释放，最大服务时间加跳数延迟决定返回时刻。下一分片可在传播期间发射。这是整路径预留近似，未建模逐跳缓冲、虚通道和真实地址哈希。
3. 稳态工作集按输入输出不同缓冲区总量判定。地址复用只计首块，扫描计全部块。工作集超过 L2 时全按未命中计，八个等带宽分区共享总预算。chain 的四个缓冲区共同判定，未模拟中间结果部分驻留、写回策略或其他进程占用。每次传输只收一次服务费用。
4. 每个核等待最后返回分片后再推进，最慢核决定核函数完成时间。chain 在同一流串行调用 Add 和 Mul，计算 (a+b)×b。各 wait_ns 是所有请求的累计排队时间，按最后释放的瓶颈归因，不能直接相加作为墙钟时间。byte_hops 是逻辑字节跳数。

## 参数证据与可替换部分

| 来源 | 使用范围 |
|---|---|
| 950PR 板卡查询及 CANN 9.1.0 的 x86_64-linux/data/platform_config/Ascend950PR_9579.ini | 28 Cube、56 Vector、1650 MHz 标称频率、UB 253952 B |
| [TileSim](https://github.com/tilesim/tilesim) 本地 046295d 的 core/config/arc_config/950PR_9579 | 128 MiB L2、256 B 向量宽度、1600 GB/s 共享上限、组读写 165/211 GB/s 作为起始模型值。将组速率也应用于热路径属于近似 |
| [wse-sim](https://github.com/17801155970/wse-sim/tree/wse-sim_noHBM_vs_950DT) 734f11f 的 fixed_ep64/mesh.py | 借鉴确定性 XY 路由，网格尺寸独立设置 |
| [VfSimulator](https://github.com/17801155970/VfSimulator/tree/wch/VfSimulator-refactor) a92f21f | 参考核内时序边界。当前自行实现向量重复和屏障成本，未链接外部模拟器 |

pr9579.json 中的网格、端口、链路、跳延迟、发射、DMA、分片、屏障和重复周期均为待标定假设。未确认芯片物理拓扑。暂不支持 Cube、任意计算图、多卡互联和指令级执行。可单独修改 link_GBs、hbm_GBs、l2_mib 做敏感性分析。

## 设备采样

在 Linux CANN 9.1 环境执行，设备编号使用物理编号，勿设置重映射。collect.py 检查 1、2 卡的型号、健康、利用率与进程，仅对反复核验空闲的首张 9579 运行一次。查询失败或没有空闲卡时退出。检查不提供排他锁。

```sh
source /usr/local/Ascend/cann/set_env.sh
bisheng -O2 --npu-arch=dav-3510 probe.asc -o probe -lascendcl -lruntime -lstdc++
python3 collect.py
python3 report.py
```

探针预分配四个 224 MiB 缓冲区，按 1/8/28/56 核、128 块测试。每组预热 3 次，11 次 ACL 事件计时，每组最后一次校验全部有效输出。地址复用会反复覆盖同一块。计时覆盖设备流，不含主机初始化、数据准备和回读。仅在程序成功后生成 measured.csv。离线复算可将其放入仓库根目录。缺失、重复、非正或非有限样本会被拒绝。无实测时误差留空。

| 层级 | 计算口径 | 解释限制 |
|---|---|---|
| 核 | 单核热地址 Add 的 17 或 65 轮减 1 轮，除以额外轮数与 128 | 包含循环和屏障开销 |
| NoC 代理 | 热地址多核 Add 减单核 Add | 包含 L2、组接口、调度，无法隔离物理链路 |
| 存储代理 | 28/56 核顺序扫描减热地址 Add | 工作集变化伴随地址映射变化 |
| SoC | 独立 Add、Mul 事件时间 | 含设备发射和尾部等待 |
| 端到端 | 同流两算子整体事件窗口 | 不代表整网推理 |

每组先取中位数再差分。逐项有符号误差为 100 × (仿真 − 实测) / 实测，分层 MAPE 取有效百分比误差绝对值的算术平均。非正差分不计百分比，小差分可能放大噪声。保留原始样本便于复核。后续标定需要独立留出用例。
