# UBPipe-RPi

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Raspberry%20Pi%20%7C%20Embedded%20Linux-blue)](#)
[![Runtime](https://img.shields.io/badge/runtime-ONNX%20Runtime-green)](#)

**GitHub:** `git@github.com:YuanShuainan/UBPipe-RPi.git`

**面向嵌入式 Linux 双节点的 Profile-Guided ONNX 流水线推理实验项目**

UBPipe-RPi 将一个 12 层 DeTransformer/DeBert 预训练模型沿编码器深度切分到两台 Raspberry Pi 4 上，并通过多微批次异步流水线，让 Node0 的 Stage0 计算与 Node1 的 Stage1 计算重叠。项目同时提供真实硬件 profiling、内存约束调度、候选切分点在线复选和 `max_inflight` 自动调优。

> 本项目实现的是**分布式推理**，不是分布式训练。ONNX 模型在树莓派端只执行前向计算，不包含反向传播和优化器状态。

## 1. 项目背景

在嵌入式 Linux 场景中，单个低成本边缘节点通常受到 CPU 性能、RAM 容量、功耗和散热限制。单纯把完整模型放在一台设备上，可能出现延迟高、内存压力大或无法部署的问题。将模型垂直切分到多台设备，可以把一个前向图拆成多个连续阶段：

```text
输入 ──> Node0: Embedding + Encoder[0:s]
                    │ hidden states
                    ▼
         Node1: Encoder[s:12] + MLM/NSP Head ──> 输出
```

如果每个请求都采用“计算、发送、等待、返回”的串行方式，两台设备仍然轮流空闲，吞吐量通常不会提升。UBPipe-RPi 使用多个在途微批次，把计算和通信组织成流水线：

```text
时间 ──────────────────────────────────────────────>
Node0: MB0-Stage0 | MB1-Stage0 | MB2-Stage0 | ...
Node1:              MB0-Stage1 | MB1-Stage1 | ...
```

这个实验同时覆盖了多个 Linux 嵌入式与分布计算知识点：

- Linux 进程、线程、信号和 PID 文件管理；
- TCP 长连接、长度前缀协议和 NumPy 张量序列化；
- 生产者—消费者队列、信号量和流水线背压；
- `/proc`、`resource`、CPU 线程数和 RSS 内存观测；
- ONNX Runtime CPUExecutionProvider；
- SSH 远端部署、进程控制和双节点协同；
- 离线 profiling、Pareto/NSGA-II 候选搜索和在线实测复选。

更完整的背景说明见 [docs/BACKGROUND.md](docs/BACKGROUND.md)。

## 2. 核心特性

- **两阶段异步流水线**：Stage0 主线程、发送线程和接收线程并发运行。
- **真实硬件 Profile**：分别测量 Node0、Node1 的延迟、P95、RSS 和模型加载时间。
- **真实网络 Profile**：发送实际形状的隐藏特征，而不是只用 `ping` 估计通信开销。
- **内存约束调度**：过滤超出节点内存预算的候选部署。
- **Exact Pareto / 离散 NSGA-II**：支持小规模精确枚举，也保留 NSGA-II 研究接口。
- **Top-K 在线复选**：离线模型只负责缩小搜索空间，最终以真实流水线吞吐量决定切分点。
- **稳健的 inflight 调优**：在最大吞吐量的 99% 范围内选择最小队列深度，避免被测量噪声误导。
- **切分点握手校验**：Stage0 与 Stage1 不匹配时立即报错，避免静默重复或跳过编码层。
- **仅返回小型 NSP 输出**：Stage1 仍执行完整 MLM+NSP 图，但网络只返回 `[B,2]` NSP 张量，避免约 15 MiB 的 MLM logits 淹没通信性能。

## 3. 目录结构

```text
UBPipe-RPi/
├── README.md
├── README_EN.md
├── LICENSE
├── requirements-rpi.txt
├── requirements-export.txt
├── configs/
│   └── debert_4blocks_3072.json
├── tools/
│   ├── export_candidate_splits.py
│   ├── export_detransformer_stages_onnx_fixed.py
│   ├── modeling_split_cpu.py
│   ├── profile_stage_models.py
│   ├── network_profile_server.py
│   ├── network_profile_client.py
│   ├── ubpipe_scheduler.py
│   ├── online_refine_candidates.py
│   ├── autotune_inflight.py
│   ├── benchmark_pipeline.py
│   ├── rpi_ubpipe_stage0_client.py
│   ├── rpi_ubpipe_stage1_server.py
│   ├── remote_stage1_manager.py
│   ├── run_selected_stage0.py
│   ├── run_selected_stage1.py
│   ├── tensor_protocol.py
│   └── collect_system_info.py
├── models/
│   └── candidates/          # ONNX 文件不提交 Git
├── docs/
│   ├── BACKGROUND.md
│   ├── ARCHITECTURE.md
│   ├── REPRODUCTION.md
│   ├── TROUBLESHOOTING.md
│   └── GIT_PROJECT_GUIDE.md
├── systemd/
│   └── ubpipe-stage1.service.example
├── results/
│   ├── RESULTS.md
│   ├── benchmark_summary.csv
│   ├── inflight_tuning_split8.csv
│   ├── selected_config_example.json
│   ├── figures/
│   └── raw/
└── tests/
```

## 4. 实验环境

本次实测环境：

| 项目 | 配置 |
|---|---|
| 节点 | 2 × Raspberry Pi 4 |
| 操作系统 | Debian 13 Trixie, aarch64 |
| CPU | 每节点 4 核 |
| 内存 | 每节点约 3.7 GiB |
| Python | 3.13 |
| 推理运行时 | ONNX Runtime 1.27.0, CPUExecutionProvider |
| 网络 | Wi-Fi 局域网 |
| Node0 示例地址 | `192.168.137.50` |
| Node1 示例地址 | `192.168.137.169` |
| 模型 | 12 层 DeTransformer/DeBert, hidden size 768 |
| 默认序列长度 | 128 |

IP 地址仅作为示例，实际运行时使用当前局域网地址。

## 5. 安装

### 5.1 树莓派 Node0 和 Node1

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-rpi.txt
```

检查运行时：

```bash
python - <<'PY'
import onnxruntime as ort
print(ort.__version__)
print(ort.get_available_providers())
PY
```

预期包含：

```text
CPUExecutionProvider
```

### 5.2 导出服务器

```bash
python -m pip install -r requirements-export.txt
```

## 6. 模型文件

Checkpoint 和 ONNX 文件体积较大，不包含在 Git 仓库中：

```text
*.pt
*.onnx
```

建议通过 Git LFS、Release Assets 或私有对象存储分发。候选模型默认放在：

```text
models/candidates/
```

## 7. 完整实验流程

### 7.1 导出候选切分点

在具有 PyTorch checkpoint 的服务器执行：

```bash
python tools/export_candidate_splits.py \
  --config configs/debert_4blocks_3072.json \
  --checkpoint /absolute/path/checkpoints_DeBert_4_blocks_3072_size_ckpt_7038.pt \
  --output-dir models/candidates \
  --splits 5,6,7,8,9 \
  --sequence-length 128 \
  --opset 17
```

`--checkpoint` 必须指向具体 `.pt` 文件，不能传目录。

### 7.2 分发候选模型

Node0 保存所有 Stage0：

```bash
scp models/candidates/*_stage0.onnx \
  lxx@192.168.137.50:~/workspace/UBPipe-RPi/models/candidates/
```

Node1 保存所有 Stage1：

```bash
scp models/candidates/*_stage1.onnx \
  lxx@192.168.137.169:~/workspace/UBPipe-RPi/models/candidates/
```

### 7.3 收集节点信息

两台树莓派分别执行：

```bash
python tools/collect_system_info.py --output system_info_node0.json
python tools/collect_system_info.py --output system_info_node1.json
```

### 7.4 Profile Stage0

在 Node0：

```bash
python tools/profile_stage_models.py \
  --stage stage0 \
  --models-dir models/candidates \
  --microbatch-sizes 1 \
  --sequence-length 128 \
  --warmup 2 \
  --runs 10 \
  --threads 4 \
  --output node0_stage0_profile.json
```

### 7.5 Profile Stage1

在 Node1：

```bash
python tools/profile_stage_models.py \
  --stage stage1 \
  --models-dir models/candidates \
  --microbatch-sizes 1 \
  --sequence-length 128 \
  --warmup 2 \
  --runs 10 \
  --threads 4 \
  --output node1_stage1_profile.json
```

复制回 Node0：

```bash
scp node1_stage1_profile.json \
  lxx@192.168.137.50:~/workspace/UBPipe-RPi/
```

### 7.6 Profile 网络

Node1：

```bash
python tools/network_profile_server.py --host 0.0.0.0 --port 5001
```

Node0：

```bash
python tools/network_profile_client.py \
  --server 192.168.137.169 \
  --port 5001 \
  --sequence-length 128 \
  --hidden-size 768 \
  --microbatch-sizes 1 \
  --warmup 5 \
  --runs 30 \
  --output network_profile.json
```

### 7.7 离线调度

在 Node0：

```bash
python tools/ubpipe_scheduler.py \
  --stage0-profile node0_stage0_profile.json \
  --stage1-profile node1_stage1_profile.json \
  --network-profile network_profile.json \
  --algorithm exact \
  --selection-policy throughput \
  --throughput-tolerance 0.99 \
  --top-k 3 \
  --node0-memory-budget-mib 3000 \
  --node1-memory-budget-mib 3000 \
  --output selected_config.json \
  --csv-output scheduler_candidates.csv
```

离线调度只负责产生 Top-K 候选，不直接把预测值当作最终真值。

### 7.8 在线复选 Top-K

该步骤在 Node0 运行，并通过 SSH 安全地切换 Node1 的 Stage1 模型。建议提前配置 SSH 公钥登录。

```bash
python tools/online_refine_candidates.py \
  --config selected_config.json \
  --models-dir models/candidates \
  --server 192.168.137.169 \
  --remote-target lxx@192.168.137.169 \
  --remote-project-dir /home/lxx/workspace/UBPipe-RPi \
  --remote-models-dir /home/lxx/workspace/UBPipe-RPi/models/candidates \
  --remote-venv /home/lxx/workspace/UBPipe-RPi/.venv \
  --sequence-length 128 \
  --total-samples 50 \
  --warmup-microbatches 5 \
  --max-inflight 2 \
  --top-k 3 \
  --near-optimal-ratio 0.99 \
  --output online_refinement.json
```

远端管理器仅终止 PID 文件中记录、且命令行确认为 Stage1 server 的进程，不使用宽泛 `pkill`。

### 7.9 调优 `max_inflight`

保持被选中的 Stage1 服务运行，在 Node0 执行：

```bash
python tools/autotune_inflight.py \
  --config selected_config.json \
  --models-dir models/candidates \
  --server 192.168.137.169 \
  --port 5000 \
  --sequence-length 128 \
  --total-samples 60 \
  --warmup-microbatches 5 \
  --inflight-values 1,2,3,4 \
  --near-optimal-ratio 0.99 \
  --threads 4 \
  --output inflight_tuning.json
```

选择规则是：先找最大吞吐量，再在其 99% 范围内选择最小 `max_inflight`。

### 7.10 最终运行

Node1：

```bash
python tools/run_selected_stage1.py \
  --config selected_config.json \
  --models-dir models/candidates \
  --host 0.0.0.0 \
  --port 5000 \
  --threads 4
```

Node0：

```bash
python tools/run_selected_stage0.py \
  --config selected_config.json \
  --models-dir models/candidates \
  --server 192.168.137.169 \
  --port 5000 \
  --sequence-length 128 \
  --total-samples 100 \
  --warmup-microbatches 5 \
  --threads 4
```

## 8. 当前实测结果

### 8.1 序列长度 128

| 方法 | 切分 | Stage0 | Stage1 | 样本数 | Inflight | 吞吐量 | 相对单机 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 单机完整 ONNX | — | — | — | 1 | — | 0.631 samples/s | — |
| 固定流水线 | 6/6 | 692.314 ms | 892.828 ms | 20 | 4 | 1.061 samples/s | +68.1% |
| 在线候选 | 8/4 | 941.462 ms | 628.922 ms | 100 | 6 | 1.053 samples/s | +66.9% |
| **在线复选最优** | **7/5** | **821.127 ms** | **761.285 ms** | **100** | **2** | **1.110 samples/s** | **+75.9%** |

`split=7` 的两个阶段只相差约 59.8 ms，因此在当前两台同构树莓派上取得最高实测吞吐量。

> 注意：早期 `split=6` 测试只使用 20 个样本，而 `split=7/8` 使用 100 个样本。仓库保留原始结果，同时建议正式论文实验用统一的样本数、预热次数和环境温度重新跑全部候选，并报告多次重复实验的均值与标准差。

### 8.2 序列长度 32

| 方法 | 吞吐量 |
|---|---:|
| 单机完整 ONNX | 2.500 samples/s |
| 双机串行切分 | 1.940 samples/s |
| UBPipe 异步流水线 | **3.756 samples/s** |

异步流水线相对单机提高约 50.2%，相对双机串行切分提高约 93.6%。

详细数据见 [results/RESULTS.md](results/RESULTS.md) 和 [results/benchmark_summary.csv](results/benchmark_summary.csv)。

![Sequence length 128 throughput](results/figures/throughput_seq128.png)

![Stage balance](results/figures/stage_balance_seq128.png)

## 9. 调度目标

对于切分点 `s`：

```text
T0(s) = Node0 Stage0 实测时间
T1(s) = Node1 Stage1 实测时间
C(s)  = 隐藏特征传输与协议开销
```

两阶段流水线的近似稳态周期：

```text
Tcycle(s) = max(T0(s), T1(s) + C(s))
```

预测吞吐量：

```text
Throughput(s) = microbatch_size × 1000 / Tcycle(s)
```

同时满足：

```text
RSS0(s) <= Node0 内存预算
RSS1(s) <= Node1 内存预算
```

离线模型用于候选筛选，最终配置由真实流水线复测决定。

## 10. 测试

不安装 ONNX Runtime 也可以运行调度器与协议单元测试：

```bash
make test
make compile
```

当前测试包括：

- NumPy 张量协议往返；
- 基于实测模式选择 split7；
- 近似吞吐量相同时优先选择负载均衡切分；
- inflight 调优选择最小近似最优窗口。

## 11. 安全与限制

- TCP 协议没有加密和身份认证，只应在可信局域网中使用。
- 当前实现面向两节点 CPU 推理，尚未扩展到多级流水线和异构 NPU/GPU。
- 性能输入是随机 token，用于运行时基准，不用于评估模型准确率。
- Stage1 计算完整 MLM+NSP 输出，但只返回 NSP；需要完整 MLM 时应重新评估网络成本。
- Wi-Fi 抖动、CPU 温度和降频会影响结果，正式实验前应检查 `vcgencmd get_throttled`。
- 本项目是实验原型，不替代生产级 RPC、TLS、服务发现和容错框架。

## 12. License

MIT License。模型 checkpoint、训练数据和第三方模型代码的许可证需要由使用者单独确认。

## 13. 获取项目

使用 SSH 克隆：

```bash
git clone git@github.com:YuanShuainan/UBPipe-RPi.git
cd UBPipe-RPi
```

仓库主页：`https://github.com/YuanShuainan/UBPipe-RPi`
