# 系统架构

## 1. 模型切分

模型共有 12 个编码层，切分点 `s` 定义：

```text
Stage0 = Embedding + Encoder[0:s]
Stage1 = Encoder[s:12] + Pooler + MLM/NSP heads
```

隐藏特征形状：

```text
[B, S, 768]
```

序列长度 128、微批大小 1、FP32 时，隐藏特征约为：

```text
1 × 128 × 768 × 4 bytes = 0.375 MiB
```

## 2. 执行时序

```mermaid
sequenceDiagram
    participant M as Node0 Main
    participant S as Node0 Sender
    participant W as Node1 Stage1
    participant R as Node0 Receiver

    M->>M: Stage0(MB0)
    M->>S: enqueue hidden(MB0)
    par Pipeline overlap
        M->>M: Stage0(MB1)
        S->>W: hidden(MB0)
        W->>W: Stage1(MB0)
        W->>R: NSP(MB0)
    end
```

## 3. 背压

`max_inflight` 控制尚未完成的微批次数量：

```text
生产过快 -> 信号量耗尽 -> Node0 等待
结果返回 -> 释放信号量 -> Node0 继续
```

它防止 Node0 无限生产隐藏特征，占满内存。

## 4. 通信协议

每个 packet 包含：

```json
{
  "metadata": {
    "command": "infer",
    "protocol_version": 1,
    "request_id": 0,
    "split_layer": 7
  },
  "arrays": [
    {"name": "hidden_states", "dtype": "<f4", "shape": [1, 128, 768]},
    {"name": "attention_mask", "dtype": "<i8", "shape": [1, 128]}
  ]
}
```

客户端和服务端都会验证 `split_layer`，避免切分模型不配对。

## 5. 调度器

### 离线阶段

输入：

- Stage0 latency/RSS profile；
- Stage1 latency/RSS profile；
- 网络 round-trip profile；
- 节点内存预算。

计算：

```text
Downstream = Stage1 + Network
Cycle      = max(Stage0, Downstream)
Throughput = MB × 1000 / Cycle
Balance    = |Stage0 - Downstream| / Cycle
```

输出：Top-K 可行候选。

### 在线阶段

Node0 通过 SSH 调用 Node1 的 `remote_stage1_manager.py`：

1. 停止旧 Stage1；
2. 启动候选 Stage1；
3. 等待端口就绪；
4. 运行匹配的 Stage0；
5. 保存 JSON 指标；
6. 选择实测最优候选。

## 6. 代码边界

- `tensor_protocol.py`：网络数据面；
- `rpi_ubpipe_stage0_client.py`：流水线生产和结果收集；
- `rpi_ubpipe_stage1_server.py`：FIFO Stage1 执行；
- `profile_stage_models.py`：独立子进程 profile；
- `ubpipe_scheduler.py`：离线候选生成；
- `online_refine_candidates.py`：真实流水线复选；
- `autotune_inflight.py`：运行时窗口调优；
- `remote_stage1_manager.py`：安全远端进程管理。
