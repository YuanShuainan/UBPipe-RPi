# 可复现实验清单

## 1. 统一实验条件

正式对比时，所有切分点必须使用相同参数：

```text
sequence_length
microbatch_size
total_samples
warmup_microbatches
threads
max_inflight
随机种子
网络环境
```

建议：

```text
sequence_length = 128
microbatch_size = 1
total_samples = 100
warmup_microbatches = 5
threads = 4
max_inflight = 2
重复次数 = 5
```

## 2. 温度与降频

每次实验前记录：

```bash
vcgencmd measure_temp
vcgencmd get_throttled
```

`get_throttled=0x0` 表示未检测到当前或历史降频标志。设备温度差异较大时，应等待冷却或使用主动散热。

## 3. 网络检查

```bash
ping -c 5 NODE1_IP
ip route get NODE1_IP
```

不要在实验过程中进行大文件 SCP、系统更新或其他占用 Wi-Fi 的任务。

## 4. 结果采集

每个候选使用 `benchmark_pipeline.py` 保存 JSON：

```bash
python tools/benchmark_pipeline.py \
  --model models/candidates/split_07_stage0.onnx \
  --server NODE1_IP \
  --sequence-length 128 \
  --total-samples 100 \
  --microbatch-size 1 \
  --max-inflight 2 \
  --warmup-microbatches 5 \
  --threads 4 \
  --output results/run_split07_repeat1.json
```

## 5. 建议报告指标

- 平均 Stage0 时间；
- 平均 Stage1 时间；
- 平均微批端到端延迟；
- 第一结果延迟；
- 流水线总时间；
- 吞吐量；
- 峰值 RSS；
- P95 或标准差；
- 温度与降频状态。

## 6. 公平性说明

单机与双机对比应使用同一个模型图、同一序列长度和相同线程数。双机 Stage1 可以只返回 NSP 以避免输出通信主导结果，但必须说明 Stage1 仍执行完整 MLM 图。
