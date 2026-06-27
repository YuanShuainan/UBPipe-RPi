# 故障排查

## ONNX 文件不存在

```text
NO_SUCHFILE
```

检查：

```bash
find . -name 'split_*_stage*.onnx'
ls -lh models/candidates
```

优先使用绝对路径定位问题。

## Stage0 与 Stage1 不匹配

新版本会直接报：

```text
Stage split mismatch
```

确保：

```text
split_07_stage0.onnx <-> split_07_stage1.onnx
```

## 端口被占用

```bash
ss -ltnp | grep ':5000'
```

使用管理器停止已记录进程：

```bash
python tools/remote_stage1_manager.py stop --pid-file run/stage1.pid.json
```

不要使用会影响其他进程的宽泛命令，例如 `pkill sshd`。

## SSH 卡住

连接命令增加超时：

```bash
ssh -o ConnectTimeout=8 -o ServerAliveInterval=5 lxx@NODE1_IP
```

当前交互式 SSH 可使用：

```text
Enter, 然后输入 ~.
```

强制断开。

## 两台树莓派同时失联

优先检查网关和热点：

```bash
ping -c 3 192.168.137.1
ip neigh
```

两台同时失联更可能是热点关闭、DHCP 重新分配或路由变化，而不是两个 `sshd` 同时故障。

## ONNX Runtime DRM 警告

树莓派使用 `CPUExecutionProvider` 时，类似以下警告通常不影响 CPU 推理：

```text
Failed to detect devices under /sys/class/drm/card*
```

确认：

```python
import onnxruntime as ort
print(ort.get_available_providers())
```

## 吞吐量提高但平均延迟变大

这是流水线排队的正常现象。`max_inflight` 越大，在途请求越多。优化持续吞吐量时，应同时报告平均延迟，不要只报告吞吐量。

## 结果波动

检查：

```bash
vcgencmd measure_temp
vcgencmd get_throttled
```

并统一预热次数、样本数、网络负载和运行顺序。
