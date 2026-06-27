# Git 项目发布指南

## 初始化

```bash
git init
git add .
git commit -m "Initial UBPipe-RPi experiment"
```

## 大模型文件

仓库默认忽略 `.onnx` 和 `.pt`。不建议直接把 2.5 GiB 候选模型提交到普通 Git 历史。

采用 Git LFS 时：

```bash
git lfs install
git lfs track '*.onnx'
git lfs track '*.pt'
git add .gitattributes
```

也可以只发布代码，在 GitHub Releases 中上传模型压缩包。

## 发布前检查

```bash
make test
make compile
git status
```

确认以下内容没有被提交：

- checkpoint；
- ONNX 模型；
- SSH 私钥；
- 局域网密码；
- 用户主目录中的绝对敏感路径；
- 运行时 PID 文件。

## 推荐仓库描述

```text
Profile-guided two-node ONNX pipeline inference for embedded Linux and Raspberry Pi.
```

## 推荐主题

```text
embedded-linux
raspberry-pi
onnxruntime
distributed-inference
pipeline-parallelism
edge-ai
model-partitioning
```


## This repository

```bash
git remote add origin git@github.com:YuanShuainan/UBPipe-RPi.git
git branch -M main
git push -u origin main
```
