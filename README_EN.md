# UBPipe-RPi

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Repository:** `git@github.com:YuanShuainan/UBPipe-RPi.git`

UBPipe-RPi is a profile-guided two-node ONNX pipeline-inference prototype for embedded Linux. It vertically partitions a 12-layer DeTransformer/DeBert model across two Raspberry Pi 4 boards and overlaps Stage0 computation, TCP tensor transfer and Stage1 computation using multiple in-flight microbatches.

The repository includes:

- asynchronous two-stage inference;
- real latency, memory and network profiling;
- exact Pareto and discrete NSGA-II scheduling;
- top-k online candidate validation;
- conservative in-flight-window tuning;
- safe SSH-controlled Stage1 process management;
- reproducibility scripts, tests and measured results.

This is distributed **inference**, not distributed training.

The measured best configuration for sequence length 128 was split 7/5 with `max_inflight=2`, reaching 1.110 samples/s versus 0.631 samples/s on one Raspberry Pi, a 75.9% throughput improvement. See [README.md](README.md) for the complete Chinese documentation and [results/RESULTS.md](results/RESULTS.md) for caveats and raw measurements.


## Clone

```bash
git clone git@github.com:YuanShuainan/UBPipe-RPi.git
cd UBPipe-RPi
```
