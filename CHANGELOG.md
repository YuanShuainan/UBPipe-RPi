# Changelog

## 0.2.0 - 2026-06-27

- Added split-layer handshake to prevent mismatched Stage0/Stage1 deployment.
- Added JSON pipeline benchmark output.
- Added offline top-k recommendations and throughput-first scheduling.
- Added SSH-driven online candidate refinement.
- Changed in-flight tuning to choose the smallest near-optimal queue depth.
- Added experiment results, reproducibility documentation and unit tests.

## 0.1.0

- Initial two-node asynchronous ONNX microbatch pipeline.
- Real Stage0, Stage1, memory and network profiling.
- Exact Pareto and discrete NSGA-II candidate scheduling.
