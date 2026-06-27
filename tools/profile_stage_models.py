#!/usr/bin/env python3
"""Profile candidate Stage 0 or Stage 1 ONNX models on one Raspberry Pi.

Each model/microbatch combination is measured in a fresh subprocess so peak
RSS values are isolated and comparable across candidates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import onnxruntime as ort

_SPLIT_RE = re.compile(r"split_(\d+)_stage([01])\.onnx$")


def parse_int_list(raw: str) -> List[int]:
    values = sorted({int(item.strip()) for item in raw.split(",") if item.strip()})
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"Invalid positive integer list: {raw!r}")
    return values


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def read_meminfo() -> Dict[str, float]:
    values: Dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, raw = line.split(":", 1)
            kib = float(raw.strip().split()[0])
            values[key] = kib / 1024.0
    except (OSError, ValueError):
        pass
    return values


def current_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return 0.0


def peak_rss_mib() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB. macOS reports bytes, but Raspberry Pi uses Linux.
    return value / 1024.0


def make_session(model: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def parse_model(model: Path) -> tuple[int, str]:
    match = _SPLIT_RE.search(model.name)
    if not match:
        raise ValueError(
            f"Model name must match split_XX_stage0.onnx or split_XX_stage1.onnx: {model}"
        )
    return int(match.group(1)), f"stage{match.group(2)}"


def profile_single(
    model: Path,
    stage: str,
    microbatch_size: int,
    sequence_length: int,
    hidden_size: int,
    warmup: int,
    runs: int,
    threads: int,
    seed: int,
) -> dict:
    split_layer, detected_stage = parse_model(model)
    if detected_stage != stage:
        raise ValueError(f"Requested {stage}, but model is {detected_stage}: {model}")

    mem_before = read_meminfo()
    load_start = time.perf_counter()
    session = make_session(model, threads)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    rss_after_load = current_rss_mib()

    rng = np.random.default_rng(seed)
    if stage == "stage0":
        input_ids = rng.integers(
            0,
            30528,
            size=(microbatch_size, sequence_length),
            dtype=np.int64,
        )
        token_type_ids = np.zeros_like(input_ids, dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        inputs = {
            "input_ids": input_ids,
            "token_type_ids": token_type_ids,
            "attention_mask": attention_mask,
        }
    else:
        hidden_states = rng.standard_normal(
            size=(microbatch_size, sequence_length, hidden_size),
            dtype=np.float32,
        )
        attention_mask = np.ones(
            (microbatch_size, sequence_length),
            dtype=np.int64,
        )
        inputs = {
            "hidden_states": hidden_states,
            "attention_mask": attention_mask,
        }

    for _ in range(max(0, warmup)):
        session.run(None, inputs)

    latencies: List[float] = []
    output_shapes: List[List[int]] = []
    output_bytes = 0
    for _ in range(max(1, runs)):
        start = time.perf_counter()
        outputs = session.run(None, inputs)
        latencies.append((time.perf_counter() - start) * 1000.0)
        output_shapes = [list(array.shape) for array in outputs]
        output_bytes = sum(int(array.nbytes) for array in outputs)

    mem_after = read_meminfo()
    input_bytes = sum(int(array.nbytes) for array in inputs.values())
    mean_ms = statistics.fmean(latencies)

    return {
        "split_layer": split_layer,
        "stage": stage,
        "model_name": model.name,
        "model_path": str(model.resolve()),
        "model_bytes": model.stat().st_size,
        "microbatch_size": microbatch_size,
        "sequence_length": sequence_length,
        "hidden_size": hidden_size,
        "threads": threads,
        "warmup_runs": warmup,
        "measured_runs": runs,
        "load_ms": load_ms,
        "latency_ms": {
            "mean": mean_ms,
            "median": statistics.median(latencies),
            "p95": percentile(latencies, 0.95),
            "min": min(latencies),
            "max": max(latencies),
            "std": statistics.pstdev(latencies) if len(latencies) > 1 else 0.0,
            "samples": latencies,
        },
        "local_throughput_samples_s": microbatch_size * 1000.0 / mean_ms,
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "output_shapes": output_shapes,
        "rss_after_load_mib": rss_after_load,
        "current_rss_mib": current_rss_mib(),
        "peak_rss_mib": peak_rss_mib(),
        "system_memory_total_mib": mem_before.get("MemTotal", 0.0),
        "system_memory_available_before_mib": mem_before.get("MemAvailable", 0.0),
        "system_memory_available_after_mib": mem_after.get("MemAvailable", 0.0),
        "pid": os.getpid(),
    }


def run_child(args: argparse.Namespace) -> None:
    result = profile_single(
        model=args.single_model,
        stage=args.stage,
        microbatch_size=args.single_microbatch_size,
        sequence_length=args.sequence_length,
        hidden_size=args.hidden_size,
        warmup=args.warmup,
        runs=args.runs,
        threads=args.threads,
        seed=args.seed,
    )
    args.child_output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )


def discover_models(models_dir: Path, stage: str) -> List[Path]:
    suffix = "stage0.onnx" if stage == "stage0" else "stage1.onnx"
    models = sorted(models_dir.glob(f"split_*_{suffix}"))
    if not models:
        raise FileNotFoundError(f"No {stage} candidate models found in {models_dir}")
    return models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["stage0", "stage1"], required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("models/candidates"))
    parser.add_argument("--microbatch-sizes", default="1")
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)

    # Internal subprocess mode.
    parser.add_argument("--single-model", type=Path)
    parser.add_argument("--single-microbatch-size", type=int)
    parser.add_argument("--child-output", type=Path)
    args = parser.parse_args()

    if args.single_model is not None:
        if args.single_microbatch_size is None or args.child_output is None:
            raise ValueError("Internal child mode requires microbatch size and output.")
        run_child(args)
        return

    if args.sequence_length <= 0 or args.sequence_length > 512:
        raise ValueError("sequence-length must be in [1, 512].")
    microbatch_sizes = parse_int_list(args.microbatch_sizes)
    models = discover_models(args.models_dir, args.stage)

    records = []
    with tempfile.TemporaryDirectory(prefix="ubpipe-profile-") as temp_dir:
        temp_dir_path = Path(temp_dir)
        for model in models:
            for microbatch_size in microbatch_sizes:
                child_output = temp_dir_path / (
                    f"{model.stem}_mb{microbatch_size}.json"
                )
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--stage",
                    args.stage,
                    "--single-model",
                    str(model),
                    "--single-microbatch-size",
                    str(microbatch_size),
                    "--sequence-length",
                    str(args.sequence_length),
                    "--hidden-size",
                    str(args.hidden_size),
                    "--warmup",
                    str(args.warmup),
                    "--runs",
                    str(args.runs),
                    "--threads",
                    str(args.threads),
                    "--seed",
                    str(args.seed),
                    "--child-output",
                    str(child_output),
                    "--output",
                    str(args.output),
                ]
                print(
                    f"Profiling {model.name}, microbatch={microbatch_size}...",
                    flush=True,
                )
                subprocess.run(command, check=True)
                record = json.loads(child_output.read_text(encoding="utf-8"))
                records.append(record)
                print(
                    f"  mean={record['latency_ms']['mean']:.3f} ms, "
                    f"p95={record['latency_ms']['p95']:.3f} ms, "
                    f"peak_rss={record['peak_rss_mib']:.1f} MiB",
                    flush=True,
                )

    output = {
        "schema_version": 1,
        "stage": args.stage,
        "models_dir": str(args.models_dir.resolve()),
        "sequence_length": args.sequence_length,
        "hidden_size": args.hidden_size,
        "threads": args.threads,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Profile written to {args.output}")


if __name__ == "__main__":
    main()
