#!/usr/bin/env python3
"""Validate top offline candidates on the real two-node pipeline.

This script runs on node 0. It uses SSH to switch the Stage 1 model on node 1,
benchmarks the matching Stage 0 model locally in an isolated subprocess, and
updates selected_config.json using measured throughput.

Passwordless SSH is recommended because the worker is restarted several times.
"""

from __future__ import annotations

import argparse
import json
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List


def shell_join(parts: List[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def remote_bash(target: str, command: str, timeout: float) -> None:
    subprocess.run(
        [
            "ssh",
            "-o", "ConnectTimeout=8",
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=3",
            target,
            "bash",
            "-lc",
            shlex.quote(command),
        ],
        check=True,
        timeout=timeout,
    )


def wait_for_port(host: str, port: int, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"Worker did not open {host}:{port} within {timeout}s.")


def start_remote_server(args, candidate: dict) -> None:
    model = Path(args.remote_models_dir) / candidate["stage1_model_name"]
    manager = Path(args.remote_project_dir) / "tools/remote_stage1_manager.py"
    pid_file = Path(args.remote_project_dir) / args.remote_pid_file
    log_file = Path(args.remote_project_dir) / "run" / (
        f"stage1_split_{int(candidate['split_layer']):02d}.log"
    )
    inner = (
        f"cd {shlex.quote(args.remote_project_dir)} && "
        f"source {shlex.quote(args.remote_venv)}/bin/activate && "
        + shell_join([
            "python", str(manager), "start",
            "--model", str(model),
            "--port", str(args.port),
            "--threads", str(args.threads),
            "--pid-file", str(pid_file),
            "--log-file", str(log_file),
        ])
    )
    remote_bash(args.remote_target, inner, args.ssh_timeout)
    wait_for_port(args.server, args.port, args.server_start_timeout)


def stop_remote_server(args) -> None:
    manager = Path(args.remote_project_dir) / "tools/remote_stage1_manager.py"
    pid_file = Path(args.remote_project_dir) / args.remote_pid_file
    inner = (
        f"cd {shlex.quote(args.remote_project_dir)} && "
        f"source {shlex.quote(args.remote_venv)}/bin/activate && "
        + shell_join(["python", str(manager), "stop", "--pid-file", str(pid_file)])
    )
    remote_bash(args.remote_target, inner, args.ssh_timeout)


def benchmark_candidate(args, candidate: dict, output: Path) -> dict:
    stage0_model = args.models_dir / candidate["stage0_model_name"]
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "benchmark_pipeline.py"),
        "--model", str(stage0_model),
        "--server", args.server,
        "--port", str(args.port),
        "--sequence-length", str(args.sequence_length),
        "--total-samples", str(args.total_samples),
        "--microbatch-size", str(candidate["microbatch_size"]),
        "--max-inflight", str(args.max_inflight),
        "--warmup-microbatches", str(args.warmup_microbatches),
        "--threads", str(args.threads),
        "--output", str(output),
    ]
    subprocess.run(command, check=True, timeout=args.benchmark_timeout)
    return json.loads(output.read_text(encoding="utf-8"))


def select_measured(results: List[dict], ratio: float) -> dict:
    max_throughput = max(item["metrics"]["throughput_samples_s"] for item in results)
    threshold = max_throughput * ratio
    near = [
        item for item in results
        if item["metrics"]["throughput_samples_s"] >= threshold
    ]
    return min(
        near,
        key=lambda item: (
            item["metrics"]["average_microbatch_latency_ms"],
            abs(item["metrics"]["stage0_mean_ms"] - item["metrics"]["stage1_mean_ms"]),
            item["metrics"]["peak_client_rss_mib"],
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("selected_config.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/candidates"))
    parser.add_argument("--server", required=True, help="Worker node IP address.")
    parser.add_argument("--remote-target", required=True, help="SSH target, e.g. lxx@192.168.137.169")
    parser.add_argument("--remote-project-dir", required=True)
    parser.add_argument("--remote-models-dir", required=True)
    parser.add_argument("--remote-venv", default=".venv")
    parser.add_argument("--remote-pid-file", default="run/stage1.pid.json")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--total-samples", type=int, default=50)
    parser.add_argument("--warmup-microbatches", type=int, default=5)
    parser.add_argument("--max-inflight", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--near-optimal-ratio", type=float, default=0.99)
    parser.add_argument("--server-start-timeout", type=float, default=90.0)
    parser.add_argument("--ssh-timeout", type=float, default=120.0)
    parser.add_argument("--benchmark-timeout", type=float, default=3600.0)
    parser.add_argument("--keep-best-server", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("online_refinement.json"))
    args = parser.parse_args()

    if not 0 < args.near_optimal_ratio <= 1.0:
        raise ValueError("near-optimal-ratio must be in (0, 1].")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    candidates = config.get("recommended_candidates", [])[: args.top_k]
    if not candidates:
        raise ValueError("Configuration contains no recommended_candidates.")

    results = []
    try:
        with tempfile.TemporaryDirectory(prefix="ubpipe-refine-") as temp_dir:
            temp_dir = Path(temp_dir)
            for candidate in candidates:
                split = int(candidate["split_layer"])
                print(f"\n=== Online validation: split={split} ===", flush=True)
                start_remote_server(args, candidate)
                metric_path = temp_dir / f"split_{split:02d}.json"
                metrics = benchmark_candidate(args, candidate, metric_path)
                results.append({"candidate": candidate, "metrics": metrics})
                stop_remote_server(args)
    finally:
        try:
            stop_remote_server(args)
        except Exception as exc:
            print(f"Warning: failed to stop remote server: {exc}", flush=True)

    best = select_measured(results, args.near_optimal_ratio)
    candidate = best["candidate"]
    metrics = best["metrics"]
    selected = dict(candidate)
    selected.update({
        "recommended_max_inflight": args.max_inflight,
        "measured_pipeline_throughput": metrics["throughput_samples_s"],
        "measured_stage0_ms": metrics["stage0_mean_ms"],
        "measured_stage1_ms": metrics["stage1_mean_ms"],
        "measured_first_result_ms": metrics["first_result_ms"],
        "measured_average_microbatch_latency_ms": metrics["average_microbatch_latency_ms"],
        "measured_peak_client_rss_mib": metrics["peak_client_rss_mib"],
        "online_refined": True,
    })
    config["selected"] = selected
    config["online_refinement"] = {
        "selection_policy": "measured throughput with latency tie-break",
        "near_optimal_ratio": args.near_optimal_ratio,
        "results": results,
        "best": best,
    }
    args.config.write_text(json.dumps(config, indent=2), encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config["online_refinement"], indent=2), encoding="utf-8")

    if args.keep_best_server:
        start_remote_server(args, candidate)

    print("\nOnline refinement completed")
    print(f"Selected split: {selected['split_layer']}")
    print(f"Measured throughput: {selected['measured_pipeline_throughput']:.3f} samples/s")
    print(f"Updated configuration: {args.config}")


if __name__ == "__main__":
    main()
