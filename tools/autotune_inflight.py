#!/usr/bin/env python3
"""Empirically tune the maximum number of in-flight microbatches.

Selection policy:
1. Find the maximum measured throughput.
2. Keep every window whose throughput is within ``near_optimal_ratio`` of it.
3. Select the smallest window, using latency only as a tie-breaker.

This avoids choosing a much deeper queue because of sub-percent measurement noise.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List



def parse_int_list(raw: str) -> List[int]:
    values = sorted({int(item.strip()) for item in raw.split(",") if item.strip()})
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"Invalid positive integer list: {raw!r}")
    return values


def mean(values: List[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def select_near_optimal_window(
    results: List[Dict[str, float]],
    near_optimal_ratio: float,
) -> Dict[str, float]:
    if not results:
        raise ValueError("No in-flight tuning results were provided.")
    if not 0 < near_optimal_ratio <= 1.0:
        raise ValueError("near_optimal_ratio must be in (0, 1].")

    max_throughput = max(item["throughput_samples_s"] for item in results)
    threshold = max_throughput * near_optimal_ratio
    near_optimal = [
        item for item in results
        if item["throughput_samples_s"] >= threshold
    ]
    return min(
        near_optimal,
        key=lambda item: (
            int(item["max_inflight"]),
            float(item["average_microbatch_latency_ms"]),
        ),
    )


def main() -> None:
    import rpi_ubpipe_stage0_client as pipeline
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("selected_config.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/candidates"))
    parser.add_argument("--server", required=True)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--total-samples", type=int, default=40)
    parser.add_argument("--warmup-microbatches", type=int, default=3)
    parser.add_argument("--inflight-values", default="1,2,3,4,6,8")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--socket-buffer-mib", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("inflight_tuning.json"))
    parser.add_argument(
        "--near-optimal-ratio",
        type=float,
        default=0.99,
        help="Choose the smallest window within this ratio of maximum throughput.",
    )
    args = parser.parse_args()

    if not 0 < args.near_optimal_ratio <= 1.0:
        raise ValueError("near-optimal-ratio must be in (0, 1].")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    selected = config["selected"]
    microbatch_size = int(selected["microbatch_size"])
    model = args.models_dir / selected["stage0_model_name"]
    split_layer = int(selected["split_layer"])
    inflight_values = parse_int_list(args.inflight_values)

    print(f"Loading selected Stage 0 model: {model}", flush=True)
    session = pipeline.make_session(model, args.threads)

    measured_batches = pipeline.build_microbatches(
        total_samples=args.total_samples,
        microbatch_size=microbatch_size,
        sequence_length=args.sequence_length,
        seed=args.seed,
    )

    results = []
    for max_inflight in inflight_values:
        if args.warmup_microbatches > 0:
            warmup_batches = pipeline.build_microbatches(
                total_samples=args.warmup_microbatches * microbatch_size,
                microbatch_size=microbatch_size,
                sequence_length=args.sequence_length,
                seed=args.seed + 100000 + max_inflight,
            )
            pipeline.run_pipeline_phase(
                session=session,
                server=args.server,
                port=args.port,
                microbatches=warmup_batches,
                max_inflight=max_inflight,
                timeout=args.timeout,
                socket_buffer_mib=args.socket_buffer_mib,
                split_layer=split_layer,
            )

        print(f"Testing max_inflight={max_inflight}...", flush=True)
        records, elapsed = pipeline.run_pipeline_phase(
            session=session,
            server=args.server,
            port=args.port,
            microbatches=measured_batches,
            max_inflight=max_inflight,
            timeout=args.timeout,
            socket_buffer_mib=args.socket_buffer_mib,
            split_layer=split_layer,
        )
        total_samples = sum(record.sample_count for record in records)
        throughput = total_samples / elapsed
        latencies = [
            (record.completion_time - record.start_time) * 1000.0
            for record in records
        ]
        result = {
            "max_inflight": max_inflight,
            "throughput_samples_s": throughput,
            "pipeline_wall_ms": elapsed * 1000.0,
            "first_result_ms": latencies[0],
            "average_microbatch_latency_ms": mean(latencies),
            "stage0_mean_ms": mean([record.stage0_ms for record in records]),
            "stage1_mean_ms": mean([record.stage1_ms for record in records]),
            "send_mean_ms": mean([record.send_ms for record in records]),
        }
        results.append(result)
        print(
            f"  throughput={throughput:.3f} samples/s, "
            f"avg_latency={result['average_microbatch_latency_ms']:.1f} ms",
            flush=True,
        )

    best = select_near_optimal_window(results, args.near_optimal_ratio)
    selected["recommended_max_inflight"] = int(best["max_inflight"])
    selected["measured_pipeline_throughput"] = float(
        best["throughput_samples_s"]
    )
    selected["measured_average_microbatch_latency_ms"] = float(
        best["average_microbatch_latency_ms"]
    )
    selected["inflight_tuned"] = True
    config["selected"] = selected
    config["inflight_tuning"] = {
        "selection_policy": "smallest window within near-optimal throughput",
        "near_optimal_ratio": args.near_optimal_ratio,
        "server": args.server,
        "port": args.port,
        "sequence_length": args.sequence_length,
        "total_samples": args.total_samples,
        "results": results,
        "best": best,
    }
    args.config.write_text(json.dumps(config, indent=2), encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(config["inflight_tuning"], indent=2),
        encoding="utf-8",
    )

    max_throughput = max(item["throughput_samples_s"] for item in results)
    print("\nIn-flight tuning completed")
    print(f"Maximum measured throughput: {max_throughput:.3f} samples/s")
    print(f"Near-optimal ratio: {args.near_optimal_ratio:.3f}")
    print(f"Selected max_inflight: {best['max_inflight']}")
    print(f"Selected throughput: {best['throughput_samples_s']:.3f} samples/s")
    print(f"Updated configuration: {args.config}")
    print(f"Detailed tuning results: {args.output}")


if __name__ == "__main__":
    main()
