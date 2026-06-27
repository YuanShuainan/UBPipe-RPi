#!/usr/bin/env python3
"""Run one pipeline deployment and save machine-readable JSON metrics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import rpi_ubpipe_stage0_client as pipeline
from experiment_metrics import build_pipeline_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--total-samples", type=int, default=50)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--max-inflight", type=int, default=2)
    parser.add_argument("--warmup-microbatches", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--socket-buffer-mib", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    split_layer = pipeline.infer_split_layer(args.model)
    print(f"Loading Stage 0 model: {args.model}", flush=True)
    start = time.perf_counter()
    session = pipeline.make_session(args.model, args.threads)
    print(f"Stage 0 loaded in {time.perf_counter() - start:.3f} s", flush=True)

    if args.warmup_microbatches > 0:
        warmup = pipeline.build_microbatches(
            total_samples=args.warmup_microbatches * args.microbatch_size,
            microbatch_size=args.microbatch_size,
            sequence_length=args.sequence_length,
            seed=args.seed + 100000,
        )
        pipeline.run_pipeline_phase(
            session=session,
            server=args.server,
            port=args.port,
            microbatches=warmup,
            max_inflight=args.max_inflight,
            timeout=args.timeout,
            socket_buffer_mib=args.socket_buffer_mib,
            split_layer=split_layer,
        )

    measured = pipeline.build_microbatches(
        total_samples=args.total_samples,
        microbatch_size=args.microbatch_size,
        sequence_length=args.sequence_length,
        seed=args.seed,
    )
    records, elapsed = pipeline.run_pipeline_phase(
        session=session,
        server=args.server,
        port=args.port,
        microbatches=measured,
        max_inflight=args.max_inflight,
        timeout=args.timeout,
        socket_buffer_mib=args.socket_buffer_mib,
        split_layer=split_layer,
    )
    summary = build_pipeline_summary(
        records,
        elapsed,
        model=args.model,
        server=args.server,
        port=args.port,
        sequence_length=args.sequence_length,
        microbatch_size=args.microbatch_size,
        max_inflight=args.max_inflight,
        split_layer=split_layer,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nPipeline benchmark completed")
    print(f"split={summary['split_layer']}")
    print(f"throughput={summary['throughput_samples_s']:.3f} samples/s")
    print(f"stage0={summary['stage0_mean_ms']:.3f} ms")
    print(f"stage1={summary['stage1_mean_ms']:.3f} ms")
    print(f"avg_latency={summary['average_microbatch_latency_ms']:.3f} ms")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
