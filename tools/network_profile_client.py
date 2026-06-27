#!/usr/bin/env python3
"""Measure Stage0-to-Stage1 transfer cost for scheduler profiles."""

from __future__ import annotations

import argparse
import json
import math
import socket
import statistics
import time
from pathlib import Path
from typing import List

import numpy as np

from tensor_protocol import recv_packet, send_packet


def parse_int_list(raw: str) -> List[int]:
    values = sorted({int(item.strip()) for item in raw.split(",") if item.strip()})
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"Invalid positive integer list: {raw!r}")
    return values


def percentile(values: List[float], q: float) -> float:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--microbatch-sizes", default="1")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--socket-buffer-mib", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    microbatch_sizes = parse_int_list(args.microbatch_sizes)
    socket_buffer = max(1, args.socket_buffer_mib) * 1024 * 1024
    records = []

    with socket.create_connection((args.server, args.port), timeout=args.timeout) as connection:
        connection.settimeout(args.timeout)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, socket_buffer)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, socket_buffer)

        probe_id = 0
        for microbatch_size in microbatch_sizes:
            hidden_states = np.zeros(
                (microbatch_size, args.sequence_length, args.hidden_size),
                dtype=np.float32,
            )
            attention_mask = np.ones(
                (microbatch_size, args.sequence_length),
                dtype=np.int64,
            )
            arrays = {
                "hidden_states": hidden_states,
                "attention_mask": attention_mask,
            }
            payload_bytes = hidden_states.nbytes + attention_mask.nbytes

            for _ in range(max(0, args.warmup)):
                send_packet(
                    connection,
                    arrays,
                    {"command": "probe", "probe_id": probe_id},
                )
                recv_packet(connection)
                probe_id += 1

            latencies = []
            for _ in range(max(1, args.runs)):
                start = time.perf_counter()
                send_packet(
                    connection,
                    arrays,
                    {"command": "probe", "probe_id": probe_id},
                )
                _, metadata = recv_packet(connection)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                if int(metadata.get("payload_bytes", -1)) != payload_bytes:
                    raise RuntimeError("Remote payload size does not match local payload size.")
                latencies.append(elapsed_ms)
                probe_id += 1

            median_ms = statistics.median(latencies)
            effective_mib_s = (
                payload_bytes / 1024**2 / (median_ms / 1000.0)
                if median_ms > 0
                else 0.0
            )
            record = {
                "microbatch_size": microbatch_size,
                "sequence_length": args.sequence_length,
                "hidden_size": args.hidden_size,
                "payload_bytes": payload_bytes,
                "round_trip_ms": {
                    "mean": statistics.fmean(latencies),
                    "median": median_ms,
                    "p95": percentile(latencies, 0.95),
                    "min": min(latencies),
                    "max": max(latencies),
                    "std": statistics.pstdev(latencies) if len(latencies) > 1 else 0.0,
                    "samples": latencies,
                },
                "effective_upload_mib_s": effective_mib_s,
            }
            records.append(record)
            print(
                f"microbatch={microbatch_size}: payload={payload_bytes / 1024**2:.3f} MiB, "
                f"median RTT={median_ms:.3f} ms, effective={effective_mib_s:.2f} MiB/s",
                flush=True,
            )

        send_packet(connection, {}, {"command": "close"})

    output = {
        "schema_version": 1,
        "server": args.server,
        "port": args.port,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Network profile written to {args.output}")


if __name__ == "__main__":
    main()
