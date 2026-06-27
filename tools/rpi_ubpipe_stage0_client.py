#!/usr/bin/env python3
"""Stage 0 client implementing a true two-stage microbatch pipeline.

Three activities run concurrently:
1. The main thread executes Stage 0 for the next microbatch.
2. A sender thread transfers completed hidden states to node 1.
3. A receiver thread collects Stage 1 results from node 1.

This removes the request-by-request wait found in the sequential baseline.
"""

from __future__ import annotations

import argparse
import math
import queue
import resource
import re
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from tensor_protocol import recv_packet, send_packet


_SPLIT_RE = re.compile(r"split_(\d+)_stage0\.onnx$")
_PROTOCOL_VERSION = 1


def infer_split_layer(model: Path) -> Optional[int]:
    match = _SPLIT_RE.search(model.name)
    return int(match.group(1)) if match else None


@dataclass
class MicrobatchRecord:
    request_id: int
    sample_count: int
    start_time: float = 0.0
    stage0_ms: float = 0.0
    send_ms: float = 0.0
    completion_time: float = 0.0
    stage1_ms: float = 0.0
    transfer_bytes: int = 0
    nsp_scores: Optional[np.ndarray] = None


def make_session(model: Path, threads: int) -> ort.InferenceSession:
    if not model.is_file():
        raise FileNotFoundError(f"Stage 0 model not found: {model}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def build_microbatches(
    total_samples: int,
    microbatch_size: int,
    sequence_length: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if total_samples <= 0:
        raise ValueError("total_samples must be positive.")
    if microbatch_size <= 0:
        raise ValueError("microbatch_size must be positive.")

    rng = np.random.default_rng(seed)
    input_ids = rng.integers(
        0,
        30528,
        size=(total_samples, sequence_length),
        dtype=np.int64,
    )
    token_type_ids = np.zeros_like(input_ids, dtype=np.int64)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)

    microbatches = []
    for start in range(0, total_samples, microbatch_size):
        end = min(start + microbatch_size, total_samples)
        microbatches.append(
            (
                input_ids[start:end],
                token_type_ids[start:end],
                attention_mask[start:end],
            )
        )
    return microbatches


def raise_thread_error(errors: "queue.Queue[BaseException]") -> None:
    try:
        error = errors.get_nowait()
    except queue.Empty:
        return
    raise RuntimeError("A pipeline worker thread failed.") from error


def acquire_slot(
    semaphore: threading.BoundedSemaphore,
    errors: "queue.Queue[BaseException]",
) -> None:
    while not semaphore.acquire(timeout=0.5):
        raise_thread_error(errors)


def run_pipeline_phase(
    session: ort.InferenceSession,
    server: str,
    port: int,
    microbatches: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_inflight: int,
    timeout: float,
    socket_buffer_mib: int,
    split_layer: Optional[int] = None,
) -> Tuple[List[MicrobatchRecord], float]:
    if not microbatches:
        raise ValueError("No microbatches were provided.")

    records: Dict[int, MicrobatchRecord] = {
        request_id: MicrobatchRecord(
            request_id=request_id,
            sample_count=int(batch[0].shape[0]),
        )
        for request_id, batch in enumerate(microbatches)
    }
    record_lock = threading.Lock()
    errors: "queue.Queue[BaseException]" = queue.Queue()
    send_queue: "queue.Queue[Optional[Tuple[int, np.ndarray, np.ndarray]]]" = (
        queue.Queue(maxsize=max(1, max_inflight))
    )
    inflight = threading.BoundedSemaphore(max(1, max_inflight))
    socket_buffer = max(1, socket_buffer_mib) * 1024 * 1024

    with socket.create_connection((server, port), timeout=timeout) as connection:
        connection.settimeout(timeout)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, socket_buffer)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, socket_buffer)

        def sender_worker() -> None:
            try:
                while True:
                    item = send_queue.get()
                    if item is None:
                        send_packet(connection, {}, {"command": "close"})
                        return

                    request_id, hidden_states, attention_mask = item
                    send_start = time.perf_counter()
                    request_metadata = {
                        "command": "infer",
                        "protocol_version": _PROTOCOL_VERSION,
                        "request_id": request_id,
                        "sample_count": int(hidden_states.shape[0]),
                    }
                    if split_layer is not None:
                        request_metadata["split_layer"] = int(split_layer)
                    send_packet(
                        connection,
                        {
                            "hidden_states": hidden_states,
                            "attention_mask": attention_mask,
                        },
                        request_metadata,
                    )
                    send_ms = (time.perf_counter() - send_start) * 1000.0
                    with record_lock:
                        record = records[request_id]
                        record.send_ms = send_ms
                        record.transfer_bytes = (
                            int(hidden_states.nbytes)
                            + int(attention_mask.nbytes)
                        )
            except BaseException as exc:
                errors.put(exc)
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        def receiver_worker() -> None:
            try:
                for response_index in range(len(microbatches)):
                    arrays, metadata = recv_packet(connection)
                    request_id = int(
                        metadata.get("request_id", response_index)
                    )
                    server_split = metadata.get("server_split_layer")
                    if (
                        split_layer is not None
                        and server_split is not None
                        and int(server_split) != int(split_layer)
                    ):
                        raise RuntimeError(
                            "Stage split mismatch: "
                            f"client Stage0 split={split_layer}, "
                            f"server Stage1 split={server_split}."
                        )
                    completion_time = time.perf_counter()
                    with record_lock:
                        record = records[request_id]
                        record.completion_time = completion_time
                        record.stage1_ms = float(metadata["server_ms"])
                        record.nsp_scores = arrays["nsp_scores"]
                    inflight.release()
            except BaseException as exc:
                errors.put(exc)
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        sender = threading.Thread(
            target=sender_worker,
            name="ubpipe-sender",
            daemon=True,
        )
        receiver = threading.Thread(
            target=receiver_worker,
            name="ubpipe-receiver",
            daemon=True,
        )
        sender.start()
        receiver.start()

        phase_start = time.perf_counter()
        for request_id, (input_ids, token_type_ids, attention_mask) in enumerate(
            microbatches
        ):
            acquire_slot(inflight, errors)
            raise_thread_error(errors)

            stage0_start = time.perf_counter()
            hidden_states = session.run(
                None,
                {
                    "input_ids": input_ids,
                    "token_type_ids": token_type_ids,
                    "attention_mask": attention_mask,
                },
            )[0]
            stage0_ms = (time.perf_counter() - stage0_start) * 1000.0

            with record_lock:
                record = records[request_id]
                record.start_time = stage0_start
                record.stage0_ms = stage0_ms

            send_queue.put((request_id, hidden_states, attention_mask))

        send_queue.put(None)
        sender.join(timeout=timeout)
        receiver.join(timeout=timeout)
        phase_end = time.perf_counter()

        if sender.is_alive() or receiver.is_alive():
            raise TimeoutError("Pipeline threads did not finish before timeout.")
        raise_thread_error(errors)

    ordered_records = [records[index] for index in range(len(microbatches))]
    return ordered_records, phase_end - phase_start


def mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def print_summary(
    records: List[MicrobatchRecord],
    elapsed_seconds: float,
    sequence_length: int,
    microbatch_size: int,
    max_inflight: int,
    server: str,
    port: int,
) -> None:
    total_samples = sum(record.sample_count for record in records)
    throughput = total_samples / elapsed_seconds
    stage0_avg = mean([record.stage0_ms for record in records])
    send_avg = mean([record.send_ms for record in records])
    stage1_avg = mean([record.stage1_ms for record in records])
    microbatch_latencies = [
        (record.completion_time - record.start_time) * 1000.0
        for record in records
    ]
    average_microbatch_latency = mean(microbatch_latencies)
    first_result_ms = (
        records[0].completion_time - records[0].start_time
    ) * 1000.0
    transfer_mib = mean(
        [record.transfer_bytes / 1024**2 for record in records]
    )
    nsp_outputs = [
        record.nsp_scores
        for record in records
        if record.nsp_scores is not None
    ]
    concatenated_nsp = (
        np.concatenate(nsp_outputs, axis=0)
        if nsp_outputs
        else np.empty((0, 2), dtype=np.float32)
    )

    # Stage 1 cannot start until a microbatch has been transferred. This is a
    # useful approximation of the steady-state bottleneck, not a replacement
    # for the measured wall-clock throughput.
    estimated_interval_ms = max(stage0_avg, send_avg + stage1_avg)
    estimated_upper_bound = (
        microbatch_size * 1000.0 / estimated_interval_ms
        if estimated_interval_ms > 0
        else 0.0
    )
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print("\n" + "=" * 64)
    print("UBPipe two-node ONNX pipeline completed")
    print(f"Node 1: {server}:{port}")
    print(f"Sequence length: {sequence_length}")
    print(f"Microbatch size: {microbatch_size}")
    print(f"Microbatch count: {len(records)}")
    print(f"Maximum in-flight microbatches: {max_inflight}")
    print(f"Processed samples: {total_samples}")
    print(f"Average hidden transfer: {transfer_mib:.3f} MiB/microbatch")
    print(f"Average Stage 0 compute: {stage0_avg:.3f} ms")
    print(f"Average client send time: {send_avg:.3f} ms")
    print(f"Average Stage 1 compute: {stage1_avg:.3f} ms")
    print(f"First-result latency: {first_result_ms:.3f} ms")
    print(f"Average microbatch latency: {average_microbatch_latency:.3f} ms")
    print(f"Pipeline wall time: {elapsed_seconds * 1000.0:.3f} ms")
    print(f"Measured pipeline throughput: {throughput:.3f} samples/s")
    print(
        "Estimated steady-state upper bound: "
        f"{estimated_upper_bound:.3f} samples/s"
    )
    print(f"Peak client RSS: {peak_rss_mib:.1f} MiB")
    print("NSP shape:", concatenated_nsp.shape)
    print("NSP contains NaN:", bool(np.isnan(concatenated_nsp).any()))
    if concatenated_nsp.size:
        print("First NSP logits:", concatenated_nsp[0].tolist())
        print("Last NSP logits:", concatenated_nsp[-1].tolist())
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a true two-stage UBPipe-style ONNX pipeline."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/detransformer_stage0.onnx"),
    )
    parser.add_argument("--server", required=True)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--sequence_length", type=int, default=128)
    parser.add_argument("--total_samples", type=int, default=16)
    parser.add_argument("--microbatch_size", type=int, default=1)
    parser.add_argument("--max_inflight", type=int, default=4)
    parser.add_argument("--warmup_microbatches", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--socket_buffer_mib", type=int, default=8)
    args = parser.parse_args()

    if args.sequence_length <= 0 or args.sequence_length > 512:
        raise ValueError("sequence_length must be in [1, 512].")
    if args.max_inflight < 2:
        print(
            "Warning: max_inflight < 2 disables meaningful stage overlap.",
            flush=True,
        )

    split_layer = infer_split_layer(args.model)
    if split_layer is not None:
        print(f"Detected split layer: {split_layer}", flush=True)
    print(f"Loading Stage 0 model: {args.model}", flush=True)
    load_start = time.perf_counter()
    session = make_session(args.model, args.threads)
    print(
        f"Stage 0 model loaded in {(time.perf_counter() - load_start):.3f} s.",
        flush=True,
    )

    if args.warmup_microbatches > 0:
        warmup_samples = args.warmup_microbatches * args.microbatch_size
        warmup_batches = build_microbatches(
            total_samples=warmup_samples,
            microbatch_size=args.microbatch_size,
            sequence_length=args.sequence_length,
            seed=args.seed + 100000,
        )
        print(
            f"Running {len(warmup_batches)} warm-up microbatches...",
            flush=True,
        )
        run_pipeline_phase(
            session=session,
            server=args.server,
            port=args.port,
            microbatches=warmup_batches,
            max_inflight=args.max_inflight,
            timeout=args.timeout,
            socket_buffer_mib=args.socket_buffer_mib,
            split_layer=split_layer,
        )

    measured_batches = build_microbatches(
        total_samples=args.total_samples,
        microbatch_size=args.microbatch_size,
        sequence_length=args.sequence_length,
        seed=args.seed,
    )
    if len(measured_batches) < 2:
        print(
            "Warning: only one microbatch was created; throughput will be "
            "equivalent to sequential execution.",
            flush=True,
        )

    print(
        f"Running {len(measured_batches)} measured microbatches "
        f"({args.total_samples} samples)...",
        flush=True,
    )
    records, elapsed = run_pipeline_phase(
        session=session,
        server=args.server,
        port=args.port,
        microbatches=measured_batches,
        max_inflight=args.max_inflight,
        timeout=args.timeout,
        socket_buffer_mib=args.socket_buffer_mib,
        split_layer=split_layer,
    )
    print_summary(
        records=records,
        elapsed_seconds=elapsed,
        sequence_length=args.sequence_length,
        microbatch_size=args.microbatch_size,
        max_inflight=args.max_inflight,
        server=args.server,
        port=args.port,
    )


if __name__ == "__main__":
    main()
