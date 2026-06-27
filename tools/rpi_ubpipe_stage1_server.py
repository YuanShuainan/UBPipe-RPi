#!/usr/bin/env python3
"""Stage 1 server for two-node UBPipe-style ONNX inference.

The server processes microbatches in FIFO order. Node 0 can keep several
microbatches in flight, so Stage 0 for microbatch i+1 overlaps Stage 1 for
microbatch i.
"""

from __future__ import annotations

import argparse
import re
import socket
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from tensor_protocol import recv_packet, send_packet


_SPLIT_RE = re.compile(r"split_(\d+)_stage1\.onnx$")
_PROTOCOL_VERSION = 1


def infer_split_layer(model: Path):
    match = _SPLIT_RE.search(model.name)
    return int(match.group(1)) if match else None


def make_session(model: Path, threads: int) -> ort.InferenceSession:
    if not model.is_file():
        raise FileNotFoundError(f"Stage 1 model not found: {model}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def handle_client(
    connection: socket.socket,
    session: ort.InferenceSession,
    log_every: int,
    expected_split_layer=None,
) -> None:
    peer = connection.getpeername()
    print(f"Client connected: {peer}", flush=True)
    processed = 0

    while True:
        arrays, metadata = recv_packet(connection)
        command = metadata.get("command", "infer")

        if command == "close":
            print(
                f"Client closed: {peer}; processed_microbatches={processed}",
                flush=True,
            )
            return
        if command != "infer":
            raise ValueError(f"Unsupported command: {command}")

        protocol_version = int(metadata.get("protocol_version", _PROTOCOL_VERSION))
        if protocol_version != _PROTOCOL_VERSION:
            raise ValueError(
                f"Protocol version mismatch: client={protocol_version}, "
                f"server={_PROTOCOL_VERSION}."
            )
        client_split = metadata.get("split_layer")
        if (
            expected_split_layer is not None
            and client_split is not None
            and int(client_split) != int(expected_split_layer)
        ):
            raise ValueError(
                "Stage split mismatch: "
                f"client Stage0 split={client_split}, "
                f"server Stage1 split={expected_split_layer}."
            )

        request_id = int(metadata.get("request_id", processed))
        hidden_states = arrays["hidden_states"]
        attention_mask = arrays["attention_mask"]

        start = time.perf_counter()
        prediction_scores, nsp_scores = session.run(
            None,
            {
                "hidden_states": hidden_states,
                "attention_mask": attention_mask,
            },
        )
        server_ms = (time.perf_counter() - start) * 1000.0
        processed += 1

        # Execute the complete MLM and NSP graph for a fair full-model
        # comparison, but return only the small NSP tensor over Wi-Fi.
        send_packet(
            connection,
            {"nsp_scores": nsp_scores},
            {
                "request_id": request_id,
                "server_ms": server_ms,
                "sample_count": int(hidden_states.shape[0]),
                "mlm_shape": list(prediction_scores.shape),
                "mlm_nan": bool(np.isnan(prediction_scores).any()),
                "server_split_layer": expected_split_layer,
                "protocol_version": _PROTOCOL_VERSION,
            },
        )

        if log_every > 0 and processed % log_every == 0:
            print(
                f"Processed {processed} microbatches; "
                f"last_request={request_id}; stage1={server_ms:.3f} ms",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run DeTransformer Stage 1 for UBPipe-style pipelining."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/detransformer_stage1.onnx"),
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--socket_buffer_mib", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--log_every", type=int, default=10)
    args = parser.parse_args()

    expected_split_layer = infer_split_layer(args.model)
    if expected_split_layer is not None:
        print(f"Detected split layer: {expected_split_layer}", flush=True)
    print(f"Loading Stage 1 model: {args.model}", flush=True)
    load_start = time.perf_counter()
    session = make_session(args.model, args.threads)
    print(
        f"Stage 1 model loaded in {(time.perf_counter() - load_start):.3f} s.",
        flush=True,
    )
    print(
        "Inputs:",
        [(item.name, item.shape) for item in session.get_inputs()],
        flush=True,
    )
    print(
        "Outputs:",
        [(item.name, item.shape) for item in session.get_outputs()],
        flush=True,
    )

    socket_buffer = max(1, args.socket_buffer_mib) * 1024 * 1024

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, socket_buffer)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, socket_buffer)
        server.bind((args.host, args.port))
        server.listen(4)
        print(f"Listening on {args.host}:{args.port}", flush=True)

        while True:
            connection, _ = server.accept()
            with connection:
                connection.settimeout(args.timeout)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                connection.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_RCVBUF,
                    socket_buffer,
                )
                connection.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_SNDBUF,
                    socket_buffer,
                )
                try:
                    handle_client(
                        connection,
                        session,
                        args.log_every,
                        expected_split_layer=expected_split_layer,
                    )
                except (ConnectionError, BrokenPipeError, TimeoutError) as exc:
                    print(f"Client connection ended: {exc}", flush=True)
                except Exception as exc:  # Keep the service alive for diagnosis.
                    print(
                        f"Client error: {type(exc).__name__}: {exc}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
