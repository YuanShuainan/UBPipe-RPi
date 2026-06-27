#!/usr/bin/env python3
"""Network profiling server for UBPipe scheduler.

Receives hidden-state-shaped tensors and returns a tiny acknowledgement. The
measured round trip includes NumPy serialization, TCP transfer, remote packet
parsing, and the acknowledgement path.
"""

from __future__ import annotations

import argparse
import socket
import time

from tensor_protocol import recv_packet, send_packet


def handle_client(connection: socket.socket) -> None:
    peer = connection.getpeername()
    print(f"Network profiler connected: {peer}", flush=True)
    count = 0
    while True:
        arrays, metadata = recv_packet(connection)
        command = metadata.get("command", "probe")
        if command == "close":
            print(f"Network profiler closed: {peer}; probes={count}", flush=True)
            return
        if command != "probe":
            raise ValueError(f"Unsupported command: {command}")

        payload_bytes = sum(int(array.nbytes) for array in arrays.values())
        count += 1
        send_packet(
            connection,
            {},
            {
                "command": "ack",
                "probe_id": int(metadata.get("probe_id", count - 1)),
                "payload_bytes": payload_bytes,
                "server_received_ns": time.time_ns(),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--socket-buffer-mib", type=int, default=8)
    args = parser.parse_args()

    socket_buffer = max(1, args.socket_buffer_mib) * 1024 * 1024
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, socket_buffer)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, socket_buffer)
        server.bind((args.host, args.port))
        server.listen(4)
        print(f"Network profile server listening on {args.host}:{args.port}", flush=True)

        while True:
            connection, _ = server.accept()
            with connection:
                connection.settimeout(args.timeout)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, socket_buffer)
                connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, socket_buffer)
                try:
                    handle_client(connection)
                except (ConnectionError, BrokenPipeError, TimeoutError) as exc:
                    print(f"Network profile connection ended: {exc}", flush=True)
                except Exception as exc:
                    print(f"Network profile error: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
