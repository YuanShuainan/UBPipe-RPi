#!/usr/bin/env python3
"""Small length-prefixed TCP protocol for NumPy tensors."""

import json
import socket
import struct
from typing import Dict, Tuple

import numpy as np

_HEADER_LENGTH = struct.Struct("!Q")
_MAX_HEADER_BYTES = 1024 * 1024
_MAX_TENSOR_BYTES = 2 * 1024 * 1024 * 1024


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(min(remaining, 1024 * 1024))
        if not chunk:
            raise ConnectionError("The peer closed the TCP connection.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_packet(sock: socket.socket, arrays: Dict[str, np.ndarray], metadata=None):
    metadata = {} if metadata is None else dict(metadata)
    descriptors = []
    payloads = []

    for name, array in arrays.items():
        contiguous = np.ascontiguousarray(array)
        descriptors.append(
            {
                "name": name,
                "dtype": contiguous.dtype.str,
                "shape": list(contiguous.shape),
                "nbytes": int(contiguous.nbytes),
            }
        )
        payloads.append(memoryview(contiguous).cast("B"))

    header = json.dumps(
        {"metadata": metadata, "arrays": descriptors},
        separators=(",", ":"),
    ).encode("utf-8")
    if len(header) > _MAX_HEADER_BYTES:
        raise ValueError("Packet header is too large.")

    sock.sendall(_HEADER_LENGTH.pack(len(header)))
    sock.sendall(header)
    for payload in payloads:
        sock.sendall(payload)


def recv_packet(sock: socket.socket) -> Tuple[Dict[str, np.ndarray], dict]:
    header_length = _HEADER_LENGTH.unpack(_recv_exact(sock, _HEADER_LENGTH.size))[0]
    if header_length > _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid packet header length: {header_length}")

    header = json.loads(_recv_exact(sock, header_length).decode("utf-8"))
    arrays = {}
    for descriptor in header.get("arrays", []):
        nbytes = int(descriptor["nbytes"])
        if nbytes < 0 or nbytes > _MAX_TENSOR_BYTES:
            raise ValueError(f"Invalid tensor byte count: {nbytes}")
        raw = _recv_exact(sock, nbytes)
        dtype = np.dtype(descriptor["dtype"])
        shape = tuple(int(value) for value in descriptor["shape"])
        array = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        arrays[descriptor["name"]] = array

    return arrays, dict(header.get("metadata", {}))
