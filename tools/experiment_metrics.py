#!/usr/bin/env python3
"""Shared metric helpers for UBPipe-RPi experiments."""

from __future__ import annotations

import resource
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def build_pipeline_summary(
    records,
    elapsed_seconds: float,
    *,
    model: Optional[Path],
    server: str,
    port: int,
    sequence_length: int,
    microbatch_size: int,
    max_inflight: int,
    split_layer: Optional[int],
) -> dict:
    total_samples = sum(record.sample_count for record in records)
    throughput = total_samples / elapsed_seconds if elapsed_seconds > 0 else 0.0
    stage0_avg = mean(record.stage0_ms for record in records)
    send_avg = mean(record.send_ms for record in records)
    stage1_avg = mean(record.stage1_ms for record in records)
    latencies = [
        (record.completion_time - record.start_time) * 1000.0
        for record in records
    ]
    first_result_ms = latencies[0] if latencies else 0.0
    average_latency_ms = mean(latencies)
    transfer_mib = mean(record.transfer_bytes / 1024**2 for record in records)
    nsp_outputs = [
        record.nsp_scores for record in records if record.nsp_scores is not None
    ]
    nsp = (
        np.concatenate(nsp_outputs, axis=0)
        if nsp_outputs
        else np.empty((0, 2), dtype=np.float32)
    )
    estimated_interval_ms = max(stage0_avg, send_avg + stage1_avg)
    estimated_upper_bound = (
        microbatch_size * 1000.0 / estimated_interval_ms
        if estimated_interval_ms > 0
        else 0.0
    )
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "schema_version": 1,
        "model": str(model) if model is not None else None,
        "split_layer": split_layer,
        "server": server,
        "port": port,
        "sequence_length": sequence_length,
        "microbatch_size": microbatch_size,
        "microbatch_count": len(records),
        "max_inflight": max_inflight,
        "processed_samples": total_samples,
        "average_hidden_transfer_mib": transfer_mib,
        "stage0_mean_ms": stage0_avg,
        "client_send_mean_ms": send_avg,
        "stage1_mean_ms": stage1_avg,
        "first_result_ms": first_result_ms,
        "average_microbatch_latency_ms": average_latency_ms,
        "pipeline_wall_ms": elapsed_seconds * 1000.0,
        "throughput_samples_s": throughput,
        "estimated_upper_bound_samples_s": estimated_upper_bound,
        "pipeline_efficiency": (
            throughput / estimated_upper_bound if estimated_upper_bound > 0 else 0.0
        ),
        "peak_client_rss_mib": peak_rss_mib,
        "nsp_shape": list(nsp.shape),
        "nsp_contains_nan": bool(np.isnan(nsp).any()),
        "first_nsp_logits": nsp[0].tolist() if nsp.size else None,
        "last_nsp_logits": nsp[-1].tolist() if nsp.size else None,
    }
