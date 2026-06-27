#!/usr/bin/env python3
"""Run the selected Stage 0 pipeline configuration."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("selected_config.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/candidates"))
    parser.add_argument("--server", required=True)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--total-samples", type=int, default=100)
    parser.add_argument("--warmup-microbatches", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    selected = config["selected"]
    model = args.models_dir / selected["stage0_model_name"]
    script = Path(__file__).resolve().parent / "rpi_ubpipe_stage0_client.py"
    command = [
        sys.executable,
        str(script),
        "--model",
        str(model),
        "--server",
        args.server,
        "--port",
        str(args.port),
        "--sequence_length",
        str(args.sequence_length),
        "--total_samples",
        str(args.total_samples),
        "--microbatch_size",
        str(selected["microbatch_size"]),
        "--max_inflight",
        str(selected["recommended_max_inflight"]),
        "--warmup_microbatches",
        str(args.warmup_microbatches),
        "--threads",
        str(args.threads),
        "--seed",
        str(args.seed),
    ]
    print(
        "Running selected UBPipe configuration: "
        f"split={selected['split_layer']}, microbatch={selected['microbatch_size']}, "
        f"max_inflight={selected['recommended_max_inflight']}",
        flush=True,
    )
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
