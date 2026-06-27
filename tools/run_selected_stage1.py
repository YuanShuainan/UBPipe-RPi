#!/usr/bin/env python3
"""Start the selected Stage 1 model from selected_config.json."""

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
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    selected = config["selected"]
    model = args.models_dir / selected["stage1_model_name"]
    script = Path(__file__).resolve().parent / "rpi_ubpipe_stage1_server.py"
    command = [
        sys.executable,
        str(script),
        "--model",
        str(model),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--threads",
        str(args.threads),
        "--log_every",
        str(args.log_every),
    ]
    print(
        f"Starting selected Stage 1: split={selected['split_layer']}, model={model}",
        flush=True,
    )
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
