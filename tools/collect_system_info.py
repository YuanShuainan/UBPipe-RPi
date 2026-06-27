#!/usr/bin/env python3
"""Collect reproducibility information from an embedded Linux node."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path


def command_output(command):
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}"


def meminfo():
    result = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, value = line.split(":", 1)
            result[key] = value.strip()
    except OSError:
        pass
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("system_info.json"))
    args = parser.parse_args()

    packages = {}
    for name in ("numpy", "onnxruntime", "torch"):
        try:
            module = __import__(name)
            packages[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            packages[name] = f"not available: {exc}"

    providers = []
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except Exception:
        pass

    info = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "onnxruntime_providers": providers,
        "uname": command_output(["uname", "-a"]),
        "lscpu": command_output(["lscpu"]),
        "ip_brief": command_output(["ip", "-br", "addr"]),
        "ip_route": command_output(["ip", "route"]),
        "meminfo": meminfo(),
        "temperature": command_output(["vcgencmd", "measure_temp"]),
        "throttled": command_output(["vcgencmd", "get_throttled"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
