#!/usr/bin/env python3
"""Start, stop or inspect the Stage 1 server on the worker Raspberry Pi.

The manager keeps a PID file and verifies the process command line before
sending signals, which is safer than a broad ``pkill -f`` during SSH-driven
experiments.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def process_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return ""


def load_state(pid_file: Path) -> dict:
    if not pid_file.is_file():
        return {}
    try:
        return json.loads(pid_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def stop_server(pid_file: Path, timeout: float = 10.0) -> bool:
    state = load_state(pid_file)
    pid = int(state.get("pid", 0))
    if pid <= 0 or not pid_is_alive(pid):
        pid_file.unlink(missing_ok=True)
        print("Stage 1 server is not running.")
        return False

    cmdline = process_cmdline(pid)
    if "rpi_ubpipe_stage1_server.py" not in cmdline:
        raise RuntimeError(
            f"Refusing to stop PID {pid}: it is not the recorded Stage 1 server. "
            f"cmdline={cmdline!r}"
        )

    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        pid_file.unlink(missing_ok=True)
        return False

    deadline = time.time() + timeout
    while time.time() < deadline:
        if not pid_is_alive(pid):
            pid_file.unlink(missing_ok=True)
            print(f"Stopped Stage 1 server PID {pid}.")
            return True
        time.sleep(0.2)

    os.killpg(pid, signal.SIGKILL)
    pid_file.unlink(missing_ok=True)
    print(f"Force-stopped Stage 1 server PID {pid}.")
    return True


def wait_for_port(host: str, port: int, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Stage 1 server exited with code {process.returncode}.")
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError(f"Stage 1 server did not listen on {host}:{port} within {timeout}s.")


def start_server(args: argparse.Namespace) -> None:
    stop_server(args.pid_file, timeout=args.stop_timeout)
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    if not args.server_script.is_file():
        raise FileNotFoundError(args.server_script)

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    model_path = args.model.resolve()
    server_script = args.server_script.resolve()
    command = [
        sys.executable,
        str(server_script),
        "--model",
        str(model_path),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--threads",
        str(args.threads),
        "--log_every",
        str(args.log_every),
    ]
    log_handle = args.log_file.open("a", encoding="utf-8")
    process = subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        cwd=str(server_script.parent),
    )
    state = {
        "pid": process.pid,
        "model": str(model_path),
        "port": args.port,
        "command": command,
        "log_file": str(args.log_file.resolve()),
        "started_at_unix": time.time(),
    }
    args.pid_file.parent.mkdir(parents=True, exist_ok=True)
    args.pid_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    try:
        wait_for_port("127.0.0.1", args.port, process, args.start_timeout)
    except Exception:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        args.pid_file.unlink(missing_ok=True)
        raise
    print(f"Started Stage 1 server PID {process.pid}: {args.model}")


def show_status(pid_file: Path) -> None:
    state = load_state(pid_file)
    pid = int(state.get("pid", 0))
    state["alive"] = bool(pid > 0 and pid_is_alive(pid))
    if pid > 0:
        state["cmdline"] = process_cmdline(pid)
    print(json.dumps(state, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "stop", "status"])
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--server-script",
        type=Path,
        default=Path(__file__).resolve().parent / "rpi_ubpipe_stage1_server.py",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--pid-file", type=Path, default=Path("run/stage1.pid.json"))
    parser.add_argument("--log-file", type=Path, default=Path("run/stage1.log"))
    parser.add_argument("--start-timeout", type=float, default=60.0)
    parser.add_argument("--stop-timeout", type=float, default=10.0)
    args = parser.parse_args()

    if args.action == "start":
        if args.model is None:
            raise ValueError("--model is required for start.")
        start_server(args)
    elif args.action == "stop":
        stop_server(args.pid_file, timeout=args.stop_timeout)
    else:
        show_status(args.pid_file)


if __name__ == "__main__":
    main()
