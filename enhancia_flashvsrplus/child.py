"""Isolated conversion child process for one worker job attempt."""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import traceback
from pathlib import Path

from .config import Config
from .control import JobControl

_PATH_FIELDS = frozenset(
    {
        "input_dir",
        "output_dir",
        "state_dir",
        "model_root",
        "grain_dir",
        "cache_dir",
    }
)


def _config_from_json(data: dict) -> Config:
    values = dict(data)
    for name in _PATH_FIELDS:
        if name in values:
            values[name] = Path(values[name])
    return Config(**values)


def run_child(control_fd: int, events_fd: int) -> int:
    control_stream = os.fdopen(
        control_fd, "r", encoding="utf-8", errors="replace"
    )
    events_stream = os.fdopen(events_fd, "w", encoding="utf-8")
    write_lock = threading.Lock()

    def send(message: dict) -> None:
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        with write_lock:
            events_stream.write(line + "\n")
            events_stream.flush()

    try:
        first_line = control_stream.readline()
        if not first_line:
            return 1
        initial = json.loads(first_line)
        config = _config_from_json(initial["config"])
        control = JobControl()

        if threading.current_thread() is threading.main_thread():
            def _handle_signal(_signum, _frame):
                control.request_shutdown()

            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, _handle_signal)

        def read_controls() -> None:
            try:
                for line in control_stream:
                    try:
                        message = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    action = message.get("action")
                    if action == "pause":
                        control.request_pause()
                    elif action == "suspend":
                        control.request_suspend()
                    elif action == "cancel":
                        control.request_cancel()
                    elif action == "shutdown":
                        control.request_shutdown()
            except (OSError, ValueError):
                pass
            finally:
                # The worker parent closed the pipe or exited.
                control.request_shutdown()

        threading.Thread(
            target=read_controls, name="job-control", daemon=True
        ).start()

        from .converter import run_conversion

        def on_progress(percent: int, eta_seconds: int | None) -> None:
            send(
                {
                    "event": "progress",
                    "percent": int(percent),
                    "eta_seconds": eta_seconds,
                }
            )

        try:
            outcome = run_conversion(
                initial["job_id"],
                initial["parameters"],
                config,
                control,
                on_progress,
            )
        except Exception as exc:  # noqa: BLE001
            send({"event": "error", "message": str(exc)})
            traceback.print_exc(file=sys.stderr)
            return 1
        value = getattr(outcome, "value", outcome)
        send({"event": "result", "outcome": str(value)})
        return 0
    finally:
        # Do not close control_stream here: the daemon control reader may be
        # blocked in readline(); process exit closes the descriptor.
        try:
            events_stream.close()
        except OSError:
            pass
