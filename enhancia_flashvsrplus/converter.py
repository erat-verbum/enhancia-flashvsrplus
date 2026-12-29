"""Worker adapter: in-process engine conversion or isolated child process."""
from __future__ import annotations

import dataclasses
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

from .config import Config, checkpoint_dir_for, work_dir_for
from .control import JobControl
from .outcomes import RunOutcome

__all__ = ["RunOutcome", "run_conversion", "run_conversion_isolated"]

_ABORT_GRACE_SECONDS = 15.0
_TERM_GRACE_SECONDS = 5.0
_REAP_SECONDS = 10.0
_CONTROL_POLL_SECONDS = 0.05


def run_conversion(job_id, parameters, config: Config, control, on_progress) -> RunOutcome:
    """Run one conversion attempt in the current process (used by the child)."""
    from .jobspec import resolve_submission
    from .pipeline import upscale_mkv

    resolved = resolve_submission(parameters, config, check_existing=False)
    result = upscale_mkv(
        resolved.input_path,
        resolved.output_path,
        resolved.options,
        checkpoint_dir=checkpoint_dir_for(config, job_id),
        work_dir=work_dir_for(config, job_id),
        model_root=config.model_root,
        grain_dir=config.grain_dir,
        device=config.device,
        chunk_seconds=config.chunk_seconds,
        lead_in_frames=config.lead_in_frames,
        control=control,
        on_progress=on_progress,
    )
    return result.outcome


def _worker_command(control_fd: int, events_fd: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "enhancia_flashvsrplus",
        "_job",
        str(control_fd),
        str(events_fd),
    ]


def _config_to_json(config: Config) -> dict:
    data = {}
    for field in dataclasses.fields(config):
        value = getattr(config, field.name)
        data[field.name] = str(value) if isinstance(value, Path) else value
    return data


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _write_json_line(fd: int, message: dict) -> None:
    payload = (
        json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    _write_all(fd, payload)


def _signal_group(process: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError):
        try:
            process.send_signal(sig)
        except OSError:
            pass


def _terminate_group(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=_TERM_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        _signal_group(process, signal.SIGKILL)
        process.wait()


def _forward_controls(fd: int, control: JobControl, sent: set[str]) -> None:
    for action, requested in (
        ("pause", control.pause_requested),
        ("suspend", control.suspend_requested),
        ("cancel", control.cancel_requested),
        ("shutdown", control.shutdown_requested),
    ):
        if requested and action not in sent:
            try:
                _write_json_line(fd, {"action": action})
            except OSError:
                pass
            sent.add(action)


def run_conversion_isolated(
    job_id, parameters, config: Config, control, on_progress
) -> RunOutcome:
    """Run one conversion attempt in a disposable child process.

    The parent worker only relays control/progress and waits for the child to
    exit, so all model memory, CUDA context and encoder subprocesses disappear
    before the job state is finalized.
    """
    if control.stop_requested:
        return RunOutcome.STOPPED

    control_read = control_write = event_read = event_write = None
    process = None
    try:
        control_read, control_write = os.pipe()
        event_read, event_write = os.pipe()
        process = subprocess.Popen(
            _worker_command(control_read, event_write),
            stdin=subprocess.DEVNULL,
            pass_fds=(control_read, event_write),
            close_fds=True,
            start_new_session=True,
        )
        os.close(control_read)
        control_read = None
        os.close(event_write)
        event_write = None

        try:
            _write_json_line(
                control_write,
                {
                    "job_id": job_id,
                    "parameters": parameters,
                    "config": _config_to_json(config),
                },
            )
        except OSError:
            pass

        sent: set[str] = set()
        result: str | None = None
        error: str | None = None
        buffer = b""
        forced_stop = False
        abort_since: float | None = None
        term_sent_at: float | None = None

        while True:
            _forward_controls(control_write, control, sent)
            if (
                control.abort_requested
                and process.poll() is None
                and ("cancel" in sent or "shutdown" in sent)
            ):
                now = time.monotonic()
                if abort_since is None:
                    abort_since = now
                elif term_sent_at is None:
                    if now - abort_since >= _ABORT_GRACE_SECONDS:
                        _signal_group(process, signal.SIGTERM)
                        term_sent_at = now
                elif now - term_sent_at >= _TERM_GRACE_SECONDS:
                    _signal_group(process, signal.SIGKILL)
                    forced_stop = True

            try:
                ready, _, _ = select.select([event_read], [], [], _CONTROL_POLL_SECONDS)
            except InterruptedError:
                continue
            if not ready:
                continue
            chunk = os.read(event_read, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError("invalid event from job worker") from exc
                event = message.get("event")
                if event == "progress":
                    on_progress(
                        int(message["percent"]), message.get("eta_seconds")
                    )
                elif event == "result":
                    result = str(message.get("outcome"))
                elif event == "error":
                    error = str(message.get("message", "job worker failed"))
                else:
                    raise RuntimeError(
                        f"unknown event from job worker: {event!r}"
                    )

        try:
            returncode = process.wait(timeout=_REAP_SECONDS)
        except subprocess.TimeoutExpired:
            _terminate_group(process)
            forced_stop = True
            returncode = process.returncode

        if forced_stop and result is None and error is None:
            return RunOutcome.STOPPED
        if error is not None:
            raise RuntimeError(error)
        if result is not None:
            try:
                return RunOutcome(result)
            except ValueError as exc:
                raise RuntimeError(
                    f"job worker returned invalid outcome: {result!r}"
                ) from exc
        if control.abort_requested:
            return RunOutcome.STOPPED
        raise RuntimeError(
            f"job worker exited unexpectedly with exit code {returncode}"
        )
    finally:
        for fd in (control_read, control_write, event_read, event_write):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if process is not None:
            if process.poll() is None:
                _terminate_group(process)
            else:
                process.wait()
