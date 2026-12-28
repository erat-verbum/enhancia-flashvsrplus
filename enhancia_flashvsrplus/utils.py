"""Small filesystem, hashing, subprocess and time helpers."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .errors import ChunkAborted


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)
        raise


def write_json_atomic(path: Path, data) -> None:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    write_bytes_atomic(path, text.encode("utf-8"))


def read_json(path: Path, default=None):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def write_text_atomic(path: Path, text: str) -> None:
    write_bytes_atomic(path, text.encode("utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        with contextlib.suppress(Exception):
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)


def run_process(
    cmd: list[str],
    *,
    control=None,
    allowed_codes: tuple[int, ...] = (0,),
    merge_stderr: bool = True,
    description: str | None = None,
    timeout: float | None = None,
    binary: bool = False,
) -> tuple[int, str | bytes, str]:
    """Run a subprocess while honoring cooperative abort flags."""
    label = description or (Path(cmd[0]).name if cmd else "command")
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen(
            cmd,
            stdout=stdout,
            stderr=subprocess.STDOUT if merge_stderr else stderr,
        )
        deadline = time.monotonic() + timeout if timeout is not None else None
        while proc.poll() is None:
            if control is not None and control.abort_requested:
                _terminate_process(proc)
                raise ChunkAborted()
            if deadline is not None and time.monotonic() > deadline:
                _terminate_process(proc)
                raise RuntimeError(f"{label} timed out after {timeout:g}s")
            time.sleep(0.05)
        rc = proc.returncode
        stdout.seek(0)
        out_bytes = stdout.read()
        out_value = out_bytes if binary else out_bytes.decode(errors="replace")
        stderr_text = ""
        if not merge_stderr:
            stderr.seek(0)
            stderr_text = stderr.read().decode(errors="replace")
    if rc not in allowed_codes:
        detail = (
            out_value.decode(errors="replace") if binary else out_value
        ) if merge_stderr else stderr_text
        raise RuntimeError(f"{label} failed (exit {rc}):\n{detail[-4000:]}")
    return rc, out_value, stderr_text


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _unlink_source_best_effort(path: Path) -> None:
    with contextlib.suppress(OSError):
        os.unlink(path)


def publish_file(source: Path, destination: Path, *, control=None) -> None:
    """Atomically expose a finished file without ever overwriting one.

    ``source`` may live on another filesystem (for example ``/state``). A
    staging copy is made beside the destination, then hard-linked into place:
    ``link`` fails if the destination already exists and never exposes a
    partially copied file.
    """
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if control is not None and control.stop_requested:
        raise ChunkAborted()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"output already exists: {destination}")
    try:
        _fsync_file(source)
        os.link(source, destination)
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise FileExistsError(f"output already exists: {destination}") from exc
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
            raise
    else:
        _fsync_directory(destination.parent)
        _unlink_source_best_effort(source)
        return
    staging = destination.parent / (
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    published = False
    try:
        with open(source, "rb") as src, open(staging, "wb") as dst:
            while True:
                chunk = src.read(4 * 1024 * 1024)
                if not chunk:
                    break
                if control is not None and control.stop_requested:
                    raise ChunkAborted()
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        if control is not None and control.stop_requested:
            raise ChunkAborted()
        try:
            os.link(staging, destination)
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                raise FileExistsError(f"output already exists: {destination}") from exc
            raise
        published = True
        _fsync_directory(destination.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            staging.unlink()
    if published:
        _unlink_source_best_effort(source)


def remove_path(path: Path) -> None:
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
