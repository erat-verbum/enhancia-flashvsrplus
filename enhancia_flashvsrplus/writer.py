"""Streaming RGB -> AV1 writer for one resumable chunk."""
from __future__ import annotations

import queue
import shutil
import subprocess
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

from .errors import ChunkAborted
from .media import Layout
from .progress import TimelineUI


class AV1Writer:
    """Pipe one resumable chunk's RGB48 model output into AV1 asynchronously.

    ffmpeg preprocesses RGB48LE to 10-bit YUV Y4M; the pinned SvtAv1EncApp
    encodes with the fixed worker settings (and optional FGS grain table);
    ffmpeg remuxes the IVF stream into the chunk Matroska file.
    """

    accepts_cuda_chunks = True

    def __init__(
        self,
        output_path: Path,
        layout: Layout,
        fps: Fraction,
        ui: TimelineUI,
        *,
        skip_frames: int = 0,
        progress_base: int = 0,
        label: str = "",
        grain_table: Path | None = None,
        abort_check=None,
    ) -> None:
        self.output_path = Path(output_path)
        self.layout = layout
        self.fps = fps
        self.fps_text = f"{fps.numerator}/{fps.denominator}"
        self.ui = ui
        self.grain_table = Path(grain_table) if grain_table is not None else None
        self.abort_check = abort_check
        self.proc: subprocess.Popen | None = None
        self.procs: list[subprocess.Popen] = []
        self.stderr_logs: list[tuple[str, object]] = []
        self.seen_frames = 0
        self.total_frames = 0
        self.skip_frames = max(int(skip_frames), 0)
        self.progress_base = int(progress_base)
        self.label = label
        self.queue: queue.Queue = queue.Queue(maxsize=4)
        self._free_payloads: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        self._aborted = False
        self._closed = False
        self.thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.thread.start()

    def _new_stderr(self, label: str):
        handle = tempfile.TemporaryFile()
        self.stderr_logs.append((label, handle))
        return handle

    def _commands(self) -> tuple[list[str], list[str], list[str]]:
        prep_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "rgb48le",
            "-s", f"{self.layout.model_w}x{self.layout.model_h}",
            "-r", self.fps_text, "-i", "-", "-an",
            "-vf", self.layout.vf_chain,
            "-pix_fmt", "yuv420p10le",
            "-f", "yuv4mpegpipe", "-strict", "-1", "-",
        ]
        svt_cmd = [
            "SvtAv1EncApp", "-i", "stdin",
            "--input-depth", "10", "--color-format", "1",
            "--preset", "3", "--crf", "32", "--tune", "0",
            "--enable-variance-boost", "1",
            "--fps-num", str(self.fps.numerator),
            "--fps-denom", str(self.fps.denominator),
            "--color-primaries", "1", "--transfer-characteristics", "1",
            "--matrix-coefficients", "1", "--color-range", "0",
        ]
        if self.grain_table is not None:
            svt_cmd += [
                "--film-grain", "1", "--fgs-table", str(self.grain_table),
            ]
        svt_cmd += ["--progress", "0", "-b", "-"]
        mux_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "ivf", "-i", "-", "-c", "copy", "-f", "matroska",
            str(self.output_path),
        ]
        return prep_cmd, svt_cmd, mux_cmd

    def _start(self) -> None:
        if shutil.which("SvtAv1EncApp") is None:
            raise RuntimeError(
                "SvtAv1EncApp not found on PATH (required for AV1 encoding)"
            )
        prep_cmd, svt_cmd, mux_cmd = self._commands()
        prep = enc = mux = None
        try:
            prep = subprocess.Popen(
                prep_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._new_stderr("ffmpeg/prep"),
            )
            enc = subprocess.Popen(
                svt_cmd, stdin=prep.stdout, stdout=subprocess.PIPE,
                stderr=self._new_stderr("SvtAv1EncApp"),
            )
            if prep.stdout is not None:
                prep.stdout.close()
            mux = subprocess.Popen(
                mux_cmd, stdin=enc.stdout, stdout=subprocess.DEVNULL,
                stderr=self._new_stderr("ffmpeg/mux"),
            )
            if enc.stdout is not None:
                enc.stdout.close()
        except BaseException:
            for proc in (prep, enc, mux):
                if proc is not None:
                    try:
                        if proc.poll() is None:
                            proc.terminate()
                    except Exception:
                        pass
            for proc in (prep, enc):
                if proc is not None and proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                if proc is not None and proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
            for proc in (prep, enc, mux):
                if proc is not None:
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
            self._close_logs()
            raise
        self.proc = prep
        self.procs = [prep, enc, mux]

    def _stderr_text(self) -> str:
        parts: list[str] = []
        for label, handle in self.stderr_logs:
            try:
                handle.seek(0)
                text = handle.read().decode(errors="replace")[-3000:]
                if text.strip():
                    parts.append(f"[{label}]\n{text}")
            except Exception:
                pass
        return "\n".join(parts)[-4000:]

    def _close_logs(self) -> None:
        for _, handle in self.stderr_logs:
            try:
                handle.close()
            except Exception:
                pass
        self.stderr_logs = []

    def _set_error(self, exc: BaseException) -> None:
        if self.error is None:
            self.error = exc

    def _writer_loop(self) -> None:
        try:
            import numpy as np
        except Exception:
            np = None
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    break
                if self.stop_event.is_set():
                    break
                payload, frames = item
                if self.proc is None:
                    self._start()
                try:
                    if np is not None and hasattr(payload, "numpy"):
                        arr = payload.numpy()
                        if arr.dtype.byteorder == ">":
                            arr = arr.byteswap()
                        data = arr.view(np.uint8).reshape(-1)
                    else:
                        data = payload
                    assert self.proc is not None and self.proc.stdin is not None
                    self.proc.stdin.write(data)
                except (BrokenPipeError, OSError) as exc:
                    raise RuntimeError(
                        f"AV1 encoder pipe closed: {self._stderr_text()}"
                    ) from exc
                if getattr(payload, "_recycle_writer_payload", False):
                    try:
                        self._free_payloads.put_nowait(payload)
                    except queue.Full:
                        pass
                self.total_frames += int(frames)
                self.ui.update(
                    frames=self.progress_base + self.total_frames,
                    extra=self.label,
                )
        except BaseException as exc:
            if not self._aborted:
                self._set_error(
                    exc if isinstance(exc, RuntimeError) else RuntimeError(str(exc))
                )

    def _check_abort(self) -> None:
        if self.abort_check is not None and self.abort_check():
            self.abort()
            raise ChunkAborted()

    def _enqueue(self, payload, frames: int) -> None:
        if self._closed:
            raise RuntimeError("AV1 writer is closed")
        while True:
            self._check_abort()
            if self.error is not None:
                raise self.error
            if self.stop_event.is_set():
                raise RuntimeError("AV1 writer is aborted")
            try:
                self.queue.put((payload, int(frames)), timeout=0.1)
                return
            except queue.Full:
                continue

    @staticmethod
    def _frame_to_rgb48(frame) -> bytes:
        """Convert [C,H,W] normalized BF16/float RGB to 16-bit RGB48LE bytes."""
        import torch

        value = frame.detach().float().cpu()
        if value.ndim != 3:
            raise ValueError(f"Expected [C,H,W] frame, got {tuple(value.shape)}")
        if value.shape[0] in (1, 3) and value.shape[-1] not in (1, 3):
            value = value.permute(1, 2, 0)
        if value.shape[-1] == 1:
            value = value.repeat(1, 1, 3)
        if value.shape[-1] != 3:
            raise ValueError(f"Expected 3 colour channels, got {tuple(value.shape)}")
        value = ((value.clamp(-1.0, 1.0) + 1.0) * 32767.5).round().clamp_(0, 65535)
        value = value.to(torch.uint16).contiguous()
        array = value.numpy()
        if array.dtype.byteorder == ">":
            array = array.byteswap()
        return array.tobytes()

    def append(self, segment_video) -> None:
        """Receive one decoded model segment [1,3,F,H,W] in [-1,1] (CPU)."""
        if segment_video.ndim != 5 or segment_video.shape[0] != 1:
            raise RuntimeError(f"Unexpected writer segment shape: {tuple(segment_video.shape)}")
        frames = int(segment_video.shape[2])
        seen_before = self.seen_frames
        self.seen_frames += frames
        drop = max(0, min(frames, self.skip_frames - seen_before))
        if drop:
            segment_video = segment_video[:, :, drop:]
        for index in range(segment_video.shape[2]):
            frame_bytes = self._frame_to_rgb48(segment_video[0, :, index])
            self._enqueue(frame_bytes, 1)

    def append_gpu(self, segment_video) -> None:
        """Convert a GPU corrected segment chunk to RGB48 and enqueue it."""
        import torch

        if segment_video.ndim != 5 or segment_video.shape[0] != 1:
            raise RuntimeError(f"Unexpected writer segment shape: {tuple(segment_video.shape)}")
        frames = int(segment_video.shape[2])
        start = self.seen_frames
        self.seen_frames += frames
        drop = max(0, min(frames, self.skip_frames - start))
        if drop >= frames:
            return
        if drop:
            segment_video = segment_video[:, :, drop:]
        if segment_video.shape[1] == 1:
            segment_video = segment_video.repeat(1, 3, 1, 1, 1)
        if segment_video.shape[1] != 3:
            raise ValueError(
                f"Expected 3 colour channels, got {tuple(segment_video.shape)}"
            )
        kept = int(segment_video.shape[2])
        value = None
        frame_major = segment_video.transpose(1, 2)
        if frame_major.is_contiguous():
            from inference.postprocessing.triton_pack import pack_bf16_frames_to_rgb48
            value = pack_bf16_frames_to_rgb48(frame_major[0])
        if value is None:
            value = segment_video.detach().to(torch.float32)
            value = value.clamp(-1.0, 1.0)
            value.add_(1.0).mul_(32767.5).round_().clamp_(0, 65535)
            value = value.to(torch.uint16)
            value = value[0].permute(1, 2, 3, 0).contiguous()
        try:
            cpu = self._free_payloads.get_nowait()
        except queue.Empty:
            cpu = None
        if cpu is None or tuple(cpu.shape) != tuple(value.shape) or cpu.dtype != value.dtype:
            cpu = torch.empty(value.shape, dtype=value.dtype)
            cpu._recycle_writer_payload = True
        cpu.copy_(value, non_blocking=False)
        self._enqueue(cpu, kept)

    def _finish_procs(
        self, *, terminate: bool, abort_check=None
    ) -> list[int | None]:
        procs = list(self.procs)
        self.procs = []
        self.proc = None
        if not procs:
            return []
        try:
            if procs[0].stdin is not None and not procs[0].stdin.closed:
                procs[0].stdin.close()
        except Exception:
            pass
        if terminate:
            for proc in procs:
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            for proc in procs:
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
            return [proc.poll() for proc in procs]
        while any(proc.poll() is None for proc in procs):
            if abort_check is not None and abort_check():
                for proc in procs:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                for proc in procs:
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                raise ChunkAborted()
            time.sleep(0.05)
        return [proc.returncode for proc in procs]

    def abort(self) -> None:
        """Terminate an in-progress encoder and remove its partial file."""
        if self._aborted:
            return
        self._aborted = True
        self.stop_event.set()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        for proc in list(self.procs):
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        self.thread.join(timeout=10.0)
        self._finish_procs(terminate=True)
        self._close_logs()
        try:
            self.output_path.unlink(missing_ok=True)
        except Exception:
            pass

    def close(self) -> tuple[Path, int]:
        if self._closed:
            raise RuntimeError("AV1 writer is already closed")
        self._closed = True
        if self.error is not None:
            error = self.error
            self.abort()
            raise error
        while True:
            self._check_abort()
            if self.error is not None:
                error = self.error
                self.abort()
                raise error
            try:
                self.queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        while self.thread.is_alive():
            self._check_abort()
            self.thread.join(timeout=0.1)
        if self.error is not None:
            error = self.error
            self.abort()
            raise error
        try:
            rcs = self._finish_procs(
                terminate=False, abort_check=self.abort_check
            )
        except ChunkAborted:
            self._aborted = False
            self.abort()
            raise
        stderr = self._stderr_text()
        labels = [label for label, _ in self.stderr_logs]
        self._close_logs()
        failures = [
            f"{labels[i] if i < len(labels) else i}={rc}"
            for i, rc in enumerate(rcs) if rc not in (0, None)
        ]
        if failures:
            raise RuntimeError(
                f"AV1 encoder failed (exit {', '.join(failures)}): {stderr}"
            )
        if rcs and (
            not self.output_path.exists() or self.output_path.stat().st_size == 0
        ):
            raise RuntimeError("AV1 encoder produced no output file")
        return self.output_path, self.total_frames
