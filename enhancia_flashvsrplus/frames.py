"""Streaming frame decode from ffmpeg and keyframe-accurate chunk seeking."""
from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path

from .errors import ChunkAborted
from .media import Layout, MediaInfo, Geometry, decode_filter
from .utils import remove_path, run_process

DECODE_CHUNK_FRAMES = 16


def _decode_stderr_text(log_path: Path) -> str:
    try:
        return Path(log_path).read_text(errors="replace")[-4000:]
    except OSError:
        return ""


def _terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass
    for stream_name in ("stdin", "stdout"):
        stream = getattr(proc, stream_name, None)
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


def ffmpeg_frame_chunks(
    input_path: Path,
    media: MediaInfo,
    geom: Geometry,
    layout: Layout,
    temp_dir: Path,
    chunk_frames: int = DECODE_CHUNK_FRAMES,
    on_decode_error=None,
    start_frame: int = 0,
    max_frames: int | None = None,
    seek_time: float | None = None,
):
    """Yield compact [1,3,F,H,W] uint8 RGB tensors at the model grid size.

    ffmpeg decodes and crops native active storage pixels; each frame is then
    resized once to (model_w, model_h). When ``seek_time`` is supplied ffmpeg
    seeks with ``-seek_timestamp 1`` and ``start_frame`` is the offset relative
    to that keyframe.
    """
    import numpy as np
    from PIL import Image
    import torch

    vf = decode_filter(media, geom, layout, start_frame, max_frames)
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    err_log = temp_dir / (
        f"ffmpeg_decode_{start_frame}.log"
        if seek_time is None else f"ffmpeg_decode_seek_{seek_time:.3f}_{start_frame}.log"
    )
    cmd = ["ffmpeg", "-y", "-v", "error", "-nostdin"]
    if seek_time is not None:
        cmd += ["-seek_timestamp", "1", "-ss", f"{seek_time:.6f}"]
    cmd += [
        "-i", str(input_path),
        "-map", "0:V:0", "-an", "-sn", "-dn", "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    err_file = open(err_log, "wb")
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=err_file,
        )
    except BaseException:
        err_file.close()
        remove_path(err_log)
        raise
    stream = proc.stdout
    assert stream is not None
    frame_bytes = layout.decode_crop_w * layout.decode_crop_h * 3
    frames_read = 0
    normal_end = False

    def prepare_frame(raw):
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(
            layout.decode_crop_h, layout.decode_crop_w, 3
        )
        image = Image.fromarray(arr, mode="RGB")
        if image.size != (layout.model_w, layout.model_h):
            image = image.resize(
                (layout.model_w, layout.model_h),
                resample=Image.Resampling.BICUBIC,
            )
        return np.asarray(image)

    resize_pool = None
    try:
        while True:
            if max_frames is not None and frames_read >= max_frames:
                break
            take = chunk_frames
            if max_frames is not None:
                take = min(take, max_frames - frames_read)
            raw_frames: list[bytes] = []
            for _ in range(take):
                data = stream.read(frame_bytes)
                if not data:
                    break
                while len(data) < frame_bytes:
                    more = stream.read(frame_bytes - len(data))
                    if not more:
                        break
                    data += more
                if len(data) < frame_bytes:
                    break
                raw_frames.append(data)
            if not raw_frames:
                normal_end = True
                break
            frames_read += len(raw_frames)
            if len(raw_frames) == 1:
                images = [prepare_frame(raw_frames[0])]
            else:
                from concurrent.futures import ThreadPoolExecutor

                if resize_pool is None:
                    resize_pool = ThreadPoolExecutor(max_workers=4)
                images = list(resize_pool.map(prepare_frame, raw_frames))
            array = np.stack(images)
            channel_first = np.ascontiguousarray(array.transpose(3, 0, 1, 2))
            tensor = torch.from_numpy(channel_first).unsqueeze(0)
            del raw_frames, images, array, channel_first
            yield tensor
    finally:
        if resize_pool is not None:
            resize_pool.shutdown(wait=False)
        if normal_end:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _terminate_process(proc)
        else:
            _terminate_process(proc)
        err_file.close()
        if (
            normal_end
            and on_decode_error is not None
            and proc.returncode not in (0, None)
        ):
            on_decode_error(_decode_stderr_text(err_log))


_KEYFRAME_CACHE: dict[tuple[str, int, str], list[tuple[int, float]]] = {}


def _video_keyframes(
    input_path: Path, media: MediaInfo, control=None
) -> list[tuple[int, float]]:
    """Return keyframes as (display frame index, presentation timestamp)."""
    input_path = Path(input_path)
    key = (str(input_path), input_path.stat().st_size, str(media.fps))
    cached = _KEYFRAME_CACHE.get(key)
    if cached is not None:
        return cached
    _rc, first_raw, _err = run_process(
        [
            "ffprobe", "-v", "error", "-select_streams", "V:0",
            "-read_intervals", "%+#30",
            "-show_entries", "frame=pts_time,best_effort_timestamp_time",
            "-of", "json", str(input_path),
        ],
        control=control,
        merge_stderr=False,
        description=f"ffprobe first frames for {input_path}",
    )
    first_frames = json.loads(first_raw).get("frames", [])
    first_pts = None
    for frame in first_frames:
        value = frame.get("pts_time") or frame.get("best_effort_timestamp_time")
        if value not in (None, "N/A"):
            try:
                first_pts = float(value)
                break
            except (TypeError, ValueError):
                pass
    if first_pts is None:
        _KEYFRAME_CACHE[key] = []
        return []
    _rc, key_raw, _err = run_process(
        [
            "ffprobe", "-v", "error", "-select_streams", "V:0",
            "-skip_frame", "nokey",
            "-show_entries", "frame=pts_time,best_effort_timestamp_time",
            "-of", "json", str(input_path),
        ],
        control=control,
        merge_stderr=False,
        description=f"ffprobe keyframes for {input_path}",
    )
    fps = float(media.fps)
    by_index: dict[int, float] = {}
    for frame in json.loads(key_raw).get("frames", []):
        value = frame.get("pts_time") or frame.get("best_effort_timestamp_time")
        if value in (None, "N/A"):
            continue
        try:
            pts = float(value)
        except (TypeError, ValueError):
            continue
        index = int(round((pts - first_pts) * fps))
        if index >= 0 and index not in by_index:
            by_index[index] = pts
    result = sorted(by_index.items())
    _KEYFRAME_CACHE[key] = result
    return result


def keyframe_seek(
    input_path: Path,
    media: MediaInfo,
    target_frame: int,
    control=None,
) -> tuple[float, int] | None:
    """Return (keyframe_pts, frame_offset) to decode starting at target_frame."""
    if target_frame <= 0:
        return None
    try:
        keyframes = _video_keyframes(Path(input_path), media, control=control)
    except ChunkAborted:
        raise
    except Exception:
        return None
    choices = [(idx, pts) for idx, pts in keyframes if idx <= target_frame]
    if not choices:
        return None
    index, pts = choices[-1]
    return pts, target_frame - index


class PrefetchChunks:
    """Bounded background prefetch for the ffmpeg input batch iterator."""

    def __init__(self, source, maxsize: int = 2) -> None:
        self.source = source
        self.queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        self._closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        sentinel = object()
        kind = sentinel
        try:
            for item in self.source:
                while not self.stop_event.is_set():
                    try:
                        self.queue.put(("item", item), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if self.stop_event.is_set():
                    break
        except BaseException as exc:
            self.error = exc
            kind = ("error", exc)
        finally:
            try:
                self.source.close()
            except Exception:
                pass
        if kind is sentinel:
            kind = ("done", None)
        while not self.stop_event.is_set():
            try:
                self.queue.put(kind, timeout=0.1)
                break
            except queue.Full:
                continue

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            try:
                kind, value = self.queue.get(timeout=0.1)
            except queue.Empty:
                if self.thread.is_alive():
                    continue
                if self.error is not None:
                    raise self.error
                raise StopIteration
            if kind == "item":
                return value
            if kind == "error":
                raise value
            raise StopIteration

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.queue.put_nowait(("done", None))
        except queue.Full:
            pass
        self.thread.join(timeout=10.0)
