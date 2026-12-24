#!/usr/bin/env python3
"""Upscale a DVD MKV with FlashVSR+ Turbo and encode the result as AV1.

The input video is normalized to square-pixel display geometry, letterbox bars
are detected/removed, and the active picture is streamed through the optimized
FlashVSR+ Turbo path.  The model output is color-corrected on the GPU against
the model input and piped directly into libsvtav1 (preset 3, crf 32,
tune=0:enable-variance-boost=1) as 10-bit yuv420p10le.  All non-video streams,
chapters, attachments, and tags from the original MKV are copied into the final
output with mkvmerge.

Film grain synthesis (AV1 FGS) is enabled by default using the fixed authored
grav1synth preset "Classic35" (Fujifilm Eterna 250D).  Select another preset
via --grain-preset NAME, or disable grain with --grain-preset None.

Usage:
    .venv/bin/python dvd_upscale.py INPUT.mkv --mode 4x
    .venv/bin/python dvd_upscale.py INPUT.mkv --mode 4x-3x
    .venv/bin/python dvd_upscale.py INPUT.mkv --mode 4x --grain-preset Classic35-1
    .venv/bin/python dvd_upscale.py INPUT.mkv --mode 4x --grain-preset None
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

BASE_SEED = 1
NOISE_SEED_POLICY = "per-chunk-sha256-v1"
MODE_SUFFIX = {
    "2x": "_flashvsrplus_upscale_2x",
    "4x": "_flashvsrplus_upscale_4x",
    "4x-2x": "_flashvsrplus_upscale_4x-2x",
    "4x-3x": "_flashvsrplus_upscale_4x-3x",
}
MODE_OUTPUT_CANVAS = {
    "2x": (2048, 1152),
    "4x": (4096, 2304),
    "4x-2x": (2048, 1152),
    "4x-3x": (3072, 1728),
}
FULL_CANVAS_4X = (4096, 2304)
GRAIN_PRESET_DIR = ROOT / "grain_presets" / "grav1synth"
DEFAULT_GRAIN_PRESET = "Classic35"
# Canonical grav1synth preset names -> unmodified grain table files (MIT).
GRAIN_PRESETS = {
    "Classic35": "Classic35_FJ_8543_VD.txt",
    "Classic35-1": "Classic35_FJ_8553_ET.txt",
    "Classic35-2": "Classic35_KD_5207_Vis3.txt",
    "Classic35-3": "Classic35_KD_5213_Vis3.txt",
    "Modern35": "Modern35_FJ_8543_VD.txt",
    "Modern35-1": "Modern35_FJ_8553_ET.txt",
    "Modern35-2": "Modern35_KD_5207_Vis3.txt",
    "Modern35-3": "Modern35_KD_5213_Vis3.txt",
    "16mm": "16mm_FJ_8543_VD.txt",
    "16mm-1": "16mm_FJ_8553_ET.txt",
    "16mm-2": "16mm_KD_5207_Vis3.txt",
    "16mm-3": "16mm_KD_5213_Vis3.txt",
    "Super8": "Super8.txt",
    "MaxMid": "M_MaxMid.txt",
}
GRAIN_PRESET_LOOKUP = {name.lower(): name for name in GRAIN_PRESETS}
STAGES = [
    "Analyze",
    "Geometry",
    "Load model",
    "Upscale + AV1",
    "Mux MKV",
    "Verify",
]
STANDARD_FPS = [
    Fraction(24000, 1001),
    Fraction(24, 1),
    Fraction(25, 1),
    Fraction(30000, 1001),
    Fraction(30, 1),
    Fraction(50, 1),
    Fraction(60000, 1001),
    Fraction(60, 1),
]


# ---------------------------------------------------------------------------
# Film grain presets (grav1synth format)
# ---------------------------------------------------------------------------

def parse_grain_preset_arg(value: str) -> str | None:
    """Parse --grain-preset NAME (case-insensitive) or None/off to disable."""
    raw = str(value).strip()
    if raw.lower() in ("none", "off", ""):
        return None
    canonical = GRAIN_PRESET_LOOKUP.get(raw.lower())
    if canonical is None:
        choices = ", ".join(GRAIN_PRESETS)
        raise argparse.ArgumentTypeError(
            f"unknown grain preset {value!r}; choose one of: {choices}, None"
        )
    return canonical


def grain_preset_path(name: str) -> Path:
    filename = GRAIN_PRESETS.get(name)
    if filename is None:
        raise RuntimeError(f"Unknown grain preset: {name}")
    return GRAIN_PRESET_DIR / filename


def parse_film_grain_table(path: Path) -> list[dict]:
    """Parse a filmgrn1 table into time segments with their text model lines."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Could not read film grain preset {path}: {exc}") from exc
    if not lines or lines[0].strip() != "filmgrn1":
        raise RuntimeError(f"Invalid film grain table header: {path}")
    segments: list[dict] = []
    model: dict[str, str] = {}
    current: dict | None = None
    tags = ("p", "sY", "sCb", "sCr", "cY", "cCb", "cCr")
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("E "):
            toks = line.split()
            if len(toks) < 6:
                raise RuntimeError(f"Malformed table entry in {path}: {line!r}")
            start, end = int(toks[1]), int(toks[2])
            apply_flag, seed, update = int(toks[3]), int(toks[4]), int(toks[5])
            if update:
                model = {}
            current = {
                "start": start, "end": end, "apply": apply_flag,
                "seed": seed, "update": update, "lines": dict(model),
            }
            segments.append(current)
        elif current is not None:
            tag = line.split(None, 1)[0]
            if tag in tags:
                current["lines"][tag] = line
                if current["update"]:
                    model[tag] = line
    if not segments:
        raise RuntimeError(f"Empty film grain table: {path}")
    return segments


def write_chunk_grain_table(
    preset_name: str, chunk_start_frame: int, output_path: Path,
) -> int:
    """Write a single-segment steady-state grain table for one chunk.

    grav1synth presets are multi-segment tables sampled over ~10 seconds; when
    applied to a feature film, the final infinite segment is what covers
    essentially the entire runtime.  Resumable chunk encoding starts a fresh
    encoder per chunk, so we use that final steady-state segment for every
    chunk (no time-segment restarts or zero-seed transitions at chunk starts).
    The initial seed advances by the same 3381-frame step SVT-AV1 uses, so the
    grain sequence continues smoothly across chunk boundaries.
    """
    source = grain_preset_path(preset_name)
    segments = parse_film_grain_table(source)
    last = segments[-1]
    if int(last["end"]) < 10**15:
        raise RuntimeError(f"Grain preset {preset_name} has no infinite final segment")
    base_seed = int(segments[0]["seed"]) & 0xffff
    if base_seed == 0:
        base_seed = 10956
    seed = base_seed
    for _ in range(max(int(chunk_start_frame), 0)):
        seed = (seed + 3381) & 0xffff
        if seed == 0:
            seed = (seed + 7391) & 0xffff
    if seed == 0:
        seed = 1
    tags = ("p", "sY", "sCb", "sCr", "cY", "cCb", "cCr")
    for tag in tags:
        if tag not in last["lines"]:
            raise RuntimeError(f"Grain preset {preset_name} is missing {tag} line")
    text = "\n".join([
        "filmgrn1",
        f"E 0 9223372036854775807 1 {seed} 1",
        *("  " + last["lines"][tag] for tag in tags),
    ]) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return seed


# ---------------------------------------------------------------------------
# Terminal timeline / progress display
# ---------------------------------------------------------------------------

class TimelineUI:
    def __init__(self) -> None:
        self.tty = sys.stdout.isatty()
        self.lock = threading.Lock()
        self.stage_index = -1
        self.stage_label = ""
        self.stage_start = 0.0
        self.total_start = time.monotonic()
        self.frames = 0
        self.start_frames = 0
        self.total_frames = 0
        self.extra = ""
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.last_non_tty = 0.0
        self.current_line_len = 0

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _timeline_text(self) -> str:
        parts = []
        for i, name in enumerate(STAGES):
            if i < self.stage_index:
                parts.append(f"[{i + 1}✓ {name}]")
            elif i == self.stage_index:
                parts.append(f"[{i + 1}▶ {name}]")
            else:
                parts.append(f"[{i + 1} {name}]")
        return "Timeline: " + " → ".join(parts)

    def _clear_line(self) -> None:
        if self.tty and self.current_line_len:
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()
            self.current_line_len = 0

    def stage(self, index: int, label: str, total_frames: int = 0,
              start_frames: int = 0) -> None:
        with self.lock:
            self._clear_line()
            self.stage_index = index
            self.stage_label = label
            self.stage_start = time.monotonic()
            self.frames = start_frames
            self.start_frames = start_frames
            self.total_frames = total_frames
            self.extra = ""
            print(self._timeline_text(), flush=True)
            print(f"Stage {index + 1}/{len(STAGES)}: {label}", flush=True)

    def update(self, frames: int | None = None, total_frames: int | None = None,
               extra: str | None = None) -> None:
        with self.lock:
            if frames is not None:
                self.frames = max(self.frames, frames)
            if total_frames is not None:
                self.total_frames = total_frames
            if extra is not None:
                self.extra = extra

    def finish_stage(self, message: str = "") -> None:
        with self.lock:
            self._clear_line()
            elapsed = time.monotonic() - self.stage_start
            suffix = f" — {message}" if message else ""
            print(f"✓ {self.stage_label} ({format_duration(elapsed)}){suffix}", flush=True)

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
            self.thread = None
        self._clear_line()

    def _loop(self) -> None:
        while not self.stop_event.wait(0.5):
            self._render()

    def _render(self) -> None:
        with self.lock:
            if self.stage_index < 0:
                return
            now = time.monotonic()
            elapsed = now - self.stage_start
            total_elapsed = now - self.total_start
            if self.total_frames > 0:
                frames = min(self.frames, self.total_frames)
                frac = frames / self.total_frames if self.total_frames else 0.0
                done_this_run = frames - self.start_frames
                fps = (
                    done_this_run / elapsed
                    if elapsed > 0.5 and done_this_run > 0
                    else 0.0
                )
                eta = ((self.total_frames - frames) / fps) if fps > 0 else None
                bar_width = 28
                filled = int(max(0.0, min(1.0, frac)) * bar_width)
                bar = "█" * filled + "░" * (bar_width - filled)
                eta_text = format_duration(eta) if eta is not None else "--:--:--"
                fps_text = f"{fps:.2f}" if fps > 0 else "--"
                progress = (
                    f"Progress: [{bar}] {frac * 100:5.1f}% | "
                    f"{frames}/{self.total_frames} frames | "
                    f"Stage FPS: {fps_text} | Elapsed: {format_duration(total_elapsed)} | "
                    f"ETA: {eta_text}"
                )
            else:
                spinner = "|/-\\"[int(now * 4) % 4]
                progress = (
                    f"Progress: [{spinner}] {self.stage_label} | "
                    f"Elapsed: {format_duration(total_elapsed)} | Stage FPS: n/a"
                )
            if self.extra:
                progress += f" | {self.extra}"
            if self.tty:
                sys.stdout.write("\r\x1b[2K" + progress)
                sys.stdout.flush()
                self.current_line_len = len(progress)
            elif now - self.last_non_tty >= 15.0:
                print(progress, flush=True)
                self.last_non_tty = now


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "--:--:--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Probing and geometry
# ---------------------------------------------------------------------------

@dataclass
class MediaInfo:
    path: Path
    width: int
    height: int
    sar: Fraction
    disp_width: int
    disp_height: int
    fps: Fraction
    fps_source: str
    packets: int
    video_duration: float
    video_start: float
    duration: float
    size: int
    codec: str
    pix_fmt: str
    field_order: str
    color_range: str
    color_space: str
    video_index: int
    streams: list[dict]
    format_tags: dict


@dataclass
class Geometry:
    active_disp_w: int
    active_disp_h: int
    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    letterboxed: bool
    pillarboxed: bool
    active_aspect: float
    note: str


def _parse_fraction(value: str | None) -> Fraction | None:
    if not value or value in ("N/A", "0/0", "0:1"):
        return None
    try:
        return Fraction(value.replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return None


def _parse_tag_duration(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parts = value.split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        return float(value)
    except ValueError:
        return None


def _probe_json(path: Path, count_packets: bool) -> dict:
    cmd = ["ffprobe", "-v", "error"]
    if count_packets:
        cmd.append("-count_packets")
    cmd += [
        "-show_entries",
        "stream=index,codec_type,codec_name,width,height,sample_aspect_ratio,"
        "display_aspect_ratio,r_frame_rate,avg_frame_rate,pix_fmt,field_order,"
        "start_time,duration,nb_read_packets,nb_frames,color_range,color_space,"
        "color_transfer,color_primaries,"
        "channels,channel_layout:stream_tags=DURATION,DURATION-eng,"
        "NUMBER_OF_FRAMES,NUMBER_OF_FRAMES-eng:format=duration,start_time,size,"
        "bit_rate:format_tags=title,creation_time,encoder",
        "-of", "json", str(path),
    ]
    return json.loads(subprocess.check_output(cmd, text=True))


def probe_media(path: Path) -> MediaInfo:
    data = _probe_json(path, count_packets=True)
    streams = data.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise RuntimeError(f"No video stream found in {path}")
    v = video_streams[0]
    width, height = int(v["width"]), int(v["height"])
    sar = _parse_fraction(v.get("sample_aspect_ratio")) or Fraction(1, 1)
    disp_w = int(round(width * sar))
    if disp_w % 2:
        disp_w += 1 if disp_w > width else -1
    disp_h = height

    tags = v.get("tags", {})
    packets = int(v.get("nb_read_packets") or v.get("nb_frames") or 0)
    vdur = _parse_tag_duration(v.get("duration"))
    for key, value in tags.items():
        if key.startswith("DURATION"):
            vdur = _parse_tag_duration(str(value))
            break
    fmt_duration = float(data.get("format", {}).get("duration") or 0.0)
    vstart = float(v.get("start_time") or 0.0)
    if not vdur and fmt_duration:
        vdur = max(fmt_duration - max(vstart, 0.0), 0.001)
    if not packets:
        packets = int(round((vdur or fmt_duration) * 25.0))

    fps_candidates: list[tuple[Fraction, str]] = []
    if packets and vdur and vdur > 0:
        fps_candidates.append((Fraction(packets, 1) / Fraction(str(vdur)).limit_denominator(10**6), f"packets/duration ({packets}/{vdur:.3f}s)"))
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = v.get(key)
        if raw:
            # Handle "30000/1001" plus minor fractional strings.
            try:
                num, den = raw.split("/")
                if float(den) != 0:
                    fps_candidates.append((Fraction(int(num), int(den)), key))
            except (ValueError, ZeroDivisionError):
                pass
    fps = None
    fps_source = ""
    for candidate, source in fps_candidates:
        best = min(STANDARD_FPS, key=lambda item: abs(float(item) - float(candidate)) / float(item))
        if abs(float(best) - float(candidate)) / float(best) <= 0.02:
            fps = best
            fps_source = f"{source} effective={float(candidate):.6f} snapped={best}"
            break
        if fps is None:
            fps = candidate.limit_denominator(1001)
            fps_source = f"{source} effective={float(candidate):.6f}"
    if fps is None:
        fps = Fraction(25, 1)
        fps_source = "fallback"

    return MediaInfo(
        path=path,
        width=width,
        height=height,
        sar=sar,
        disp_width=disp_w,
        disp_height=disp_h,
        fps=fps,
        fps_source=fps_source,
        packets=packets,
        video_duration=float(vdur or fmt_duration),
        video_start=vstart,
        duration=fmt_duration,
        size=int(data.get("format", {}).get("size") or path.stat().st_size),
        codec=str(v.get("codec_name", "")),
        pix_fmt=str(v.get("pix_fmt", "")),
        field_order=str(v.get("field_order", "")),
        color_range=str(v.get("color_range", "")),
        color_space=str(v.get("color_space", "")),
        video_index=int(v.get("index", 0)),
        streams=streams,
        format_tags=dict(data.get("format", {}).get("tags", {})),
    )


def _round_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def _sample_luma(path: Path, media: MediaInfo) -> tuple[list[float], list[float]]:
    """Decode a few seek samples at normalized display size and average luma."""
    rows_acc: list[list[float]] = []
    cols_acc: list[list[float]] = []
    # Seek to several positions across the feature; avoid the very first/last
    # frames which are often a black fade or credit card.
    span = max(media.video_duration - 1.0, 0.1)
    positions = [media.video_start + span * f for f in (0.12, 0.28, 0.5, 0.72, 0.88)]
    frame_bytes = media.disp_width * media.disp_height
    for t in positions:
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(t, 0.0):.3f}",
            "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
            "-vf", f"scale={media.disp_width}:{media.disp_height}:flags=bicubic,format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
        try:
            raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            continue
        if len(raw) < frame_bytes:
            continue
        import numpy as np

        gray = np.frombuffer(raw[:frame_bytes], dtype=np.uint8).reshape(
            media.disp_height, media.disp_width
        ).astype(np.float32)
        rows_acc.append(gray.mean(axis=1).tolist())
        cols_acc.append(gray.mean(axis=0).tolist())
    if not rows_acc:
        return [], []
    import numpy as np

    # A high percentile keeps real picture rows visible even if one sample is
    # a dark scene, while static black bars remain near zero in every sample.
    rows = np.percentile(np.asarray(rows_acc, dtype=np.float32), 75, axis=0).tolist()
    cols = np.percentile(np.asarray(cols_acc, dtype=np.float32), 75, axis=0).tolist()
    return rows, cols


def detect_geometry(path: Path, media: MediaInfo) -> Geometry:
    rows, cols = _sample_luma(path, media)
    disp_w, disp_h = media.disp_width, media.disp_height
    threshold = 3.0
    if rows:
        ys = [i for i, value in enumerate(rows) if value > threshold]
        xs = [i for i, value in enumerate(cols) if value > threshold]
    else:
        ys, xs = [], []
    if not ys or not xs:
        return Geometry(disp_w, disp_h, 0, 0, disp_w, disp_h, False, False,
                        disp_w / disp_h, "no-sample/full frame")

    ay0, ay1 = ys[0], ys[-1] + 1
    ax0, ax1 = xs[0], xs[-1] + 1
    active_h = ay1 - ay0
    active_w = ax1 - ax0

    letterboxed = active_w >= 0.92 * disp_w and 0.40 * disp_h <= active_h <= 0.92 * disp_h
    pillarboxed = active_h >= 0.92 * disp_h and 0.40 * disp_w <= active_w <= 0.92 * disp_w

    if letterboxed and not pillarboxed:
        detected_aspect = disp_w / max(active_h, 1)
        note = (f"letterbox detected rows {ay0}-{ay1} ({active_h}px, "
                f"aspect {detected_aspect:.3f})")
        if 2.05 <= detected_aspect <= 2.55:
            # Standard DVD cinematic letterbox: use the 16:7 active area
            # (7/9 of frame height) used by the existing FlashVSR+ pipeline.
            target_h = int(round(disp_h * 7.0 / 9.0 / 4.0)) * 4
            if 0 < target_h <= disp_h:
                crop_h = target_h
                crop_y = (disp_h - crop_h) // 2
                return Geometry(disp_w, crop_h, 0, crop_y, disp_w, crop_h,
                                True, False, disp_w / crop_h,
                                note + f" -> standard 16:7 crop {disp_w}x{crop_h} at y={crop_y}")
        crop_y = (ay0 // 2) * 2
        crop_h = ((ay1 - crop_y) // 2) * 2
        crop_h = min(crop_h, disp_h - crop_y)
        return Geometry(disp_w, crop_h, 0, crop_y, disp_w, crop_h,
                        True, False, disp_w / crop_h,
                        note + f" -> detected crop {disp_w}x{crop_h} at y={crop_y}")

    if pillarboxed and not letterboxed:
        crop_x = (ax0 // 2) * 2
        crop_w = min(((ax1 - crop_x) // 2) * 2, disp_w - crop_x)
        note = (f"pillarbox detected cols {ax0}-{ax1} ({active_w}px, "
                f"aspect {active_w / max(active_h, 1):.3f})")
        return Geometry(crop_w, disp_h, crop_x, 0, crop_w, disp_h,
                        False, True, crop_w / disp_h,
                        note + f" -> crop {crop_w}x{disp_h} at x={crop_x}")

    note = (f"active picture rows {ay0}-{ay1}, cols {ax0}-{ax1}; "
            "using full display frame")
    return Geometry(disp_w, disp_h, 0, 0, disp_w, disp_h,
                    False, False, disp_w / disp_h, note)


@dataclass
class Layout:
    mode: str
    model_scale: int
    model_w: int
    model_h: int
    output_w: int
    output_h: int
    active_w4: int
    active_h4: int
    active_w2: int
    active_h2: int
    pad_x4: int
    pad_y4: int
    pad_x2: int
    pad_y2: int
    vf_chain: str


def build_layout(mode: str, geom: Geometry) -> Layout:
    """Choose anamorphic model geometry and final full-canvas scaling."""
    cw4, ch4 = FULL_CANVAS_4X
    aspect = geom.active_disp_w / geom.active_disp_h

    if geom.letterboxed and not geom.pillarboxed and 2.05 <= aspect <= 2.55:
        active_w4, active_h4 = cw4, 1792
        pad_x4, pad_y4 = 0, (ch4 - active_h4) // 2
    elif not geom.letterboxed and not geom.pillarboxed and abs(aspect - 16 / 9) < 0.08:
        active_w4, active_h4 = cw4, ch4
        pad_x4, pad_y4 = 0, 0
    else:
        if aspect >= cw4 / ch4:
            active_w4 = cw4
            active_h4 = min(ch4, _round_multiple(cw4 / aspect, 256))
            pad_x4, pad_y4 = 0, (ch4 - active_h4) // 2
        else:
            active_h4 = ch4
            active_w4 = min(cw4, _round_multiple(ch4 * aspect, 256))
            pad_x4, pad_y4 = (cw4 - active_w4) // 2, 0
    # Keep vertical/horizontal padding even for 2x/2x downscale.
    if pad_x4 % 2:
        pad_x4 -= 1
    if pad_y4 % 2:
        pad_y4 -= 1

    active_w2, active_h2 = active_w4 // 2, active_h4 // 2
    pad_x2, pad_y2 = pad_x4 // 2, pad_y4 // 2
    output_w, output_h = MODE_OUTPUT_CANVAS[mode]
    model_scale = 2 if mode == "2x" else 4

    # The model works on horizontally squeezed anamorphic frames like the
    # existing optimized FlashVSR+ DVD path (11/16 of final width, rounded to
    # a multiple of 256 so both 4x and half-size 2x targets divide by 128).
    model_w4 = max(256, _round_multiple(active_w4 * 11.0 / 16.0, 256))
    model_h4 = active_h4
    if active_h4 % 256:
        model_h4 = max(256, (active_h4 // 256) * 256)
    model_w, model_h = (model_w4 // 2, model_h4 // 2) if model_scale == 2 else (model_w4, model_h4)

    def pad_filter(w: int, h: int, px: int, py: int) -> str:
        if px or py:
            return f"pad={w}:{h}:{px}:{py}:color=black,"
        return ""

    if mode == "2x":
        chain = (
            f"scale={active_w2}:{active_h2}:flags=lanczos,"
            + pad_filter(output_w, output_h, pad_x2, pad_y2)
        )
        dst_active_w, dst_active_h = active_w2, active_h2
        dst_pad_x, dst_pad_y = pad_x2, pad_y2
    elif mode == "4x":
        chain = (
            f"scale={active_w4}:{active_h4}:flags=lanczos,"
            + pad_filter(output_w, output_h, pad_x4, pad_y4)
        )
        dst_active_w, dst_active_h = active_w4, active_h4
        dst_pad_x, dst_pad_y = pad_x4, pad_y4
    elif mode == "4x-3x":
        # 4x model -> 4x canvas active geometry -> 3x canvas.
        active_w3, active_h3 = active_w4 * 3 // 4, active_h4 * 3 // 4
        pad_x3, pad_y3 = pad_x4 * 3 // 4, pad_y4 * 3 // 4
        chain = (
            f"scale={active_w4}:{active_h4}:flags=lanczos,"
            f"scale={active_w3}:{active_h3}:flags=lanczos,"
            + pad_filter(output_w, output_h, pad_x3, pad_y3)
        )
        dst_active_w, dst_active_h = active_w3, active_h3
        dst_pad_x, dst_pad_y = pad_x3, pad_y3
    else:
        # 4x model -> 4x canvas active geometry -> 2x canvas, matching the
        # existing 4x->2x deliverable path.
        chain = (
            f"scale={active_w4}:{active_h4}:flags=lanczos,"
            f"scale={active_w2}:{active_h2}:flags=lanczos,"
            + pad_filter(output_w, output_h, pad_x2, pad_y2)
        )
        dst_active_w, dst_active_h = active_w2, active_h2
        dst_pad_x, dst_pad_y = pad_x2, pad_y2

    chain += (
        "zscale=matrixin=gbr:matrix=709:range=limited,"
        "format=yuv420p10le,"
        "setparams=color_primaries=bt709:color_trc=bt709:"
        "colorspace=bt709:range=tv"
    )
    layout = Layout(
        mode=mode, model_scale=model_scale, model_w=model_w, model_h=model_h,
        output_w=output_w, output_h=output_h,
        active_w4=active_w4, active_h4=active_h4,
        active_w2=active_w2, active_h2=active_h2,
        pad_x4=pad_x4, pad_y4=pad_y4, pad_x2=pad_x2, pad_y2=pad_y2,
        vf_chain=chain,
    )
    if (dst_active_w, dst_active_h) == (output_w, output_h) and (dst_pad_x or dst_pad_y):
        raise RuntimeError("invalid layout padding")
    return layout


# ---------------------------------------------------------------------------
# Streaming input from ffmpeg into the FlashVSR+ TemporalVideoStream contract
# ---------------------------------------------------------------------------

def _decode_stderr_text(log_path: Path) -> str:
    try:
        return log_path.read_text(errors="replace")[-4000:]
    except OSError:
        return ""


def ffmpeg_frame_chunks(
    input_path: Path,
    media: MediaInfo,
    geom: Geometry,
    layout: Layout,
    temp_dir: Path,
    chunk_frames: int = 8,
    on_decode_error=None,
    start_frame: int = 0,
    max_frames: int | None = None,
):
    """Yield compact [1,3,F,H,W] uint8 tensors at model target size."""
    import numpy as np
    from PIL import Image
    import torch

    fps_text = f"{media.fps.numerator}/{media.fps.denominator}"
    trim = ""
    if start_frame > 0 or max_frames is not None:
        trim_end = (
            f":end_frame={start_frame + max_frames}"
            if max_frames is not None else ""
        )
        trim = f",trim=start_frame={start_frame}{trim_end},setpts=PTS-STARTPTS"
    vf = (
        f"fps={fps_text},"
        f"scale={media.disp_width}:{media.disp_height}:flags=bicubic,"
        f"crop={geom.crop_w}:{geom.crop_h}:{geom.crop_x}:{geom.crop_y}"
        f"{trim}"
    )
    err_log = temp_dir / f"ffmpeg_decode_{start_frame}.log"
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin", "-i", str(input_path),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    err_file = open(err_log, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=err_file)
    frame_bytes = geom.crop_w * geom.crop_h * 3
    stream = proc.stdout
    assert stream is not None
    frames_read = 0

    def prepare_frame(raw):
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(
            geom.crop_h, geom.crop_w, 3
        )
        image = Image.fromarray(arr, mode="RGB")
        if image.size != (layout.model_w, layout.model_h):
            image = image.resize(
                (layout.model_w, layout.model_h),
                resample=Image.Resampling.BICUBIC,
            )
        return np.asarray(image)

    resize_pool = ThreadPoolExecutor(max_workers=4)
    try:
        while True:
            if max_frames is not None and frames_read >= max_frames:
                break
            take = chunk_frames
            if max_frames is not None:
                take = min(take, max_frames - frames_read)
            raw_frames = []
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
                break
            frames_read += len(raw_frames)
            if len(raw_frames) == 1:
                images = [prepare_frame(raw_frames[0])]
            else:
                images = list(resize_pool.map(prepare_frame, raw_frames))
            array = np.stack(images)
            channel_first = np.ascontiguousarray(array.transpose(3, 0, 1, 2))
            tensor = torch.from_numpy(channel_first).unsqueeze(0)
            yield tensor
    finally:
        resize_pool.shutdown(wait=False)
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            proc.stdin.close() if proc.stdin else None
        except Exception:
            pass
        proc.wait()
        err_file.close()
        if proc.returncode not in (0, None) and on_decode_error is not None:
            on_decode_error(_decode_stderr_text(err_log))


class _PrefetchChunks:
    """Bounded background prefetch for the ffmpeg/PIL input chunk iterator."""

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
            kind = sentinel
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


# ---------------------------------------------------------------------------
# Direct model -> streaming AV1 writer
# ---------------------------------------------------------------------------

class AV1Writer:
    """Pipe one resumable chunk's model segments into AV1 asynchronously.

    With no grain table this preserves the original direct ffmpeg/libsvtav1
    command.  With a fixed FGS grain table, ffmpeg preprocesses RGB48 to 10-bit
    YUV Y4M, SvtAv1EncApp encodes with --fgs-table, and ffmpeg remuxes the IVF
    stream into the chunk Matroska.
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
    ) -> None:
        self.output_path = Path(output_path)
        self.layout = layout
        self.fps = fps
        self.fps_text = f"{fps.numerator}/{fps.denominator}"
        self.ui = ui
        self.grain_table = Path(grain_table) if grain_table is not None else None
        self.proc: subprocess.Popen | None = None
        self.procs: list[subprocess.Popen] = []
        self.stderr_logs: list[tuple[str, object]] = []
        self.seen_frames = 0
        self.total_frames = 0
        self.skip_frames = max(int(skip_frames), 0)
        self.progress_base = int(progress_base)
        self.label = label
        # Each 8-frame RGB48 payload is ~231 MiB; keep queue depth modest so
        # a delivery burst can decouple from encoder pipe backpressure without
        # adding multiple GiB of host RAM pressure.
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

    def _start(self) -> None:
        if self.grain_table is None:
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-f", "rawvideo", "-pix_fmt", "rgb48le",
                "-s", f"{self.layout.model_w}x{self.layout.model_h}",
                "-r", self.fps_text, "-i", "-", "-an",
                "-vf", self.layout.vf_chain,
                "-c:v", "libsvtav1", "-preset", "3", "-crf", "32",
                "-svtav1-params", "tune=0:enable-variance-boost=1",
                "-pix_fmt", "yuv420p10le",
                str(self.output_path),
            ]
            # SVT-AV1 logs informational banners to stdout even with low ffmpeg
            # verbosity; keep stdout quiet and retain stderr only for failures.
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=self._new_stderr("ffmpeg/libsvtav1"),
            )
            self.proc = proc
            self.procs = [proc]
            return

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
            "--film-grain", "1", "--fgs-table", str(self.grain_table),
            "--progress", "0", "-b", "-",
        ]
        mux_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "ivf", "-i", "-", "-c", "copy", "-f", "matroska",
            str(self.output_path),
        ]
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
                except BrokenPipeError as exc:
                    raise RuntimeError(
                        f"AV1 encoder pipe closed: {self._stderr_text()}"
                    ) from exc
                except Exception as exc:
                    if isinstance(exc, (BrokenPipeError, OSError)):
                        raise RuntimeError(
                            f"AV1 encoder pipe closed: {self._stderr_text()}"
                        ) from exc
                    raise
                if getattr(payload, "_dvd_writer_recycle", False):
                    try:
                        self._free_payloads.put_nowait(payload)
                    except queue.Full:
                        pass
                self.total_frames += frames
                self.ui.update(
                    frames=self.progress_base + self.total_frames,
                    extra=self.label,
                )
        except BaseException as exc:
            if not self._aborted:
                self._set_error(
                    exc if isinstance(exc, RuntimeError) else RuntimeError(str(exc))
                )

    def _enqueue(self, payload, frames: int) -> None:
        if self._closed:
            raise RuntimeError("AV1 writer is closed")
        while True:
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
            cpu._dvd_writer_recycle = True
        cpu.copy_(value, non_blocking=False)
        self._enqueue(cpu, kept)

    def _finish_procs(self, *, terminate: bool) -> list[int | None]:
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
        rcs: list[int | None] = []
        for proc in procs:
            try:
                rcs.append(proc.wait())
            except Exception:
                try:
                    proc.kill()
                    proc.wait()
                except Exception:
                    pass
                rcs.append(proc.poll())
        return rcs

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
        # Wake the writer thread and wait for queued chunks to drain, while
        # checking for a producer-side encoder error so a full queue cannot
        # deadlock shutdown.
        while True:
            if self.error is not None:
                error = self.error
                self.abort()
                raise error
            try:
                self.queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        if self.error is not None:
            error = self.error
            self.abort()
            raise error
        rcs = self._finish_procs(terminate=False)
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


# ---------------------------------------------------------------------------
# Main pipeline run
# ---------------------------------------------------------------------------

def _run_silent(cmd: list[str], description: str, log_path: Path | None = None) -> str:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        if log_path is not None:
            log_path.write_text(proc.stdout)
        raise RuntimeError(f"{description} failed (exit {proc.returncode}):\n{proc.stdout[-4000:]}")
    return proc.stdout


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(data, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def chunk_noise_seed(base_seed: int, chunk_start: int, chunk_index: int) -> int:
    """Deterministic per-chunk noise seed; chunk 0 preserves the base seed."""
    base_seed = int(base_seed)
    if chunk_start == 0:
        return base_seed
    digest = hashlib.sha256(
        f"{NOISE_SEED_POLICY}:{base_seed}:{chunk_start}:{chunk_index}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def prepare_work_dir(
    work_dir: Path,
    identity: dict,
    restart: bool,
) -> tuple[dict, Path]:
    """Load/resume or create a persistent chunk work directory + manifest."""
    manifest_path = work_dir / "manifest.json"
    if restart and work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text())
        except Exception as exc:
            raise RuntimeError(
                f"Resume manifest is unreadable: {manifest_path} ({exc}); "
                "use --restart to discard it"
            ) from exc
        for key, value in identity.items():
            if data.get(key) != value:
                raise RuntimeError(
                    f"Cannot resume {work_dir}: saved {key}={data.get(key)!r} "
                    f"does not match current {key}={value!r}. "
                    "Use --restart to discard the saved chunks."
                )
        chunks = data.get("chunks", [])
        valid: list[dict] = []
        expected_start = 0
        valid_names: set[str] = set()
        for idx, entry in enumerate(chunks):
            file_name = entry.get("file") or f"chunk_{idx:05d}.mkv"
            path = work_dir / file_name
            frames = entry.get("frames")
            ok = (
                entry.get("index") == idx
                and entry.get("start") == expected_start
                and isinstance(frames, int) and frames > 0
                and entry.get("end") == expected_start + frames
                and path.is_file()
                and path.stat().st_size == entry.get("size")
            )
            if not ok:
                break
            cleaned = dict(entry)
            cleaned["file"] = file_name
            valid.append(cleaned)
            valid_names.add(file_name)
            expected_start = cleaned["end"]
        if len(valid) != len(chunks):
            data["chunks"] = valid
            data["source_complete"] = False
            data["total_frames"] = valid[-1]["end"] if valid else 0
            _atomic_write_json(manifest_path, data)
        # Drop partial/uncommitted files; committed chunks stay in manifest.
        for path in work_dir.glob("chunk_*.partial.mkv"):
            path.unlink(missing_ok=True)
        for path in work_dir.glob(".grain_chunk_*.tbl"):
            path.unlink(missing_ok=True)
        for path in work_dir.glob("chunk_*.mkv"):
            if path.name not in valid_names:
                path.unlink(missing_ok=True)
        data.setdefault("chunks", valid)
        data.setdefault("source_complete", False)
        data.setdefault("total_frames", valid[-1]["end"] if valid else 0)
        return data, manifest_path

    # Fresh work directory.
    for path in work_dir.glob("chunk_*"):
        path.unlink(missing_ok=True)
    data = dict(identity)
    data.update({
        "version": 1,
        "chunks": [],
        "source_complete": False,
        "total_frames": 0,
    })
    _atomic_write_json(manifest_path, data)
    return data, manifest_path


def _prepend_first(first, rest):
    yield first
    yield from rest


def mux_output(
    chunk_paths: list[Path],
    source: Path,
    media: MediaInfo,
    temp_dir: Path,
    final_path: Path,
    ui: TimelineUI,
) -> None:
    ui.stage(4, "Mux MKV (stitch chunks + preserve original streams)")
    if not chunk_paths:
        raise RuntimeError("No completed chunks to mux")
    if len(chunk_paths) == 1:
        joined = chunk_paths[0]
    else:
        joined = temp_dir / "video_joined.mkv"
        joined.unlink(missing_ok=True)
        cmd = ["mkvmerge", "-q", "-o", str(joined)]
        for index, chunk in enumerate(chunk_paths):
            if index:
                cmd.append("+")
            cmd.append(str(chunk))
        _run_silent(cmd, "mkvmerge chunk stitching")
    # The new video track starts at 0; delay it by the original video stream's
    # container start offset so relative audio/subtitle timing matches source.
    delay_ms = int(round(max(media.video_start, 0.0) * 1000.0))
    tmp_final = temp_dir / "final_remux.mkv"
    tmp_final.unlink(missing_ok=True)
    cmd = ["mkvmerge", "-q", "-o", str(tmp_final), "--no-video", str(source)]
    if delay_ms:
        cmd += ["--sync", f"0:{delay_ms}"]
    cmd.append(str(joined))
    _run_silent(cmd, "mkvmerge final remux")
    os.replace(tmp_final, final_path)
    ui.finish_stage(
        f"mkvmerge remux complete ({len(chunk_paths)} chunk(s)), "
        f"video delay {delay_ms} ms, "
        f"size {final_path.stat().st_size / (1024 ** 3):.2f} GiB"
    )


def verify_output(
    output: Path,
    source: Path,
    media: MediaInfo,
    layout: Layout,
    expected_frames: int,
    ui: TimelineUI,
    grain_preset: str | None = None,
) -> None:
    ui.stage(5, "Verify output")
    data = _probe_json(output, count_packets=True)
    streams = data.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    if len(videos) != 1:
        raise RuntimeError(f"Expected one video stream in output, found {len(videos)}")
    v = videos[0]
    problems = []
    if v.get("codec_name") != "av1":
        problems.append(f"codec={v.get('codec_name')} (expected av1)")
    if (int(v.get("width", 0)), int(v.get("height", 0))) != (layout.output_w, layout.output_h):
        problems.append(
            f"size={v.get('width')}x{v.get('height')} "
            f"(expected {layout.output_w}x{layout.output_h})"
        )
    if v.get("pix_fmt") != "yuv420p10le":
        problems.append(f"pix_fmt={v.get('pix_fmt')} (expected yuv420p10le)")
    if v.get("color_range") != "tv":
        problems.append(f"color_range={v.get('color_range')} (expected tv)")
    if v.get("color_space") != "bt709":
        problems.append(f"color_space={v.get('color_space')} (expected bt709)")
    if v.get("color_transfer") != "bt709":
        problems.append(f"color_transfer={v.get('color_transfer')} (expected bt709)")
    if v.get("color_primaries") != "bt709":
        problems.append(f"color_primaries={v.get('color_primaries')} (expected bt709)")
    fps = _parse_fraction(v.get("avg_frame_rate")) or _parse_fraction(v.get("r_frame_rate"))
    if fps != media.fps:
        problems.append(f"fps={fps} (expected {media.fps})")
    packets = int(v.get("nb_read_packets") or 0)
    if packets and expected_frames and packets != expected_frames:
        problems.append(f"frames={packets} (written {expected_frames})")

    # Non-video streams copied from source: compare by type/codec in order.
    def non_video_sig(stream_list: list[dict]) -> list[tuple[str, str]]:
        return [
            (str(s.get("codec_type")), str(s.get("codec_name")))
            for s in stream_list if s.get("codec_type") != "video"
        ]

    out_sig = non_video_sig(streams)
    src_sig = non_video_sig(media.streams)
    if out_sig != src_sig:
        problems.append(f"non-video streams {out_sig} != source {src_sig}")
    if grain_preset is not None:
        try:
            trace = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(output),
                 "-map", "0:v:0", "-c", "copy", "-bsf:v", "trace_headers",
                 "-frames:v", "1", "-f", "null", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=60,
            )
            headers = trace.stderr
        except Exception as exc:
            headers = ""
            problems.append(f"could not inspect film grain headers: {exc}")
        if headers:
            present = any(
                "film_grain_params_present" in line and line.rstrip().endswith("= 1")
                for line in headers.splitlines()
            )
            applies = any(
                "apply_grain" in line and line.rstrip().endswith("= 1")
                for line in headers.splitlines()
            )
            if not (present and applies):
                problems.append(
                    f"expected AV1 FGS preset {grain_preset}, but film grain "
                    "parameters are missing/not applied in the output"
                )
    if problems:
        raise RuntimeError("Output verification failed: " + "; ".join(problems))

    ui.update(frames=1, total_frames=1,
              extra=f"codec av1 10-bit · {layout.output_w}×{layout.output_h} · "
                    f"fps {media.fps} · frames {packets or expected_frames} · "
                    f"colour bt709/tv")
    ui.finish_stage(
        f"AV1 10-bit yuv420p10le {layout.output_w}×{layout.output_h}, "
        f"{packets or expected_frames} frames, "
        f"{media.fps.numerator}/{media.fps.denominator} fps, "
        f"BT.709 limited-range tagged, {len(out_sig)} source non-video stream(s) preserved"
    )


def run(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input MKV not found: {input_path}")
    suffix = MODE_SUFFIX[args.mode]
    default_name = input_path.stem + suffix + ".mkv"
    if args.output:
        output = Path(args.output).expanduser().resolve()
        if args.output.endswith(os.sep) or output.is_dir():
            output_dir = output
            output = output / default_name
        else:
            output_dir = output.parent
    else:
        output_dir = input_path.parent
        output = output_dir / default_name
    if output.suffix.lower() != ".mkv":
        raise SystemExit("Output filename must end in .mkv")
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists: {output} (use --overwrite to replace)")
    output_dir.mkdir(parents=True, exist_ok=True)

    grain_name = getattr(args, "grain_preset", DEFAULT_GRAIN_PRESET)
    if isinstance(grain_name, str):
        try:
            grain_name = parse_grain_preset_arg(grain_name)
        except argparse.ArgumentTypeError as exc:
            raise SystemExit(str(exc)) from exc
    grain_hash = ""
    if grain_name is not None:
        grain_source = grain_preset_path(grain_name)
        if not grain_source.is_file():
            raise SystemExit(
                f"Grain preset file missing: {grain_source} "
                "(expected grav1synth files in grain_presets/grav1synth)"
            )
        grain_hash = hashlib.sha256(grain_source.read_bytes()).hexdigest()
        if shutil.which("SvtAv1EncApp") is None:
            raise SystemExit(
                "--grain-preset requires SvtAv1EncApp on PATH (needed to pass "
                "SVT-AV1 --fgs-table); install SVT-AV1 or pass --grain-preset None"
            )
    work_dir = output_dir / f".{output.stem}.flashvsrplus_work"

    ui = TimelineUI()
    ui.start()
    started = time.monotonic()
    keep_temp = bool(args.keep_temp)
    writer = None
    ok = False
    manifest = None
    manifest_path = None
    prepared = False
    try:
        # 1. Analyze input media
        ui.stage(0, f"Analyze input MKV · {input_path.name}")
        media = probe_media(input_path)
        audio_streams = [s for s in media.streams if s.get("codec_type") == "audio"]
        sub_streams = [s for s in media.streams if s.get("codec_type") == "subtitle"]
        ui.update(frames=1, total_frames=1,
                  extra=f"{media.codec} {media.width}×{media.height} SAR {media.sar} → "
                        f"display {media.disp_width}×{media.disp_height} · "
                        f"fps {media.fps} ({media.fps_source}) · "
                        f"{media.packets} video packets · "
                        f"{len(audio_streams)} audio / {len(sub_streams)} subtitle stream(s)")
        ui.finish_stage(
            f"{media.codec} {media.width}×{media.height} SAR {media.sar}, "
            f"{media.packets} packets, fps {media.fps.numerator}/{media.fps.denominator} "
            f"(effective from {media.fps_source}), "
            f"{len(audio_streams)} audio + {len(sub_streams)} subtitle streams"
        )

        # 2. Geometry
        ui.stage(1, "Detect active picture geometry")
        geom = detect_geometry(input_path, media)
        layout = build_layout(args.mode, geom)
        ui.update(frames=1, total_frames=1,
                  extra=f"active source {geom.crop_w}×{geom.crop_h} at "
                        f"({geom.crop_x},{geom.crop_y}) · model "
                        f"{layout.model_w}×{layout.model_h} · output "
                        f"{layout.output_w}×{layout.output_h}")
        ui.finish_stage(
            f"active {geom.crop_w}×{geom.crop_h} @({geom.crop_x},{geom.crop_y}) "
            f"[{geom.note}]; model {layout.model_w}×{layout.model_h}; "
            f"output {layout.output_w}×{layout.output_h} "
            f"(4x active {layout.active_w4}×{layout.active_h4}, "
            f"pad x{layout.pad_x4}/y{layout.pad_y4}); "
            f"geometry {geom.crop_w}×{geom.crop_h} display-aspect {geom.active_aspect:.4f}"
        )

        # Resumable chunk geometry: whole-millisecond chunk durations avoid
        # accumulation drift when chunks are appended by mkvmerge.
        quantum = media.fps.numerator // gcd(
            media.fps.numerator, 1000 * media.fps.denominator
        )
        chunk_multiple = lcm(quantum, 4)
        requested_frames = max(1, int(round(args.chunk_seconds * float(media.fps))))
        chunk_frames = max(
            chunk_multiple,
            int(round(requested_frames / chunk_multiple)) * chunk_multiple,
        )
        leadin_frames = max(0, int(args.lead_in_frames) // 4 * 4)
        identity = {
            "input": str(input_path),
            "input_size": input_path.stat().st_size,
            "output": str(output),
            "mode": args.mode,
            "fps": f"{media.fps.numerator}/{media.fps.denominator}",
            "model_w": layout.model_w,
            "model_h": layout.model_h,
            "output_w": layout.output_w,
            "output_h": layout.output_h,
            "vf_chain": layout.vf_chain,
            "chunk_frames": chunk_frames,
            "lead_in_frames": leadin_frames,
            "base_seed": BASE_SEED,
            "noise_seed_policy": NOISE_SEED_POLICY,
            "grain_preset": grain_name if grain_name is not None else "None",
            "grain_table_sha256": grain_hash,
            "grain_table_mode": "grav1synth-final-segment-v1",
        }
        manifest, manifest_path = prepare_work_dir(work_dir, identity, args.restart)
        prepared = True
        resumed_chunks = manifest.get("chunks", [])
        resumed_frames = int(
            manifest.get("total_frames")
            or (resumed_chunks[-1]["end"] if resumed_chunks else 0)
        )
        source_complete = bool(manifest.get("source_complete", False))
        total_hint = max(int(media.packets), 1)
        if resumed_chunks:
            print(
                f"Resume: {len(resumed_chunks)} saved chunk(s), "
                f"{resumed_frames} frames already complete in {work_dir}",
                flush=True,
            )
        if source_complete:
            print("Resume: all source chunks are already complete; "
                  "skipping model inference and re-running stitch/mux/verify.", flush=True)

        # 3. Load FlashVSR+ Turbo model
        ui.stage(2, "Load FlashVSR+ Turbo weights and kernels")
        import torch
        from inference import build_inference_pipeline
        from inference.config import HYBRID_B25_ORIGINAL_LAYERS
        from inference.presets import model_paths_for_mode, stream_config_for_mode
        from inference.preprocessing import Uint8TemporalVideoStream

        old_cwd = Path.cwd()
        os.chdir(ROOT)
        try:
            config = stream_config_for_mode(
                "turbo",
                device=args.device,
                decode_every=64,
                tiny_decoder_mode="auto",
                color_correction=True,
                color_correction_chunk_size=8,
                temporal_compression=4,
                seed=BASE_SEED,
            )
            config.stream_cache_pin_memory = True
            config.stream_ffn_chunk_tokens = None
            spatial_blocks = (layout.model_h // 128) * (layout.model_w // 128)
            # Prefetching one original-layer KV cache on a side stream is a
            # win at the standard 4K letterbox geometry, but at larger
            # full-frame models its peak allocation can push the 24 GB card
            # too close to capacity; skip prefetch there.
            config.stream_prefetch_original_cache = spatial_blocks <= 330
            config.sparse_kv_ratio = 3.0
            config.stream_cache_offload_mode = "always"
            if layout.model_scale == 4:
                # Only the five long-window original-attention layers need
                # host offload at this geometry; the 25 short-window sliding
                # caches stay GPU-resident. The two-layer variant measured
                # slower and raised peak VRAM, so keep the five-layer split.
                config.stream_cache_offload_layers = tuple(
                    HYBRID_B25_ORIGINAL_LAYERS
                )
                config.stream_decode_keep_denoiser_resident = True
            else:
                config.stream_cache_offload_layers = ()
                config.stream_cache_offload_mode = "auto"
            t0 = time.monotonic()
            paths = model_paths_for_mode(ROOT, "turbo")
            pipeline = build_inference_pipeline(config, paths)
            if torch.cuda.is_available():
                torch.cuda.synchronize(torch.device(args.device))
            load_s = time.monotonic() - t0
        finally:
            os.chdir(old_cwd)
        ui.update(frames=1, total_frames=1,
                  extra=f"device {args.device} · bf16 · turbo hybrid-b25 · "
                        f"decode_every {config.decoder.decode_every} · temporal compression 4 · "
                        f"KV offload {len(config.stream_cache_offload_layers)} layers")
        ui.finish_stage(f"loaded in {load_s:.2f}s; "
                        f"offload layers={len(config.stream_cache_offload_layers)}, "
                        f"colour correction GPU wavelet chunk=8")

        # 4. Resumable chunked upscale + streaming AV1 encoding
        ui.stage(3, "Upscale + AV1 encode", total_frames=total_hint,
                 start_frames=resumed_frames if resumed_chunks else 0)
        chunks_list = manifest.get("chunks", [])
        if resumed_chunks:
            ui.update(
                frames=resumed_frames,
                extra=f"resumed {len(resumed_chunks)} chunk(s), "
                      f"{resumed_frames} frames saved · model "
                      f"{layout.model_w}×{layout.model_h}",
            )

        model_ctx = {
            "base": 0, "leadin": 0, "model_chunks": 0,
            "writer": None, "chunk_frames": chunk_frames,
        }
        orig_forward = pipeline.bundle.denoiser.forward_stream

        def wrapped_forward(*f_args, **f_kwargs):
            result = orig_forward(*f_args, **f_kwargs)
            model_ctx["model_chunks"] += 1
            estimated = model_ctx["base"] + max(
                0, model_ctx["model_chunks"] * 16 - model_ctx["leadin"]
            )
            estimated = min(
                total_hint,
                model_ctx["base"] + model_ctx["chunk_frames"],
                estimated,
            )
            current_writer = model_ctx["writer"]
            written = current_writer.total_frames if current_writer is not None else 0
            ui.update(frames=max(estimated, model_ctx["base"] + written))
            return result

        pipeline.bundle.denoiser.forward_stream = wrapped_forward
        infer_s = 0.0
        processed_this_run = 0
        try:
            while not source_complete:
                chunks_list = manifest["chunks"]
                completed = int(chunks_list[-1]["end"]) if chunks_list else 0
                if completed >= total_hint:
                    source_complete = True
                    manifest["source_complete"] = True
                    manifest["total_frames"] = completed
                    _atomic_write_json(manifest_path, manifest)
                    break
                leadin_actual = min(leadin_frames, completed)
                decode_start = completed - leadin_actual
                chunk_index = len(chunks_list)
                partial_path = work_dir / f"chunk_{chunk_index:05d}.partial.mkv"
                final_path = work_dir / f"chunk_{chunk_index:05d}.mkv"
                partial_path.unlink(missing_ok=True)
                final_path.unlink(missing_ok=True)
                decode_error: list[str] = []
                chunks_iter = ffmpeg_frame_chunks(
                    input_path, media, geom, layout, work_dir,
                    chunk_frames=16,
                    on_decode_error=decode_error.append,
                    start_frame=decode_start,
                    max_frames=leadin_actual + chunk_frames,
                )
                prefetched_chunks = _PrefetchChunks(chunks_iter, maxsize=1)
                try:
                    first_chunk = next(prefetched_chunks)
                except StopIteration:
                    prefetched_chunks.close()
                    chunks_iter.close()
                    if completed > 0:
                        source_complete = True
                        manifest["source_complete"] = True
                        manifest["total_frames"] = completed
                        _atomic_write_json(manifest_path, manifest)
                        break
                    raise RuntimeError("No frames decoded from input video")
                input_chunks = _prepend_first(first_chunk, prefetched_chunks)
                input_stream = Uint8TemporalVideoStream(
                    input_chunks, config.temporal_compression, 4
                )
                label = (
                    f"chunk {chunk_index + 1} · model "
                    f"{layout.model_w}×{layout.model_h}"
                )
                chunk_grain_table = None
                if grain_name is not None:
                    chunk_grain_table = work_dir / f".grain_chunk_{chunk_index:05d}.tbl"
                    write_chunk_grain_table(grain_name, completed, chunk_grain_table)
                writer = AV1Writer(
                    partial_path, layout, media.fps, ui,
                    skip_frames=leadin_actual,
                    progress_base=completed,
                    label=label,
                    grain_table=chunk_grain_table,
                )
                model_ctx.update({
                    "base": completed,
                    "leadin": leadin_actual,
                    "model_chunks": 0,
                    "writer": writer,
                })

                def runner_progress(message: str) -> None:
                    if "Decode segment" in message and "worker" not in message:
                        ui.update(extra=f"{label} · {message}")

                chunk_seed = chunk_noise_seed(BASE_SEED, completed, chunk_index)
                config.seed = chunk_seed
                pipeline.config.seed = chunk_seed
                t_chunk = time.monotonic()
                try:
                    pipeline.runner.run(
                        input_stream,
                        None,
                        progress=runner_progress,
                        segment_writer=writer,
                        output_frame_limit=None,
                    )
                    partial_video, written_chunk = writer.close()
                except BaseException:
                    writer.abort()
                    raise
                finally:
                    input_stream.close()
                    try:
                        input_chunks.close()
                    except Exception:
                        pass
                    try:
                        prefetched_chunks.close()
                    except Exception:
                        pass
                    try:
                        chunks_iter.close()
                    except Exception:
                        pass
                infer_s += time.monotonic() - t_chunk
                model_ctx["writer"] = None
                writer = None
                if decode_error:
                    raise RuntimeError(f"Input decode failed: {decode_error[-1]}")
                if written_chunk == 0:
                    partial_path.unlink(missing_ok=True)
                    if completed == 0:
                        raise RuntimeError("FlashVSR+ produced no frames")
                    source_complete = True
                    manifest["source_complete"] = True
                    manifest["total_frames"] = completed
                    _atomic_write_json(manifest_path, manifest)
                    break
                os.replace(partial_video, final_path)
                if chunk_grain_table is not None:
                    chunk_grain_table.unlink(missing_ok=True)
                size = final_path.stat().st_size
                entry = {
                    "index": chunk_index,
                    "start": completed,
                    "end": completed + written_chunk,
                    "frames": written_chunk,
                    "file": final_path.name,
                    "size": size,
                }
                chunks_list.append(entry)
                manifest["chunks"] = chunks_list
                manifest["total_frames"] = entry["end"]
                if written_chunk < chunk_frames:
                    source_complete = True
                    manifest["source_complete"] = True
                _atomic_write_json(manifest_path, manifest)
                processed_this_run += written_chunk
                ui.update(
                    frames=entry["end"],
                    extra=f"saved chunk {chunk_index + 1} "
                          f"({written_chunk} frames, {size / 1e6:.1f} MB) · model "
                          f"{layout.model_w}×{layout.model_h}",
                )
        finally:
            pipeline.bundle.denoiser.forward_stream = orig_forward

        chunks_list = manifest["chunks"]
        written_frames = int(
            manifest.get("total_frames")
            or (chunks_list[-1]["end"] if chunks_list else 0)
        )
        if written_frames <= 0:
            raise RuntimeError("FlashVSR+ produced no frames")
        ui.update(frames=written_frames, total_frames=written_frames)
        extra_resume = (
            f"; {processed_this_run} frames processed this run"
            if processed_this_run else "; resumed from completed chunks"
        )
        ui.finish_stage(
            f"{written_frames} frames across {len(chunks_list)} resumable chunk(s), "
            f"inference wall this run {format_duration(infer_s)}"
            f"{extra_resume}"
        )

        # 5. Stitch completed chunks and preserve all original non-video streams.
        chunk_paths = [work_dir / entry["file"] for entry in chunks_list]
        mux_output(chunk_paths, input_path, media, work_dir, output, ui)

        # 6. Verify container/video properties.
        verify_output(output, input_path, media, layout, written_frames, ui,
                      grain_preset=grain_name)

        ok = True
        total_elapsed = time.monotonic() - started
        print(
            f"\nDone: {output}\n"
            f"  video: AV1 10-bit yuv420p10le BT.709 limited, "
            f"{layout.output_w}×{layout.output_h}, "
            f"{written_frames} frames at {media.fps.numerator}/{media.fps.denominator} fps, "
            f"libsvtav1 preset 3 crf 32 tune=0:enable-variance-boost=1\n"
            f"  film grain: " + (
                f"AV1 FGS preset {grain_name} (grav1synth, final steady-state segment)"
                if grain_name is not None else "disabled (None)"
            ) + "\n"
            f"  chunks: {len(chunks_list)} resumable chunk(s) of up to {chunk_frames} frames "
            f"(lead-in warm-up {leadin_frames} frames)\n"
            f"  all original non-video streams/metadata preserved via mkvmerge; "
            f"total elapsed {format_duration(total_elapsed)}",
            flush=True,
        )
        return 0
    finally:
        ui.close()
        if ok:
            if keep_temp:
                print(f"Kept work directory: {work_dir}")
            else:
                shutil.rmtree(work_dir, ignore_errors=True)
        elif prepared and work_dir.exists():
            print(f"\nWork directory kept for resume: {work_dir}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FlashVSR+ Turbo DVD MKV upscaler with streaming AV1 encoding and stream-preserving MKV remux.",
    )
    parser.add_argument("input", help="Input MKV containing a ripped DVD or clip of one")
    parser.add_argument(
        "--mode", "-m", choices=sorted(MODE_SUFFIX), required=True,
        help="2x raw, 4x raw, 4x-2x raw (4x model, Lanczos downscale to 2x), "
             "or 4x-3x raw (4x model, Lanczos downscale to 3x)",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output MKV path or destination directory (default: next to input with mode suffix)",
    )
    parser.add_argument("--device", default="cuda:0", help="CUDA device (default: cuda:0)")
    parser.add_argument(
        "--chunk-seconds", type=float, default=300.0,
        help="Resumable chunk duration in seconds; completed chunks are saved "
             "and reused after interruption (default: 300)",
    )
    parser.add_argument(
        "--lead-in-frames", type=int, default=128,
        help="Warm-up source frames before each resumed chunk boundary to refill "
             "model temporal context; rounded down to a multiple of 4 (default: 128)",
    )
    parser.add_argument(
        "--grain-preset", default=DEFAULT_GRAIN_PRESET, type=parse_grain_preset_arg,
        metavar="NAME|None",
        help="Fixed grav1synth AV1 FGS preset to embed in the final output "
             f"(default: {DEFAULT_GRAIN_PRESET}, Fujifilm Eterna 250D). "
             "Pass None to disable film grain synthesis. Choices: "
             + ", ".join(GRAIN_PRESETS) + ", None",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing final output")
    parser.add_argument(
        "--restart", action="store_true",
        help="Discard any existing resume work directory for this output and start over",
    )
    parser.add_argument(
        "--keep-temp", action="store_true",
        help="Keep the work/chunk directory (including after success)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Automatically use the repository virtualenv when invoked with another
    # Python interpreter, so the CLI works from the repo root without setup.
    venv_python = ROOT / ".venv/bin/python"
    if (
        not os.environ.get("_DVD_UPSCALE_VENV")
        and venv_python.exists()
        and Path(sys.executable).resolve() != venv_python.resolve()
    ):
        os.environ["_DVD_UPSCALE_VENV"] = "1"
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])
    args = parse_args(argv)
    if args.chunk_seconds <= 0:
        raise SystemExit("--chunk-seconds must be positive")
    if args.lead_in_frames < 0:
        raise SystemExit("--lead-in-frames must be non-negative")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
