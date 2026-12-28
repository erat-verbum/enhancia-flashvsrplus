"""Media probing, active-picture geometry and model layout."""
from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .errors import ChunkAborted
from .utils import run_process

MODES = ("2x", "4x", "4x-2x", "4x-3x")
MODE_OUTPUT_CANVAS = {
    "2x": (2048, 1152),
    "4x": (4096, 2304),
    "4x-2x": (2048, 1152),
    "4x-3x": (3072, 1728),
}
INPUT_PIXELS = ("native",)
FULL_CANVAS_4X = (4096, 2304)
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
    display_w: int
    display_h: int
    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    letterboxed: bool
    pillarboxed: bool
    active_aspect: float
    note: str


@dataclass
class Layout:
    mode: str
    model_scale: int
    input_pixels: str
    input_w: int
    input_h: int
    decode_crop_x: int
    decode_crop_y: int
    decode_crop_w: int
    decode_crop_h: int
    model_w: int
    model_h: int
    output_w: int
    output_h: int
    active_w: int
    active_h: int
    pad_x: int
    pad_y: int
    vf_chain: str


def parse_fraction(value: str | None) -> Fraction | None:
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


def probe_json(path: Path, count_packets: bool = False, control=None) -> dict:
    cmd = ["ffprobe", "-v", "error"]
    if count_packets:
        cmd.append("-count_packets")
    cmd += [
        "-show_entries",
        "stream=index,codec_type,codec_name,width,height,sample_aspect_ratio,"
        "display_aspect_ratio,r_frame_rate,avg_frame_rate,pix_fmt,field_order,"
        "start_time,duration,nb_read_packets,nb_frames,color_range,color_space,"
        "color_transfer,color_primaries,channels,channel_layout:"
        "stream_tags:stream_disposition=default,forced,attached_pic:"
        "format=duration,start_time,size,bit_rate:format_tags",
        "-of", "json", str(path),
    ]
    _rc, out, _err = run_process(
        cmd,
        control=control,
        merge_stderr=False,
        description=f"ffprobe {path}",
    )
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path}") from exc


def is_attached_picture(stream: dict) -> bool:
    disposition = stream.get("disposition") or {}
    value = disposition.get("attached_pic", 0)
    try:
        return bool(int(value))
    except (TypeError, ValueError):
        return bool(value)


def probe_media(path: Path, control=None) -> MediaInfo:
    path = Path(path)
    data = probe_json(path, count_packets=True, control=control)
    streams = data.get("streams", [])
    video_streams = [
        s for s in streams
        if s.get("codec_type") == "video" and not is_attached_picture(s)
    ]
    if not video_streams:
        raise RuntimeError(f"No video stream found in {path}")
    if len(video_streams) > 1:
        raise RuntimeError(
            f"Expected one video stream in {path}, found {len(video_streams)}"
        )
    v = video_streams[0]
    try:
        width, height = int(v["width"]), int(v["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"ffprobe reported no usable video dimensions for {path}"
        ) from exc
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions {width}x{height} in {path}")
    sar = parse_fraction(v.get("sample_aspect_ratio")) or Fraction(1, 1)
    disp_w = int(round(width * sar))
    if disp_w % 2:
        disp_w += 1 if disp_w > width else -1
    disp_h = height

    tags = v.get("tags", {})
    try:
        packets = int(v.get("nb_read_packets") or v.get("nb_frames") or 0)
    except (TypeError, ValueError):
        packets = 0
    vdur = _parse_tag_duration(v.get("duration"))
    for key, value in tags.items():
        if key.startswith("DURATION"):
            vdur = _parse_tag_duration(str(value))
            break
    try:
        fmt_duration = float(data.get("format", {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        fmt_duration = 0.0
    try:
        vstart = float(v.get("start_time") or 0.0)
    except (TypeError, ValueError):
        vstart = 0.0
    if vdur is not None and vdur <= 0:
        vdur = None
    if not vdur and fmt_duration:
        # Without a track DURATION tag, the container duration includes the
        # video start offset.
        vdur = max(fmt_duration - max(vstart, 0.0), 0.001)

    fps_candidates: list[tuple[Fraction, str]] = []
    if packets and vdur and vdur > 0:
        fps_candidates.append((
            Fraction(packets, 1) / Fraction(str(vdur)).limit_denominator(10**6),
            f"packets/video-duration ({packets}/{vdur:.3f}s)",
        ))
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = v.get(key)
        if raw:
            try:
                num, den = raw.split("/")
                if int(num) > 0 and float(den) != 0:
                    fps_candidates.append((Fraction(int(num), int(den)), key))
            except (ValueError, ZeroDivisionError):
                pass
    fps = None
    fps_source = ""
    for candidate, source in fps_candidates:
        if candidate <= 0:
            continue
        best = min(
            STANDARD_FPS,
            key=lambda item: abs(float(item) - float(candidate)) / float(item),
        )
        if abs(float(best) - float(candidate)) / float(best) <= 0.02:
            fps = best
            fps_source = (
                f"{source} effective={float(candidate):.6f} snapped={best}"
            )
            break
        if fps is None:
            fps = candidate.limit_denominator(1001)
            fps_source = f"{source} effective={float(candidate):.6f}"
    if fps is None or fps <= 0:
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


def count_video_frames(path: Path, control=None) -> int:
    """Count decoded non-attached video frames with an independent ffprobe pass."""
    path = Path(path)
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "V:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "json", str(path),
    ]
    _rc, out, _err = run_process(
        cmd,
        control=control,
        merge_stderr=False,
        description=f"ffprobe frame count for {path}",
    )
    try:
        streams = json.loads(out).get("streams", [])
        frames = int(streams[0].get("nb_read_frames") or 0)
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError(f"ffprobe did not report a frame count for {path}") from exc
    if frames <= 0:
        raise RuntimeError(f"Input video has no countable frames: {path}")
    return frames


def _round_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def _sample_luma(
    path: Path, media: MediaInfo, control=None
) -> tuple[list[float], list[float]]:
    """Decode a few seek samples at display size and average luma."""
    import numpy as np

    rows_acc: list[list[float]] = []
    cols_acc: list[list[float]] = []
    # Avoid the very first/last frames which are often a black fade or card.
    span = max(media.video_duration - 1.0, 0.1)
    positions = [
        media.video_start + span * fraction
        for fraction in (0.12, 0.28, 0.5, 0.72, 0.88)
    ]
    frame_bytes = media.disp_width * media.disp_height
    for t in positions:
        if control is not None and control.abort_requested:
            raise ChunkAborted()
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin",
            "-ss", f"{max(t, 0.0):.3f}",
            "-i", str(path), "-map", "0:V:0", "-frames:v", "1",
            "-vf",
            f"scale={media.disp_width}:{media.disp_height}:flags=bicubic,format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
        try:
            _rc, raw, _err = run_process(
                cmd,
                control=control,
                merge_stderr=True,
                description=f"ffmpeg luma sample for {path}",
                binary=True,
            )
        except ChunkAborted:
            raise
        except RuntimeError:
            continue
        if not isinstance(raw, bytes) or len(raw) < frame_bytes:
            continue
        gray = np.frombuffer(raw[:frame_bytes], dtype=np.uint8).reshape(
            media.disp_height, media.disp_width
        ).astype(np.float32)
        rows_acc.append(gray.mean(axis=1).tolist())
        cols_acc.append(gray.mean(axis=0).tolist())
    if not rows_acc:
        return [], []
    # A high percentile keeps real picture rows visible if one sample is a
    # dark scene, while static black bars remain near zero in every sample.
    rows = np.percentile(np.asarray(rows_acc, dtype=np.float32), 75, axis=0).tolist()
    cols = np.percentile(np.asarray(cols_acc, dtype=np.float32), 75, axis=0).tolist()
    return rows, cols


def geometry_from_luma(
    rows: list[float],
    cols: list[float],
    display_w: int,
    display_h: int,
    threshold: float = 3.0,
) -> Geometry:
    if rows:
        ys = [i for i, value in enumerate(rows) if value > threshold]
        xs = [i for i, value in enumerate(cols) if value > threshold]
    else:
        ys, xs = [], []
    if not ys or not xs:
        return Geometry(
            display_w, display_h, 0, 0, display_w, display_h,
            False, False, display_w / max(display_h, 1), "no-sample/full frame",
        )

    ay0, ay1 = ys[0], ys[-1] + 1
    ax0, ax1 = xs[0], xs[-1] + 1
    active_h = ay1 - ay0
    active_w = ax1 - ax0
    letterboxed = (
        active_w >= 0.92 * display_w
        and 0.40 * display_h <= active_h <= 0.92 * display_h
    )
    pillarboxed = (
        active_h >= 0.92 * display_h
        and 0.40 * display_w <= active_w <= 0.92 * display_w
    )

    if letterboxed and not pillarboxed:
        detected_aspect = display_w / max(active_h, 1)
        note = (
            f"letterbox detected rows {ay0}-{ay1} ({active_h}px, "
            f"aspect {detected_aspect:.3f})"
        )
        if 2.05 <= detected_aspect <= 2.55:
            # Standard DVD cinematic letterbox: centered 16:7 active area.
            target_h = int(round(display_w * 7.0 / 16.0 / 4.0)) * 4
            if 0 < target_h <= display_h:
                crop_h = target_h
                crop_y = (display_h - crop_h) // 2
                return Geometry(
                    display_w, display_h, 0, crop_y, display_w, crop_h,
                    True, False, display_w / crop_h,
                    note + f" -> standard 16:7 crop {display_w}x{crop_h} at y={crop_y}",
                )
        crop_y = (ay0 // 2) * 2
        crop_h = ((ay1 - crop_y) // 2) * 2
        crop_h = min(crop_h, display_h - crop_y)
        return Geometry(
            display_w, display_h, 0, crop_y, display_w, crop_h,
            True, False, display_w / max(crop_h, 1),
            note + f" -> detected crop {display_w}x{crop_h} at y={crop_y}",
        )

    if pillarboxed and not letterboxed:
        crop_x = (ax0 // 2) * 2
        crop_w = min(((ax1 - crop_x) // 2) * 2, display_w - crop_x)
        note = (
            f"pillarbox detected cols {ax0}-{ax1} ({active_w}px, "
            f"aspect {active_w / max(active_h, 1):.3f})"
        )
        return Geometry(
            display_w, display_h, crop_x, 0, crop_w, display_h,
            False, True, crop_w / max(display_h, 1),
            note + f" -> crop {crop_w}x{display_h} at x={crop_x}",
        )

    note = (
        f"active picture rows {ay0}-{ay1}, cols {ax0}-{ax1}; "
        "using full display frame"
    )
    return Geometry(
        display_w, display_h, 0, 0, display_w, display_h,
        False, False, display_w / max(display_h, 1), note,
    )


def detect_geometry(path: Path, media: MediaInfo, control=None) -> Geometry:
    rows, cols = _sample_luma(Path(path), media, control=control)
    return geometry_from_luma(
        rows, cols, media.disp_width, media.disp_height
    )


def map_display_span_to_storage(
    start: int, size: int, storage_dim: int, display_dim: int
) -> tuple[int, int]:
    """Map a half-open display span onto storage pixels."""
    if storage_dim == display_dim:
        return start, size
    x0 = int(round(start * storage_dim / display_dim))
    x1 = int(round((start + size) * storage_dim / display_dim))
    x0 = max(0, min(storage_dim - 1, x0))
    x1 = max(x0 + 1, min(storage_dim, x1))
    return x0, x1 - x0


def _pad_filter(w: int, h: int, px: int, py: int) -> str:
    if px or py:
        return f"pad={w}:{h}:{px}:{py}:color=black,"
    return ""


def build_layout(
    mode: str,
    geom: Geometry,
    media: MediaInfo | None = None,
    input_pixels: str = "native",
) -> Layout:
    """Choose model geometry, native storage crop and full-canvas output chain."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if input_pixels not in INPUT_PIXELS:
        if input_pixels == "square":
            raise ValueError(
                "input_pixels 'square' is not supported yet; use 'native'"
            )
        raise ValueError(f"Unknown input pixels mode: {input_pixels}")
    if geom.crop_w <= 0 or geom.crop_h <= 0:
        raise RuntimeError("Active crop geometry must be positive")

    def fit_canvas(canvas_w: int, canvas_h: int) -> tuple[int, int, int, int]:
        aspect = geom.crop_w / max(geom.crop_h, 1)
        if geom.letterboxed and not geom.pillarboxed and 2.05 <= aspect <= 2.55:
            active_w = canvas_w
            active_h = int(round(canvas_w * 7.0 / 16.0 / 2.0)) * 2
        elif (
            not geom.letterboxed and not geom.pillarboxed
            and abs(aspect - 16 / 9) < 0.08
        ):
            active_w, active_h = canvas_w, canvas_h
        elif aspect >= canvas_w / canvas_h:
            active_w = canvas_w
            active_h = min(canvas_h, int(round(canvas_w / aspect / 2.0)) * 2)
        else:
            active_h = canvas_h
            active_w = min(canvas_w, int(round(canvas_h * aspect / 2.0)) * 2)
        active_w = max(2, min(canvas_w, active_w))
        active_h = max(2, min(canvas_h, active_h))
        pad_x = (canvas_w - active_w) // 2
        pad_y = (canvas_h - active_h) // 2
        return active_w, active_h, pad_x, pad_y

    active_w4, active_h4, _pad_x4, _pad_y4 = fit_canvas(*FULL_CANVAS_4X)
    output_w, output_h = MODE_OUTPUT_CANVAS[mode]
    active_w, active_h, pad_x, pad_y = fit_canvas(output_w, output_h)
    model_scale = 2 if mode == "2x" else 4

    # Local working-resolution layout: 11/16 of the 4x active width, rounded
    # to 256 multiples (128 for the half-size 2x grid).
    model_w4 = max(256, _round_multiple(active_w4 * 11.0 / 16.0, 256))
    model_h4 = max(256, _round_multiple(active_h4, 256))
    model_w, model_h = (
        (model_w4 // 2, model_h4 // 2)
        if model_scale == 2 else (model_w4, model_h4)
    )

    if mode in ("4x-2x", "4x-3x"):
        chain = (
            f"scale={active_w4}:{active_h4}:flags=lanczos,"
            f"scale={active_w}:{active_h}:flags=lanczos,"
            + _pad_filter(output_w, output_h, pad_x, pad_y)
        )
    else:
        chain = (
            f"scale={active_w}:{active_h}:flags=lanczos,"
            + _pad_filter(output_w, output_h, pad_x, pad_y)
        )
    if (
        active_w > output_w or active_h > output_h
        or pad_x < 0 or pad_y < 0
        or pad_x + active_w > output_w
        or pad_y + active_h > output_h
    ):
        raise RuntimeError("invalid layout padding")
    chain += (
        "zscale=matrixin=gbr:matrix=709:range=limited,"
        "format=yuv420p10le,"
        "setparams=color_primaries=bt709:color_trc=bt709:"
        "colorspace=bt709:range=tv"
    )

    if media is not None:
        decode_x, decode_w = map_display_span_to_storage(
            geom.crop_x, geom.crop_w, media.width, media.disp_width
        )
        decode_y, decode_h = map_display_span_to_storage(
            geom.crop_y, geom.crop_h, media.height, media.disp_height
        )
    else:
        decode_x, decode_y = geom.crop_x, geom.crop_y
        decode_w, decode_h = geom.crop_w, geom.crop_h
    if decode_w <= 0 or decode_h <= 0:
        raise RuntimeError("Active crop geometry must be positive")

    return Layout(
        mode=mode,
        model_scale=model_scale,
        input_pixels="native",
        input_w=decode_w,
        input_h=decode_h,
        decode_crop_x=decode_x,
        decode_crop_y=decode_y,
        decode_crop_w=decode_w,
        decode_crop_h=decode_h,
        model_w=model_w,
        model_h=model_h,
        output_w=output_w,
        output_h=output_h,
        active_w=active_w,
        active_h=active_h,
        pad_x=pad_x,
        pad_y=pad_y,
        vf_chain=chain,
    )


def decode_filter(
    media: MediaInfo,
    geom: Geometry,
    layout: Layout,
    start_frame: int = 0,
    max_frames: int | None = None,
) -> str:
    """Return the ffmpeg filter chain yielding native active storage pixels."""
    fps_text = f"{media.fps.numerator}/{media.fps.denominator}"
    filters = [f"fps={fps_text}"]
    if start_frame > 0 or max_frames is not None:
        trim_end = (
            f":end_frame={start_frame + max_frames}"
            if max_frames is not None else ""
        )
        filters.append(f"trim=start_frame={start_frame}{trim_end}")
        filters.append("setpts=PTS-STARTPTS")
    filters.append("format=rgb24")
    filters.append(
        f"crop={layout.decode_crop_w}:{layout.decode_crop_h}:"
        f"{layout.decode_crop_x}:{layout.decode_crop_y}"
    )
    return ",".join(filters)
