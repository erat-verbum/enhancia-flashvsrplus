"""Resumable end-to-end FlashVSR+ Turbo -> AV1 -> remux -> verify pipeline."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from math import gcd, lcm
from pathlib import Path

from . import checkpoints, frames, grain, media as media_mod, model
from .config import DEFAULT_GRAIN_DIR, DEFAULT_MODEL_ROOT
from .control import JobControl
from .errors import ChunkAborted
from .jobspec import JobOptions
from .media import Layout, MediaInfo, build_layout, detect_geometry, probe_json, probe_media
from .progress import TimelineUI, format_duration
from .utils import (
    file_sha256,
    publish_file,
    remove_path,
    run_process,
    write_json_atomic,
)
from .writer import AV1Writer


class RunOutcome(str, Enum):
    COMPLETED = "completed"
    STOPPED = "stopped"


@dataclass
class RunResult:
    outcome: RunOutcome
    output_path: Path | None
    frames: int
    chunks_total: int
    chunks_reused: int
    processed_frames: int
    elapsed_seconds: float


def probe_source_frames(input_path: Path, control: JobControl | None = None) -> int:
    return media_mod.count_video_frames(input_path, control=control)


def _load_runtime(model_root: Path, layout: Layout, device: str, *, seed: int = 1):
    return model.create_runtime(model_root, layout, device, seed=seed)


def _release_runtime(runtime) -> None:
    model.release_runtime(runtime)


def _run_inference(
    runtime,
    batches,
    writer,
    *,
    chunk_seed: int,
    abort_check,
    progress,
):
    return model.run_chunk_inference(
        runtime,
        batches,
        writer,
        chunk_seed=chunk_seed,
        abort_check=abort_check,
        progress=progress,
    )


def _prepend_first(first, rest):
    yield first
    yield from rest


def _run_command(
    cmd: list[str],
    description: str,
    control: JobControl | None = None,
    *,
    merge_stderr: bool = True,
    allowed_codes: tuple[int, ...] = (0,),
) -> str:
    _rc, out, _err = run_process(
        cmd,
        control=control,
        allowed_codes=allowed_codes,
        merge_stderr=merge_stderr,
        description=description,
    )
    return out if isinstance(out, str) else out.decode(errors="replace")


def chunk_noise_seed(base_seed: int, chunk_start: int, chunk_index: int) -> int:
    """Deterministic per-chunk noise seed; chunk 0 preserves the base seed."""
    base_seed = int(base_seed)
    if chunk_start == 0:
        return base_seed
    digest = hashlib.sha256(
        f"{model.NOISE_SEED_POLICY}:{base_seed}:{chunk_start}:{chunk_index}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def mux_output(
    chunk_paths: list[Path],
    source: Path,
    media: MediaInfo,
    temp_dir: Path,
    final_path: Path,
    ui: TimelineUI,
    control: JobControl | None = None,
) -> None:
    ui.stage(4, "Mux MKV (stitch chunks + preserve original streams)")
    if not chunk_paths:
        raise RuntimeError("No completed chunks to mux")
    if len(chunk_paths) == 1:
        joined = chunk_paths[0]
    else:
        joined = Path(temp_dir) / "video_joined.mkv"
        joined.unlink(missing_ok=True)
        cmd = ["mkvmerge", "-q", "-o", str(joined)]
        for index, chunk in enumerate(chunk_paths):
            if index:
                cmd.append("+")
            cmd.append(str(chunk))
        _run_command(
            cmd, "mkvmerge chunk stitching", control, allowed_codes=(0, 1)
        )
    delay_ms = int(round(media.video_start * 1000.0))
    final_path = Path(final_path)
    tmp_final = Path(temp_dir) / f".final.{os.getpid()}.{uuid.uuid4().hex}.mkv"
    tmp_final.unlink(missing_ok=True)
    cmd = ["mkvmerge", "-q", "-o", str(tmp_final), "--no-video", str(source)]
    if delay_ms:
        cmd += ["--sync", f"0:{delay_ms}"]
    cmd.append(str(joined))
    try:
        _run_command(cmd, "mkvmerge final remux", control, allowed_codes=(0, 1))
        os.replace(tmp_final, final_path)
    except BaseException:
        tmp_final.unlink(missing_ok=True)
        raise
    ui.finish_stage(
        f"mkvmerge remux complete ({len(chunk_paths)} chunk(s)), "
        f"video delay {delay_ms} ms, "
        f"size {final_path.stat().st_size / (1024 ** 3):.2f} GiB"
    )


def _meaningful_tags(tags: dict) -> dict:
    ignored_roots = {
        "encoder", "creation_time", "duration", "number_of_frames",
        "number_of_bytes", "bps", "source_id", "_statistics",
    }
    result = {}
    for key, value in (tags or {}).items():
        lowered = str(key).lower()
        root = (
            "_statistics"
            if lowered.startswith("_statistics")
            else lowered.split("-", 1)[0]
        )
        if root in ignored_roots:
            continue
        result[lowered] = str(value)
    return result


def non_video_metadata(stream_list: list[dict]) -> list[dict]:
    result = []
    for stream in stream_list:
        if stream.get("codec_type") == "video":
            continue
        disposition = stream.get("disposition", {})
        result.append({
            "codec_type": str(stream.get("codec_type")),
            "codec_name": str(stream.get("codec_name")),
            "channels": stream.get("channels"),
            "channel_layout": stream.get("channel_layout"),
            "default": int(disposition.get("default", 0) or 0),
            "forced": int(disposition.get("forced", 0) or 0),
            "tags": _meaningful_tags(stream.get("tags", {})),
        })
    return result


def validate_output_probe(
    data: dict,
    media: MediaInfo,
    layout: Layout,
    expected_frames: int,
) -> list[str]:
    streams = data.get("streams", [])
    videos = [
        s for s in streams
        if s.get("codec_type") == "video"
        and not media_mod.is_attached_picture(s)
    ]
    if len(videos) != 1:
        return [f"Expected one video stream in output, found {len(videos)}"]
    v = videos[0]
    problems: list[str] = []
    if v.get("codec_name") != "av1":
        problems.append(f"codec={v.get('codec_name')} (expected av1)")
    if (int(v.get("width", 0)), int(v.get("height", 0))) != (
        layout.output_w, layout.output_h
    ):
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
        problems.append(
            f"color_transfer={v.get('color_transfer')} (expected bt709)"
        )
    if v.get("color_primaries") != "bt709":
        problems.append(
            f"color_primaries={v.get('color_primaries')} (expected bt709)"
        )
    fps = media_mod.parse_fraction(v.get("avg_frame_rate")) or media_mod.parse_fraction(
        v.get("r_frame_rate")
    )
    if fps != media.fps:
        problems.append(f"fps={fps} (expected {media.fps})")
    packets = int(v.get("nb_read_packets") or 0)
    if expected_frames and packets != expected_frames:
        problems.append(f"frames={packets} (written {expected_frames})")

    out_sig = non_video_metadata(streams)
    src_sig = non_video_metadata(media.streams)
    if [(s["codec_type"], s["codec_name"]) for s in out_sig] != [
        (s["codec_type"], s["codec_name"]) for s in src_sig
    ]:
        problems.append(
            "non-video streams "
            f"{[(s['codec_type'], s['codec_name']) for s in out_sig]} != source "
            f"{[(s['codec_type'], s['codec_name']) for s in src_sig]}"
        )
    elif out_sig != src_sig:
        problems.append("preserved non-video stream metadata differs from source")
    source_format_tags = _meaningful_tags(media.format_tags)
    output_format_tags = _meaningful_tags(data.get("format", {}).get("tags", {}))
    for key, value in source_format_tags.items():
        if output_format_tags.get(key) != value:
            problems.append(f"format tag {key!r} not preserved")
    return problems


def _without_ids(value):
    if isinstance(value, dict):
        return {
            k: _without_ids(v)
            for k, v in value.items()
            if k not in {"uid", "num", "id"}
        }
    if isinstance(value, list):
        return [_without_ids(v) for v in value]
    return value


def metadata_signature(doc: dict) -> dict:
    """Normalized non-video metadata signature from ``mkvmerge -J``."""
    tracks = []
    for track in doc.get("tracks", []):
        if track.get("type") == "video":
            continue
        props = track.get("properties", {})
        tracks.append({
            "type": track.get("type"),
            "codec": track.get("codec"),
            "codec_id": props.get("codec_id"),
            "language": props.get("language"),
            "track_name": props.get("track_name"),
            "default": bool(props.get("default_track")),
            "forced": bool(props.get("forced_track")),
            "enabled": bool(props.get("enabled_track")),
            "channels": props.get("audio_channels"),
            "sample_rate": props.get("audio_sampling_frequency"),
        })
    return {
        "tracks": tracks,
        "chapters": _without_ids(doc.get("chapters", [])),
        "attachments": _without_ids(doc.get("attachments", [])),
    }


def validate_output_metadata(source_doc: dict, output_doc: dict) -> list[str]:
    problems: list[str] = []
    src = metadata_signature(source_doc)
    out = metadata_signature(output_doc)
    for key in src:
        if src[key] != out[key]:
            problems.append(
                f"preserved metadata '{key}' mismatch: output != source"
            )
    return problems


def _mkvmerge_json(path: Path, control: JobControl | None = None) -> dict:
    text = _run_command(
        ["mkvmerge", "-J", str(path)],
        f"mkvmerge metadata inspection ({Path(path).name})",
        control,
        merge_stderr=False,
        allowed_codes=(0, 1),
    )
    return json.loads(text)


def inspect_grain_headers(
    output: Path,
    grain_preset: str | None,
    control: JobControl | None = None,
    expected_seed: int | None = None,
) -> list[str]:
    problems: list[str] = []
    try:
        headers = _run_command(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "info", "-nostdin",
                "-i", str(output), "-map", "0:V:0", "-c", "copy",
                "-bsf:v", "trace_headers", "-frames:v", "1", "-f", "null", "-",
            ],
            "film grain header inspection",
            control,
        )
    except ChunkAborted:
        raise
    except Exception as exc:
        problems.append(
            "could not inspect film grain headers: " + str(exc)[-500:]
        )
        return problems
    present = any(
        "film_grain_params_present" in line and line.rstrip().endswith("= 1")
        for line in headers.splitlines()
    )
    applies = any(
        "apply_grain" in line and line.rstrip().endswith("= 1")
        for line in headers.splitlines()
    )
    if grain_preset is None:
        if present or applies:
            problems.append(
                "expected film grain disabled (None), but grain parameters are present"
            )
        return problems
    if not (present and applies):
        problems.append(
            f"expected AV1 FGS preset {grain_preset}, but film grain "
            "parameters are missing/not applied in the output"
        )
        return problems
    if expected_seed is not None:
        seed = None
        for line in headers.splitlines():
            match = re.search(r"\bgrain_seed\b.*?=\s*(\d+)\s*$", line)
            if match:
                seed = int(match.group(1))
                break
        if seed != int(expected_seed):
            problems.append(
                f"film grain seed {seed} does not match expected {expected_seed}"
            )
    return problems


def verify_output(
    output: Path,
    source: Path,
    media: MediaInfo,
    layout: Layout,
    expected_frames: int,
    ui: TimelineUI,
    grain_preset: str | None = None,
    control: JobControl | None = None,
) -> None:
    ui.stage(5, "Verify output")
    data = probe_json(output, count_packets=True, control=control)
    problems = validate_output_probe(data, media, layout, expected_frames)
    try:
        problems.extend(
            validate_output_metadata(
                _mkvmerge_json(Path(source), control),
                _mkvmerge_json(Path(output), control),
            )
        )
    except ChunkAborted:
        raise
    except Exception as exc:
        problems.append("could not compare preserved metadata: " + str(exc)[-500:])
    expected_seed = (
        grain.chunk_grain_seed(grain_preset, 0)
        if grain_preset is not None else None
    )
    problems.extend(
        inspect_grain_headers(
            output, grain_preset, control=control, expected_seed=expected_seed
        )
    )
    if control is not None and control.stop_requested:
        raise ChunkAborted()
    if problems:
        raise RuntimeError("Output verification failed: " + "; ".join(problems))
    streams = data.get("streams", [])
    videos = [
        s for s in streams
        if s.get("codec_type") == "video"
        and not media_mod.is_attached_picture(s)
    ]
    packets = int(videos[0].get("nb_read_packets") or 0) if videos else 0
    non_video_count = sum(
        1 for s in streams if s.get("codec_type") != "video"
    )
    ui.update(
        extra=f"codec av1 10-bit · {layout.output_w}×{layout.output_h} · "
              f"fps {media.fps} · frames {packets or expected_frames} · "
              f"colour bt709/tv",
    )
    ui.finish_stage(
        f"AV1 10-bit yuv420p10le {layout.output_w}×{layout.output_h}, "
        f"{packets or expected_frames} frames, "
        f"{media.fps.numerator}/{media.fps.denominator} fps, "
        f"BT.709 limited-range tagged, {non_video_count} source non-video stream(s) preserved"
    )


def _compute_chunk_frames(media: MediaInfo, chunk_seconds: float) -> int:
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    quantum = media.fps.numerator // gcd(
        media.fps.numerator, 1000 * media.fps.denominator
    )
    chunk_multiple = lcm(quantum, 4)
    requested_frames = max(1, int(round(chunk_seconds * float(media.fps))))
    return max(
        chunk_multiple,
        int(round(requested_frames / chunk_multiple)) * chunk_multiple,
    )


def upscale_mkv(
    input_path: Path,
    output_path: Path,
    options: JobOptions,
    *,
    checkpoint_dir: Path,
    work_dir: Path,
    model_root: Path = DEFAULT_MODEL_ROOT,
    grain_dir: Path = DEFAULT_GRAIN_DIR,
    device: str = "cuda:0",
    chunk_seconds: float = 60.0,
    lead_in_frames: int = 128,
    control: JobControl | None = None,
    on_progress=None,
    restart: bool = False,
) -> RunResult:
    input_path = Path(input_path)
    output_path = Path(output_path)
    checkpoint_dir = Path(checkpoint_dir)
    work_dir = Path(work_dir)
    model_root = Path(model_root)
    grain_dir = Path(grain_dir)
    control = control or JobControl()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input MKV not found: {input_path}")
    if output_path.suffix.lower() != ".mkv":
        raise RuntimeError("Output filename must end in .mkv")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Output already exists: {output_path}")
    if options.mode not in media_mod.MODES:
        raise ValueError(f"Unknown mode: {options.mode}")
    if options.input_pixels != "native":
        raise ValueError(
            f"Unsupported input_pixels: {options.input_pixels!r}; "
            "initial service supports 'native' only"
        )
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    if lead_in_frames < 0:
        raise ValueError("lead_in_frames must be non-negative")

    grain_name = options.grain_preset
    grain_hash = ""
    if grain_name is not None:
        grain_source = grain.grain_preset_path(grain_name, grain_dir)
        if not grain_source.is_file():
            raise RuntimeError(
                f"Grain preset file missing: {grain_source} "
                "(expected grav1synth files in grain_presets/grav1synth)"
            )
        grain_hash = grain.grain_table_digest(grain_name, grain_dir)

    ui = TimelineUI(on_progress=on_progress)
    started = time.monotonic()
    runtime = None
    prefetched = None
    chunks_iter = None
    writer = None
    current_grain_table: Path | None = None
    manifest = None
    manifest_path = None
    staged_output = None
    resumed_chunks: list[dict] = []
    completed_frames = 0
    processed_this_run = 0
    runtime_info: dict = {}

    def stopped_result() -> RunResult:
        chunks = manifest.get("chunks", []) if manifest else []
        return RunResult(
            outcome=RunOutcome.STOPPED,
            output_path=None,
            frames=completed_frames,
            chunks_total=len(chunks),
            chunks_reused=len(resumed_chunks),
            processed_frames=processed_this_run,
            elapsed_seconds=time.monotonic() - started,
        )

    try:
        ui.start()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Analyze input media
        ui.stage(0, f"Analyze input MKV · {input_path.name}")
        media = probe_media(input_path, control=control)
        expected_source_frames = probe_source_frames(input_path, control=control)
        audio_streams = [
            s for s in media.streams if s.get("codec_type") == "audio"
        ]
        sub_streams = [
            s for s in media.streams if s.get("codec_type") == "subtitle"
        ]
        ui.update(
            extra=f"{media.codec} {media.width}×{media.height} SAR {media.sar} → "
                  f"display {media.disp_width}×{media.disp_height} · "
                  f"fps {media.fps} ({media.fps_source}) · "
                  f"{media.packets or 'unknown'} video packets · "
                  f"{len(audio_streams)} audio / {len(sub_streams)} subtitle stream(s)",
        )
        ui.finish_stage(
            f"{media.codec} {media.width}×{media.height} SAR {media.sar}, "
            f"{media.packets or 'unknown'} packets, "
            f"fps {media.fps.numerator}/{media.fps.denominator} "
            f"(effective from {media.fps_source}), "
            f"{len(audio_streams)} audio + {len(sub_streams)} subtitle streams"
        )
        if control.stop_requested:
            return stopped_result()

        # 2. Geometry and native storage crop
        ui.stage(1, "Detect active picture geometry")
        geom = detect_geometry(input_path, media, control=control)
        layout = build_layout(
            options.mode, geom, media, options.input_pixels
        )
        ui.update(
            extra=f"active display {geom.crop_w}×{geom.crop_h} at "
                  f"({geom.crop_x},{geom.crop_y}) · native storage crop "
                  f"{layout.decode_crop_w}×{layout.decode_crop_h} at "
                  f"({layout.decode_crop_x},{layout.decode_crop_y}) · "
                  f"model {layout.model_w}×{layout.model_h} → "
                  f"output {layout.output_w}×{layout.output_h}",
        )
        ui.finish_stage(
            f"active display {geom.crop_w}×{geom.crop_h} "
            f"@({geom.crop_x},{geom.crop_y}) [{geom.note}]; "
            f"native storage crop {layout.decode_crop_w}×{layout.decode_crop_h} "
            f"@({layout.decode_crop_x},{layout.decode_crop_y}); "
            f"resize once to model {layout.model_w}×{layout.model_h}; "
            f"output {layout.output_w}×{layout.output_h} "
            f"(active {layout.active_w}×{layout.active_h}, "
            f"pad x{layout.pad_x}/y{layout.pad_y})"
        )
        if control.stop_requested:
            return stopped_result()

        chunk_frames = _compute_chunk_frames(media, chunk_seconds)
        leadin_frames = max(0, int(lead_in_frames))
        identity = {
            "input": str(input_path),
            "input_size": input_path.stat().st_size,
            "output": str(output_path),
            "mode": options.mode,
            "fps": f"{media.fps.numerator}/{media.fps.denominator}",
            "input_pixels": options.input_pixels,
            "decode_crop": [
                layout.decode_crop_x, layout.decode_crop_y,
                layout.decode_crop_w, layout.decode_crop_h,
            ],
            "input_w": layout.input_w,
            "input_h": layout.input_h,
            "model_w": layout.model_w,
            "model_h": layout.model_h,
            "model_scale": layout.model_scale,
            "active_w": layout.active_w,
            "active_h": layout.active_h,
            "pad_x": layout.pad_x,
            "pad_y": layout.pad_y,
            "output_w": layout.output_w,
            "output_h": layout.output_h,
            "vf_chain": layout.vf_chain,
            "chunk_frames": chunk_frames,
            "lead_in_frames": leadin_frames,
            "temporal_compression": model.TEMPORAL_COMPRESSION,
            "decode_every": model.DECODE_EVERY,
            "base_seed": model.BASE_SEED,
            "noise_seed_policy": model.NOISE_SEED_POLICY,
            "grain_preset": grain_name if grain_name is not None else "None",
            "grain_table_sha256": grain_hash,
            "grain_table_mode": "grav1synth-final-segment-v1",
            "model_root": str(model_root),
        }
        manifest, manifest_path = checkpoints.prepare_checkpoints(
            checkpoint_dir, work_dir, identity, restart
        )
        staged_output = work_dir / (
            f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex}.partial.mkv"
        )
        resumed_chunks = list(manifest.get("chunks", []))
        completed_frames = int(
            manifest.get("total_frames")
            or (resumed_chunks[-1]["end"] if resumed_chunks else 0)
        )
        resumed_frames = completed_frames
        source_complete = bool(manifest.get("source_complete", False))
        if completed_frames > expected_source_frames:
            raise RuntimeError(
                f"Resume checkpoint has {completed_frames} frames, more than "
                f"source frame count {expected_source_frames}"
            )
        if source_complete:
            if completed_frames != expected_source_frames:
                raise RuntimeError(
                    f"Resume checkpoint is marked complete at {completed_frames} "
                    f"frames, expected {expected_source_frames}"
                )
        elif completed_frames == expected_source_frames:
            source_complete = True
            manifest["source_complete"] = True
            write_json_atomic(manifest_path, manifest)
        total_hint = expected_source_frames
        if resumed_chunks:
            print(
                f"Resume: {len(resumed_chunks)} saved chunk(s), "
                f"{resumed_frames} frames already complete in {checkpoint_dir}",
                flush=True,
            )
        if source_complete:
            print(
                "Resume: all source chunks are already complete; skipping "
                "model inference and re-running stitch/mux/verify.",
                flush=True,
            )
        if control.stop_requested:
            return stopped_result()

        # 3. Load FlashVSR+ Turbo only when model work remains.
        ui.stage(2, "Load FlashVSR+ Turbo weights and kernels")
        if source_complete:
            ui.finish_stage("all source chunks already complete; skipping model load")
        else:
            t0 = time.monotonic()
            runtime, runtime_info = _load_runtime(
                model_root, layout, device, seed=model.BASE_SEED
            )
            load_s = time.monotonic() - t0
            ui.update(
                extra=f"device {device} · bf16 · turbo hybrid-b25 · "
                      f"attn {runtime_info.get('attn_kernel', 'unknown')} · "
                      f"decode_every {model.DECODE_EVERY} · "
                      f"temporal compression {model.TEMPORAL_COMPRESSION} · "
                      f"KV offload {runtime_info.get('offload_layers', 0)} layers",
            )
            ui.finish_stage(
                f"loaded in {load_s:.2f}s; "
                f"attention {runtime_info.get('attn_kernel', 'unknown')}, "
                f"offload layers={runtime_info.get('offload_layers', 0)}, "
                "colour correction GPU wavelet chunk=8"
            )
        if control.stop_requested:
            return stopped_result()

        # 4. Resumable chunked upscale + streaming AV1 encoding
        ui.stage(
            3,
            "Upscale + AV1 encode",
            total_frames=total_hint,
            start_frames=resumed_frames if resumed_chunks else 0,
        )
        if resumed_chunks:
            ui.update(
                frames=resumed_frames,
                extra=f"resumed {len(resumed_chunks)} chunk(s), "
                      f"{resumed_frames} frames saved · model "
                      f"{layout.model_w}×{layout.model_h}",
            )
        infer_s = 0.0
        stopped = False
        while not source_complete:
            if control.stop_requested:
                stopped = True
                break
            chunks_list = manifest.get("chunks", [])
            completed = int(chunks_list[-1]["end"]) if chunks_list else 0
            chunk_index = len(chunks_list)
            partial_path = work_dir / f"chunk_{chunk_index:05d}.partial.mkv"
            chunk_target = checkpoint_dir / checkpoints.chunk_filename(chunk_index)
            partial_path.unlink(missing_ok=True)
            chunk_target.unlink(missing_ok=True)

            leadin_actual = min(leadin_frames, completed)
            decode_start = completed - leadin_actual
            decode_offset = decode_start
            seek_time = None
            if decode_start > 0:
                try:
                    seek = frames.keyframe_seek(
                        input_path, media, decode_start, control=control
                    )
                except ChunkAborted:
                    raise
                except Exception:
                    seek = None
                if seek is not None:
                    seek_time, decode_offset = seek

            decode_error: list[str] = []
            chunks_iter = frames.ffmpeg_frame_chunks(
                input_path,
                media,
                geom,
                layout,
                work_dir,
                chunk_frames=frames.DECODE_CHUNK_FRAMES,
                on_decode_error=decode_error.append,
                start_frame=decode_offset,
                max_frames=leadin_actual + chunk_frames,
                seek_time=seek_time,
            )
            prefetched = frames.PrefetchChunks(chunks_iter, maxsize=1)
            try:
                first_chunk = next(prefetched)
            except StopIteration:
                prefetched.close()
                chunks_iter.close()
                prefetched = None
                chunks_iter = None
                if completed > 0:
                    if completed != expected_source_frames:
                        raise RuntimeError(
                            f"Input decode ended at {completed} frames, "
                            f"expected {expected_source_frames}"
                        )
                    source_complete = True
                    manifest["source_complete"] = True
                    manifest["total_frames"] = completed
                    write_json_atomic(manifest_path, manifest)
                    break
                raise RuntimeError("No frames decoded from input video")
            decoded_frames = [0]

            def counting_chunks(source):
                for batch in source:
                    decoded_frames[0] += int(batch.shape[2])
                    yield batch

            input_chunks = counting_chunks(_prepend_first(first_chunk, prefetched))

            label = (
                f"chunk {chunk_index + 1} · model "
                f"{layout.model_w}×{layout.model_h} · out "
                f"{layout.output_w}×{layout.output_h}"
            )
            chunk_grain_table = None
            if grain_name is not None:
                chunk_grain_table = (
                    work_dir / f".grain_chunk_{chunk_index:05d}.tbl"
                )
                grain.write_chunk_grain_table(
                    grain_name, completed, chunk_grain_table, grain_dir
                )
                current_grain_table = chunk_grain_table
            writer = AV1Writer(
                partial_path,
                layout,
                media.fps,
                ui,
                skip_frames=leadin_actual,
                progress_base=completed,
                label=label,
                grain_table=chunk_grain_table,
                abort_check=lambda: control.abort_requested,
            )
            t_chunk = time.monotonic()

            def model_progress(message: str) -> None:
                if "Decode segment" in message and "worker" not in message:
                    ui.update(extra=f"{label} · {message}")

            try:
                try:
                    chunk_seed = chunk_noise_seed(
                        model.BASE_SEED, completed, chunk_index
                    )
                    _run_inference(
                        runtime,
                        input_chunks,
                        writer,
                        chunk_seed=chunk_seed,
                        abort_check=lambda: control.abort_requested,
                        progress=model_progress,
                    )
                    partial_video, written_chunk = writer.close()
                finally:
                    if prefetched is not None:
                        prefetched.close()
                        prefetched = None
                    if chunks_iter is not None:
                        try:
                            chunks_iter.close()
                        except Exception:
                            pass
                        chunks_iter = None
            except ChunkAborted:
                writer.abort()
                writer = None
                partial_path.unlink(missing_ok=True)
                if chunk_grain_table is not None:
                    chunk_grain_table.unlink(missing_ok=True)
                    current_grain_table = None
                stopped = True
                break
            except BaseException:
                writer.abort()
                writer = None
                partial_path.unlink(missing_ok=True)
                if chunk_grain_table is not None:
                    chunk_grain_table.unlink(missing_ok=True)
                    current_grain_table = None
                raise
            writer = None
            if chunk_grain_table is not None:
                chunk_grain_table.unlink(missing_ok=True)
                current_grain_table = None
            infer_s += time.monotonic() - t_chunk
            if decode_error:
                partial_path.unlink(missing_ok=True)
                raise RuntimeError(f"Input decode failed: {decode_error[-1]}")

            expected_new = decoded_frames[0] - leadin_actual
            if expected_new < 0:
                partial_path.unlink(missing_ok=True)
                raise RuntimeError(
                    "Input decoder produced fewer frames than the lead-in window"
                )
            if expected_new > chunk_frames:
                partial_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Input decoder produced {expected_new} frames, "
                    f"expected at most {chunk_frames}"
                )
            if written_chunk != expected_new:
                partial_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Chunk wrote {written_chunk} frames, expected {expected_new}"
                )
            if expected_new == 0:
                partial_path.unlink(missing_ok=True)
                if completed == expected_source_frames:
                    source_complete = True
                    manifest["source_complete"] = True
                    manifest["total_frames"] = completed
                    write_json_atomic(manifest_path, manifest)
                    break
                if completed == 0:
                    raise RuntimeError("FlashVSR+ produced no frames")
                raise RuntimeError(
                    f"Input decode ended at {completed} frames, "
                    f"expected {expected_source_frames}"
                )
            end_frame = completed + written_chunk
            if end_frame > expected_source_frames:
                partial_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Input decode produced {end_frame} frames, "
                    f"expected {expected_source_frames}"
                )
            if written_chunk < chunk_frames and end_frame != expected_source_frames:
                partial_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Input decode ended at {end_frame} frames, "
                    f"expected {expected_source_frames}"
                )

            chunk_seed = (
                grain.chunk_grain_seed(grain_name, completed, grain_dir)
                if grain_name is not None else None
            )
            grain_problems = inspect_grain_headers(
                partial_path,
                grain_name,
                control=control,
                expected_seed=chunk_seed,
            )
            if grain_problems:
                partial_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Chunk {chunk_index + 1} verification failed: "
                    + "; ".join(grain_problems)
                )
            try:
                os.replace(partial_video, chunk_target)
            except OSError:
                shutil.move(str(partial_video), str(chunk_target))
            size = chunk_target.stat().st_size
            digest = file_sha256(chunk_target)
            source_end = end_frame == expected_source_frames
            entry = {
                "index": chunk_index,
                "start": completed,
                "end": end_frame,
                "frames": written_chunk,
                "file": chunk_target.name,
                "size": size,
                "sha256": digest,
            }
            chunks_list.append(entry)
            manifest["chunks"] = chunks_list
            manifest["total_frames"] = end_frame
            if source_end:
                manifest["source_complete"] = True
            write_json_atomic(manifest_path, manifest)
            if source_end:
                source_complete = True
            processed_this_run += written_chunk
            completed_frames = end_frame
            ui.update(
                frames=end_frame,
                extra=f"saved chunk {chunk_index + 1} "
                      f"({written_chunk} frames, {size / 1e6:.1f} MB) · model "
                      f"{layout.model_w}×{layout.model_h}",
            )

        # Release model/GPU memory before mux/verify or returning stopped.
        _release_runtime(runtime)
        runtime = None
        if stopped or control.stop_requested:
            return stopped_result()

        chunks_list = manifest.get("chunks", [])
        written_frames = int(
            manifest.get("total_frames")
            or (chunks_list[-1]["end"] if chunks_list else 0)
        )
        if not source_complete or written_frames <= 0:
            raise RuntimeError("Chunk loop ended before source completed")
        if written_frames != expected_source_frames:
            raise RuntimeError(
                f"Completed source has {written_frames} frames, "
                f"expected {expected_source_frames}"
            )
        ui.update(frames=written_frames, total_frames=written_frames)
        extra_resume = (
            f"; {processed_this_run} frames processed this run"
            if processed_this_run else "; resumed from completed chunks"
        )
        ui.finish_stage(
            f"{written_frames} frames across {len(chunks_list)} resumable chunk(s), "
            f"inference wall this run {format_duration(infer_s)}{extra_resume}"
        )

        # 5. Stitch completed chunks and preserve original non-video streams.
        chunk_paths = [checkpoint_dir / entry["file"] for entry in chunks_list]
        mux_output(
            chunk_paths,
            input_path,
            media,
            work_dir,
            staged_output,
            ui,
            control=control,
        )

        # 6. Verify container/video/metadata/grain before atomic publish.
        verify_output(
            staged_output,
            input_path,
            media,
            layout,
            expected_source_frames,
            ui,
            grain_preset=grain_name,
            control=control,
        )
        if control.stop_requested:
            return stopped_result()
        publish_file(staged_output, output_path, control=control)

        total_elapsed = time.monotonic() - started
        print(
            f"\nDone: {output_path}\n"
            f"  video: AV1 10-bit yuv420p10le BT.709 limited, "
            f"{layout.output_w}×{layout.output_h}, "
            f"{written_frames} frames at {media.fps.numerator}/{media.fps.denominator} fps, "
            f"SVT-AV1 preset 3 crf 32 tune=0 variance-boost=1\n"
            f"  film grain: " + (
                f"AV1 FGS preset {grain_name} (grav1synth, final steady-state segment)"
                if grain_name is not None else "disabled (None)"
            ) + "\n"
            f"  model: FlashVSR+ Turbo, input pixels native "
            f"(storage crop {layout.decode_crop_w}×{layout.decode_crop_h} → "
            f"{layout.model_w}×{layout.model_h}), "
            f"attention {runtime_info.get('attn_kernel', 'not loaded (resumed chunks)')}\n"
            f"  chunks: {len(chunks_list)} resumable chunk(s) of up to {chunk_frames} "
            f"frames (lead-in warm-up {lead_in_frames} frames on restart)\n"
            f"  all original non-video streams/metadata preserved via mkvmerge; "
            f"total elapsed {format_duration(total_elapsed)}",
            flush=True,
        )
        return RunResult(
            outcome=RunOutcome.COMPLETED,
            output_path=output_path,
            frames=written_frames,
            chunks_total=len(chunks_list),
            chunks_reused=len(resumed_chunks),
            processed_frames=processed_this_run,
            elapsed_seconds=total_elapsed,
        )
    except ChunkAborted:
        return stopped_result()
    finally:
        if writer is not None:
            try:
                writer.abort()
            except Exception:
                pass
        if current_grain_table is not None:
            try:
                current_grain_table.unlink(missing_ok=True)
            except Exception:
                pass
        if prefetched is not None:
            try:
                prefetched.close()
            except Exception:
                pass
        if chunks_iter is not None:
            try:
                chunks_iter.close()
            except Exception:
                pass
        if runtime is not None:
            try:
                _release_runtime(runtime)
            except Exception:
                pass
        if staged_output is not None:
            try:
                Path(staged_output).unlink(missing_ok=True)
            except Exception:
                pass
        remove_path(work_dir)
        ui.close()
