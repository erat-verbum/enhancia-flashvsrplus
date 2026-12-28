"""Real end-to-end GPU media regression tests (opt-in on a GPU runner).

Enable with ``FLASHVSRPLUS_MEDIA_TESTS=1``. Fixture clips are checksum-pinned
GitHub Release assets from ``tests/fixtures/manifest.json``; fetch them with
``python3 scripts/fetch_fixtures.py`` or point ``FLASHVSRPLUS_FIXTURE_DIR`` at a
local directory containing the same files.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from pathlib import Path

from enhancia_flashvsrplus import checkpoints, grain, pipeline
from enhancia_flashvsrplus.config import Config
from enhancia_flashvsrplus.control import JobControl
from enhancia_flashvsrplus.grain import parse_grain_preset
from enhancia_flashvsrplus.jobspec import JobOptions
from enhancia_flashvsrplus.media import (
    build_layout,
    detect_geometry,
    is_attached_picture,
    parse_fraction,
    probe_json,
    probe_media,
)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().parent / "fixtures" / "manifest.json"
FIXTURE_DIR = Path(os.getenv("FLASHVSRPLUS_FIXTURE_DIR", ROOT / ".cache" / "fixtures"))
WEIGHT_SHA256 = {
    "ckpts/TCDecoder.ckpt": "e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161",
    "ckpts/turbo/dit.safetensors": "7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b",
    "ckpts/turbo/lq_proj_in.safetensors": "e77b378ae12342eefbb58f924256f362a151b93ce73dd32808fcdaca9c051496",
    "prompt_tensor/posi_prompt.pth": "4601107a11e4e11a936a6b79df579e54dbc99872132bf542151f0ffd65b4b1ef",
}
RUN_MEDIA = os.getenv("FLASHVSRPLUS_MEDIA_TESTS") == "1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _psnr(a, b) -> float:
    import numpy as np

    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return 100.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def _ssim(a, b, window: int = 11) -> float:
    import numpy as np

    a = a.astype(np.float64)
    b = b.astype(np.float64)

    def box(x):
        s = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), axis=0), axis=1)
        return (
            s[window:, window:]
            - s[:-window, window:]
            - s[window:, :-window]
            + s[:-window, :-window]
        ) / (window * window)

    mu_a = box(a)
    mu_b = box(b)
    sig_a = box(a * a) - mu_a * mu_a
    sig_b = box(b * b) - mu_b * mu_b
    sig_ab = box(a * b) - mu_a * mu_b
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    score = (
        (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
        / ((mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2))
    )
    return float(score.mean())


class QualityMetricTests(unittest.TestCase):
    def test_psnr_and_ssim_basic_behaviour(self):
        try:
            import numpy as np
        except Exception:
            self.skipTest("numpy not installed")
        rng = np.random.default_rng(1)
        image = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        self.assertGreater(_psnr(image, image), 90)
        self.assertAlmostEqual(_ssim(image, image), 1.0, places=6)
        noisy = np.clip(
            image.astype(np.float32) + rng.normal(0, 15, image.shape), 0, 255
        ).astype(np.uint8)
        self.assertLess(_psnr(image, noisy), _psnr(image, image))
        self.assertLess(_ssim(image, noisy), 1.0)


@unittest.skipUnless(RUN_MEDIA, "set FLASHVSRPLUS_MEDIA_TESTS=1 on a GPU runner")
class MediaRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "ckpts" / "turbo").is_dir():
            raise AssertionError("FlashVSR+ weights missing")
        for relative, expected in WEIGHT_SHA256.items():
            path = ROOT / relative
            if not path.is_file():
                raise AssertionError(f"pinned asset missing: {path}")
            if _sha256(path) != expected:
                raise AssertionError(f"pinned asset checksum mismatch: {relative}")
        try:
            import torch
            if not torch.cuda.is_available():
                raise AssertionError("FLASHVSRPLUS_MEDIA_TESTS requires a CUDA GPU")
        except ImportError as exc:
            raise AssertionError("torch is required for media regression tests") from exc
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def _fixture(self, name: str) -> Path:
        meta = self.manifest["assets"][name]
        path = FIXTURE_DIR / name
        if not path.is_file():
            raise AssertionError(
                f"fixture {name} missing under {FIXTURE_DIR}; "
                "run scripts/fetch_fixtures.py or set FLASHVSRPLUS_FIXTURE_DIR"
            )
        if path.stat().st_size != int(meta["size"]) or _sha256(path) != meta["sha256"]:
            raise AssertionError(f"fixture checksum/size mismatch: {name}")
        return path

    def _config(self, chunk_seconds: float, lead_in_frames: int = 128) -> Config:
        return dataclasses.replace(
            Config(),
            model_root=ROOT,
            grain_dir=ROOT / "grain_presets" / "grav1synth",
            device=os.getenv("FLASHVSRPLUS_DEVICE", "cuda:0"),
            chunk_seconds=chunk_seconds,
            lead_in_frames=lead_in_frames,
        )

    def _run(self, source: Path, output: Path, options: JobOptions, *,
             checkpoint_dir: Path, work_dir: Path, config: Config,
             control: JobControl | None = None):
        return pipeline.upscale_mkv(
            source,
            output,
            options,
            checkpoint_dir=checkpoint_dir,
            work_dir=work_dir,
            model_root=config.model_root,
            grain_dir=config.grain_dir,
            device=config.device,
            chunk_seconds=config.chunk_seconds,
            lead_in_frames=config.lead_in_frames,
            control=control or JobControl(),
        )

    def _mkv_json(self, path: Path) -> dict:
        raw = subprocess.check_output(["mkvmerge", "-J", str(path)], text=True)
        return json.loads(raw)

    def _without_uids(self, value):
        if isinstance(value, dict):
            return {k: self._without_uids(v) for k, v in value.items()
                    if k not in {"uid", "num"}}
        if isinstance(value, list):
            return [self._without_uids(v) for v in value]
        return value

    def _nonvideo_tracks(self, doc: dict):
        tracks = []
        for track in doc.get("tracks", []):
            if track.get("type") == "video":
                continue
            props = track.get("properties", {})
            tracks.append({
                "type": track.get("type"),
                "codec": track.get("codec"),
                "language": props.get("language"),
                "name": props.get("track_name"),
                "default": bool(props.get("default_track")),
                "forced": bool(props.get("forced_track")),
            })
        return tracks

    def _stream_fingerprints(self, path: Path):
        output = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-i", str(path), "-map", "0",
                "-c", "copy", "-f", "streamhash", "-hash", "sha256", "-",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        media_type: dict[int, str] = {}
        codec: dict[int, str] = {}
        extradata: list[tuple[int, str]] = []
        streams: list[tuple[str | None, str | None, str]] = []
        for line in output.splitlines():
            if line.startswith("#media_type "):
                idx, value = line[len("#media_type "):].split(": ", 1)
                media_type[int(idx)] = value.strip()
            elif line.startswith("#codec_id "):
                idx, value = line[len("#codec_id "):].split(": ", 1)
                codec[int(idx)] = value.strip()
            elif line.startswith("#extradata "):
                parts = [p.strip() for p in line[len("#extradata "):].split(",")]
                extradata.append((int(parts[0]), parts[-1]))
            elif re.match(r"^\d+,\s", line):
                idx_text, rest = line.split(",", 1)
                idx = int(idx_text)
                if media_type.get(idx) != "video":
                    streams.append((media_type.get(idx), codec.get(idx), rest.strip()))
        nonvideo_extradata = [
            (media_type.get(idx), codec.get(idx), digest)
            for idx, digest in extradata
            if media_type.get(idx) != "video"
        ]
        return streams, nonvideo_extradata

    def _attachment_fingerprints(self, path: Path):
        doc = self._mkv_json(path)
        records = []
        attachments = sorted(
            doc.get("attachments", []),
            key=lambda item: (
                item.get("file_name"), item.get("content_type"),
                item.get("description"), item.get("size"),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for attachment in attachments:
                extracted = Path(tmp) / f"attachment_{attachment['id']}"
                subprocess.run(
                    ["mkvextract", str(path), "attachments",
                     f"{attachment['id']}:{extracted}"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                records.append((
                    attachment.get("file_name"),
                    attachment.get("content_type"),
                    attachment.get("description"),
                    attachment.get("size"),
                    _sha256(extracted),
                ))
        return records

    def _grain_header(self, path: Path):
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(path),
                "-map", "0:V:0", "-c", "copy", "-bsf:v", "trace_headers",
                "-frames:v", "1", "-f", "null", "-",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"trace_headers failed: {proc.stderr[-500:]}")
        headers = proc.stderr
        present = any(
            "film_grain_params_present" in line and line.rstrip().endswith("= 1")
            for line in headers.splitlines()
        )
        applies = any(
            "apply_grain" in line and line.rstrip().endswith("= 1")
            for line in headers.splitlines()
        )
        seed = None
        for line in headers.splitlines():
            match = re.search(r"\bgrain_seed\b.*?=\s*(\d+)\s*$", line)
            if match:
                seed = int(match.group(1))
                break
        return present, applies, seed

    def _decode_gray_frames(self, path: Path, prefix: str, indices, w, h):
        import numpy as np

        expr = "+".join(f"eq(n,{index})" for index in indices)
        vf = f"{prefix}select='{expr}',scale={w}:{h}:flags=bicubic,format=gray"
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
            "-map", "0:V:0", "-an", "-sn", "-dn", "-vf", vf,
            "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ])
        frame_bytes = w * h
        if len(raw) != frame_bytes * len(indices):
            raise AssertionError(
                f"decoded {len(raw)} bytes from {path}, expected "
                f"{frame_bytes * len(indices)}"
            )
        return [
            np.frombuffer(
                raw[i * frame_bytes:(i + 1) * frame_bytes], dtype=np.uint8
            ).reshape(h, w)
            for i in range(len(indices))
        ]

    def _quality_vs_source(self, source: Path, output: Path, media, frames: int):
        indices = sorted({max(0, frames // 4), frames // 2,
                          min(frames - 1, (frames * 3) // 4)})
        fps_text = f"{media.fps.numerator}/{media.fps.denominator}"
        src_frames = self._decode_gray_frames(
            source, f"fps={fps_text},", indices,
            media.disp_width, media.disp_height,
        )
        out_frames = self._decode_gray_frames(
            output, "", indices, media.disp_width, media.disp_height
        )
        return (
            min(_psnr(a, b) for a, b in zip(src_frames, out_frames)),
            min(_ssim(a, b) for a, b in zip(src_frames, out_frames)),
        )

    def _check_output(self, source: Path, output: Path, case: dict,
                      checkpoint_dir: Path, grain_dir: Path,
                      expect_checkpoints: bool = True):
        expected = case["expected"]
        media = probe_media(source)
        data = probe_json(output, count_packets=True)
        streams = data["streams"]
        videos = [
            s for s in streams
            if s.get("codec_type") == "video" and not is_attached_picture(s)
        ]
        self.assertEqual(len(videos), 1)
        video = videos[0]
        self.assertEqual(video.get("codec_name"), "av1")
        self.assertEqual(video.get("pix_fmt"), "yuv420p10le")
        self.assertEqual(
            (int(video["width"]), int(video["height"])),
            (expected["width"], expected["height"]),
        )
        self.assertEqual(video.get("color_range"), "tv")
        self.assertEqual(video.get("color_space"), "bt709")
        self.assertEqual(video.get("color_transfer"), "bt709")
        self.assertEqual(video.get("color_primaries"), "bt709")
        fps = parse_fraction(video.get("avg_frame_rate")) or parse_fraction(
            video.get("r_frame_rate")
        )
        self.assertEqual(fps, Fraction(expected["fps"]))
        self.assertEqual(int(video.get("nb_read_packets") or 0), expected["frames"])
        self.assertEqual(
            sum(1 for s in streams if s.get("codec_type") == "audio"),
            expected["audio"],
        )
        self.assertEqual(
            sum(1 for s in streams if s.get("codec_type") == "subtitle"),
            expected["subtitle"],
        )
        src_doc = self._mkv_json(source)
        out_doc = self._mkv_json(output)
        self.assertEqual(self._nonvideo_tracks(out_doc), self._nonvideo_tracks(src_doc))
        self.assertEqual(
            self._stream_fingerprints(output), self._stream_fingerprints(source)
        )
        self.assertEqual(
            self._attachment_fingerprints(output),
            self._attachment_fingerprints(source),
        )
        self.assertEqual(
            self._without_uids(out_doc.get("chapters", [])),
            self._without_uids(src_doc.get("chapters", [])),
        )
        self.assertEqual(len(out_doc.get("chapters", [])), expected["chapters"])
        source_title = pipeline._meaningful_tags(media.format_tags).get("title")
        if source_title is not None:
            self.assertEqual(
                pipeline._meaningful_tags(
                    data.get("format", {}).get("tags", {})
                ).get("title"),
                source_title,
            )
        present, applies, _seed = self._grain_header(output)
        if expected["grain"]:
            self.assertTrue(present and applies)
            self.assertEqual(
                pipeline.inspect_grain_headers(output, case["grain_preset"]), []
            )
        else:
            self.assertFalse(present or applies)
        if (
            expected["grain"]
            and case.get("grain_preset") is not None
            and expect_checkpoints
        ):
            manifest = json.loads(
                checkpoints.manifest_path(checkpoint_dir).read_text()
            )
            chunks = manifest["chunks"]
            self.assertGreater(len(chunks), 0)
            if len(chunks) > 1:
                segments = grain.parse_film_grain_table(
                    grain.grain_preset_path(case["grain_preset"], grain_dir)
                )
                base_seed = int(segments[0]["seed"]) & 0xFFFF
                if base_seed == 0:
                    base_seed = 10956
                seeds = []
                for chunk in chunks:
                    expected_seed = grain.chunk_grain_seed(
                        case["grain_preset"], int(chunk["start"]), grain_dir
                    )
                    _present, _applies, seed = self._grain_header(
                        checkpoint_dir / chunk["file"]
                    )
                    self.assertEqual(seed, expected_seed, chunk["file"])
                    seeds.append(seed)
                self.assertEqual(seeds[0], base_seed)
                self.assertEqual(len(set(seeds)), len(seeds))
        if "quality" in case:
            psnr, ssim = self._quality_vs_source(
                source, output, media, expected["frames"]
            )
            if os.getenv("FLASHVSRPLUS_REPORT_METRICS") == "1":
                print(
                    f"METRIC {case['name']} psnr_db={psnr:.3f} ssim={ssim:.5f}",
                    flush=True,
                )
            quality = case["quality"]
            self.assertGreaterEqual(
                psnr, quality["min_psnr_db"],
                f"{case['name']}: PSNR {psnr:.2f} dB below pinned threshold",
            )
            self.assertGreaterEqual(
                ssim, quality["min_ssim"],
                f"{case['name']}: SSIM {ssim:.4f} below pinned threshold",
            )
        return data

    def test_manifest_cases_end_to_end(self):
        for case in self.manifest["cases"]:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                fixture = self._fixture(case["fixture"])
                config = self._config(float(case.get("chunk_seconds", 600)))
                options = JobOptions(
                    mode=case["mode"],
                    grain_preset=parse_grain_preset(case["grain_preset"]),
                    input_pixels=case["input_pixels"],
                )
                output = tmp_path / "out" / f"{case['name']}.mkv"
                checkpoint_dir = tmp_path / "state" / "checkpoints" / case["name"]
                result = self._run(
                    fixture, output, options,
                    checkpoint_dir=checkpoint_dir,
                    work_dir=tmp_path / "state" / "work" / case["name"],
                    config=config,
                )
                self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
                self.assertEqual(result.frames, case["expected"]["frames"])
                if "min_chunks" in case:
                    self.assertGreaterEqual(result.chunks_total, case["min_chunks"])
                self._check_output(
                    fixture, output, case, checkpoint_dir, config.grain_dir
                )

    def _make_short_source(self, path: Path, frames: int = 8,
                           vf: str | None = None, size: str = "320x180") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-nostdin",
            "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440",
            "-frames:v", str(frames),
            "-c:v", "mpeg2video", "-q:v", "4",
            "-c:a", "ac3", "-shortest",
            "-metadata", "title=Short Smoke",
            "-metadata:s:a:0", "language=eng",
        ]
        if vf:
            cmd += ["-vf", vf]
        cmd.append(str(path))
        subprocess.run(cmd, check=True)
        return path

    def _generated_case(self, source: Path, *, mode: str, grain_preset,
                        frames: int, subtitle: int = 0, chapters: int = 0) -> dict:
        media = probe_media(source)
        geom = detect_geometry(source, media)
        layout = build_layout(mode, geom, media, "native")
        return {
            "name": "generated",
            "mode": mode,
            "grain_preset": grain_preset,
            "input_pixels": "native",
            "expected": {
                "width": layout.output_w,
                "height": layout.output_h,
                "fps": f"{media.fps.numerator}/{media.fps.denominator}",
                "frames": frames,
                "audio": sum(1 for s in media.streams if s.get("codec_type") == "audio"),
                "subtitle": subtitle,
                "chapters": chapters,
                "grain": grain_preset is not None,
            },
        }

    def test_generated_pillarbox_and_full_frame_smoke(self):
        for label, vf in (
            ("pillarbox", "pad=320:180:40:0:black,setsar=1"),
            ("fullframe", "setsar=1"),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                source = self._make_short_source(
                    tmp_path / "input" / f"{label}.mkv", frames=4, vf=vf,
                    size="240x180" if label == "pillarbox" else "320x180",
                )
                config = self._config(600)
                output = tmp_path / "out" / "out.mkv"
                checkpoint_dir = tmp_path / "state" / "checkpoints" / label
                result = self._run(
                    source, output,
                    JobOptions(mode="2x", grain_preset=None, input_pixels="native"),
                    checkpoint_dir=checkpoint_dir,
                    work_dir=tmp_path / "state" / "work" / label,
                    config=config,
                )
                self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
                case = self._generated_case(
                    source, mode="2x", grain_preset=None, frames=4
                )
                self._check_output(source, output, case, checkpoint_dir,
                                   config.grain_dir, expect_checkpoints=False)
                if label == "pillarbox":
                    self.assertGreater(detect_geometry(source, probe_media(source)).crop_x, 0)

    def test_metadata_preservation_attachments_chapters_forced_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = self._make_short_source(tmp_path / "input" / "base.mkv", frames=4)
            subtitle = tmp_path / "sub.srt"
            subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nHello forced\n",
                encoding="utf-8",
            )
            attachment = tmp_path / "attachment.bin"
            attachment.write_bytes(b"\x00\x01attachment bytes\xff\xee")
            cover = tmp_path / "cover.jpg"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-nostdin",
                    "-f", "lavfi", "-i", "color=c=red:s=32x32",
                    "-frames:v", "1", "-q:v", "2", str(cover),
                ],
                check=True,
            )
            chapters = tmp_path / "chapters.xml"
            chapters.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                "<Chapters><EditionEntry>"
                "<ChapterAtom><ChapterTimeStart>00:00:00.000000000"
                "</ChapterTimeStart><ChapterDisplay><ChapterString>Intro"
                "</ChapterString></ChapterDisplay></ChapterAtom>"
                "<ChapterAtom><ChapterTimeStart>00:00:00.200000000"
                "</ChapterTimeStart><ChapterDisplay><ChapterString>End"
                "</ChapterString></ChapterDisplay></ChapterAtom>"
                "</EditionEntry></Chapters>\n",
                encoding="utf-8",
            )
            tags = tmp_path / "tags.xml"
            tags.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                "<Tags><Tag><Targets><TargetTypeValue>50</TargetTypeValue>"
                "</Targets><Simple><Name>TITLE</Name><String>"
                "Métadonnées 映画</String></Simple></Tag></Tags>\n",
                encoding="utf-8",
            )
            source = tmp_path / "input" / "metadata.mkv"
            subprocess.run(
                [
                    "mkvmerge", "-q", "-o", str(source), str(base),
                    "--language", "0:eng", "--forced-display-flag", "0:yes",
                    "--default-track-flag", "0:yes", str(subtitle),
                    "--attachment-name", "attachment.bin",
                    "--attachment-mime-type", "application/octet-stream",
                    "--attach-file", str(attachment),
                    "--attachment-name", "cover.jpg",
                    "--attachment-mime-type", "image/jpeg",
                    "--attach-file", str(cover),
                    "--chapters", str(chapters),
                    "--global-tags", str(tags),
                ],
                check=True,
            )
            config = self._config(600)
            output = tmp_path / "out" / "metadata.mkv"
            checkpoint_dir = tmp_path / "state" / "checkpoints" / "meta"
            result = self._run(
                source, output,
                JobOptions(mode="2x", grain_preset=None, input_pixels="native"),
                checkpoint_dir=checkpoint_dir,
                work_dir=tmp_path / "state" / "work" / "meta",
                config=config,
            )
            self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
            source_doc = self._mkv_json(source)
            self.assertEqual(len(source_doc.get("attachments", [])), 2)
            source_probe = probe_json(source, count_packets=True)
            self.assertTrue(
                any(is_attached_picture(s) for s in source_probe["streams"])
            )
            case = self._generated_case(
                source, mode="2x", grain_preset=None, frames=4,
                subtitle=1, chapters=len(source_doc.get("chapters", [])),
            )
            self._check_output(source, output, case, checkpoint_dir,
                               config.grain_dir, expect_checkpoints=False)
            data = probe_json(output, count_packets=True)
            sub = [s for s in data["streams"] if s.get("codec_type") == "subtitle"][0]
            self.assertEqual(sub.get("disposition", {}).get("forced"), 1)
            self.assertEqual(
                pipeline._meaningful_tags(
                    data.get("format", {}).get("tags", {})
                ).get("title"),
                "Métadonnées 映画",
            )

    def _trigger_control_after_chunk(self, control, manifest_path, existing_chunks, action):
        def run():
            deadline = time.monotonic() + 3600
            while time.monotonic() < deadline:
                try:
                    data = json.loads(manifest_path.read_text())
                    if len(data.get("chunks", [])) > existing_chunks:
                        getattr(control, f"request_{action}")()
                        return
                except Exception:
                    pass
                time.sleep(0.02)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def test_pause_suspend_resume_and_interruption_reuse_completed_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = self._make_short_source(
                tmp_path / "input" / "resume.mkv", frames=20
            )
            config = self._config(0.16, lead_in_frames=4)
            options = JobOptions(mode="2x", grain_preset="Classic35",
                                 input_pixels="native")
            output = tmp_path / "out" / "resume.mkv"
            checkpoint_dir = tmp_path / "state" / "checkpoints" / "resume"
            work_dir = tmp_path / "state" / "work" / "resume"
            manifest_path = checkpoints.manifest_path(checkpoint_dir)

            def run(control):
                return self._run(
                    source, output, options,
                    checkpoint_dir=checkpoint_dir, work_dir=work_dir,
                    config=config, control=control,
                )

            control1 = JobControl()
            trigger = self._trigger_control_after_chunk(
                control1, manifest_path, 0, "pause"
            )
            result1 = run(control1)
            trigger.join(timeout=5)
            self.assertEqual(result1.outcome, pipeline.RunOutcome.STOPPED)
            manifest1 = json.loads(manifest_path.read_text())
            chunks1 = manifest1["chunks"]
            self.assertGreaterEqual(len(chunks1), 1)
            self.assertLess(len(chunks1), 5)
            hashes1 = {
                entry["file"]: _sha256(checkpoint_dir / entry["file"])
                for entry in chunks1
            }
            self.assertFalse(output.exists())
            self.assertFalse(work_dir.exists())

            control_suspend = JobControl()
            trigger_suspend = self._trigger_control_after_chunk(
                control_suspend, manifest_path, len(chunks1), "suspend"
            )
            result_suspend = run(control_suspend)
            trigger_suspend.join(timeout=5)
            self.assertEqual(result_suspend.outcome, pipeline.RunOutcome.STOPPED)
            manifest_suspend = json.loads(manifest_path.read_text())
            chunks_suspend = manifest_suspend["chunks"]
            self.assertGreater(len(chunks_suspend), len(chunks1))
            self.assertFalse(output.exists())
            self.assertFalse(work_dir.exists())
            for name, digest in hashes1.items():
                self.assertEqual(_sha256(checkpoint_dir / name), digest)

            control2 = JobControl()
            trigger2 = self._trigger_control_after_chunk(
                control2, manifest_path, len(chunks_suspend), "shutdown"
            )
            result2 = run(control2)
            trigger2.join(timeout=5)
            self.assertEqual(result2.outcome, pipeline.RunOutcome.STOPPED)
            manifest2 = json.loads(manifest_path.read_text())
            chunks2 = manifest2["chunks"]
            self.assertGreater(len(chunks2), len(chunks_suspend))
            self.assertFalse(output.exists())
            for name, digest in hashes1.items():
                self.assertEqual(_sha256(checkpoint_dir / name), digest)

            result3 = run(JobControl())
            self.assertEqual(result3.outcome, pipeline.RunOutcome.COMPLETED)
            self.assertEqual(result3.chunks_reused, len(chunks2))
            self.assertEqual(result3.frames, 20)
            self.assertTrue(output.is_file())
            case = self._generated_case(
                source, mode="2x", grain_preset="Classic35", frames=20
            )
            self._check_output(source, output, case, checkpoint_dir,
                               config.grain_dir, expect_checkpoints=True)

    def test_direct_cli_end_to_end_with_defaults(self):
        import contextlib
        import io
        from enhancia_flashvsrplus import cli

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = self._make_short_source(tmp_path / "input" / "short.mkv", frames=4)
            output = tmp_path / "out" / "short - Upscaled.mkv"
            config = self._config(600)
            with mock_cli_config(config), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = cli.main([
                    "upscale", str(source), "-o", str(output), "--mode", "2x",
                    "--grain-preset", "None",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(output.is_file())
            work_root = output.parent / f".{output.stem}.flashvsrplus"
            self.assertFalse(work_root.exists())
            case = self._generated_case(
                source, mode="2x", grain_preset=None, frames=4
            )
            self._check_output(source, output, case, work_root / "checkpoints",
                               config.grain_dir, expect_checkpoints=False)
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                rc = cli.main([
                    "upscale", str(source), "-o", str(output), "--mode", "2x",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("output already exists", err.getvalue())
            self.assertTrue(output.is_file())

    def test_worker_api_end_to_end_publishes_and_cleans_up(self):
        import json as json_mod
        import urllib.request
        from enhancia_flashvsrplus.api import make_server
        from enhancia_flashvsrplus.config import ensure_runtime_dirs
        from enhancia_flashvsrplus.jobs import JobManager

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = dataclasses.replace(
                self._config(600),
                input_dir=tmp_path / "input",
                output_dir=tmp_path / "output",
                state_dir=tmp_path / "state",
            )
            config.input_dir.mkdir(parents=True)
            ensure_runtime_dirs(config)
            source = self._make_short_source(config.input_dir / "short.mkv", frames=4)
            manager = JobManager(config)
            server = make_server("127.0.0.1", 0, manager)
            base = f"http://127.0.0.1:{server.server_address[1]}"
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.05},
                daemon=True,
            )
            manager.start()
            thread.start()
            try:
                payload = {
                    "input": str(source),
                    "options": {
                        "mode": "2x", "grain_preset": None,
                        "input_pixels": "native",
                    },
                }
                req = urllib.request.Request(
                    base + "/jobs",
                    data=json_mod.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    self.assertEqual(resp.status, 201)
                    created = json.loads(resp.read())
                job_id = created["id"]
                job = created
                deadline = time.monotonic() + 300.0
                while job["state"] not in ("completed", "failed", "cancelled"):
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.2)
                    with urllib.request.urlopen(
                        f"{base}/jobs/{job_id}", timeout=30
                    ) as resp:
                        job = json.loads(resp.read())
                self.assertEqual(job["state"], "completed", job.get("error"))
                self.assertEqual(job["parameters"], payload)
                self.assertEqual(job["progress"]["percent"], 100)
                output = config.output_dir / "short - Upscaled.mkv"
                self.assertTrue(output.is_file())
                self.assertFalse((config.state_dir / "checkpoints" / job_id).exists())
                self.assertFalse((config.state_dir / "work" / job_id).exists())
                case = self._generated_case(
                    source, mode="2x", grain_preset=None, frames=4
                )
                self._check_output(
                    source, output, case,
                    config.state_dir / "checkpoints" / job_id,
                    config.grain_dir, expect_checkpoints=False,
                )
                delete_req = urllib.request.Request(
                    f"{base}/jobs/{job_id}", method="DELETE"
                )
                with urllib.request.urlopen(delete_req, timeout=30) as resp:
                    self.assertEqual(resp.status, 204)
                self.assertTrue(output.is_file())
            finally:
                manager.shutdown()
                manager.close()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_verify_failure_publishes_nothing(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = self._make_short_source(tmp_path / "input" / "fail.mkv", frames=4)
            config = self._config(600)
            output = tmp_path / "out" / "fail.mkv"
            checkpoint_dir = tmp_path / "state" / "checkpoints" / "fail"
            with mock.patch.object(
                pipeline, "verify_output", side_effect=RuntimeError("forced verify failure")
            ):
                with self.assertRaises(RuntimeError):
                    self._run(
                        source, output,
                        JobOptions(mode="2x", grain_preset=None, input_pixels="native"),
                        checkpoint_dir=checkpoint_dir,
                        work_dir=tmp_path / "state" / "work" / "fail",
                        config=config,
                    )
            self.assertFalse(output.exists())
            self.assertFalse(
                list(output.parent.glob(".*.partial.mkv"))
            )
            self.assertTrue(checkpoints.manifest_path(checkpoint_dir).is_file())


class mock_cli_config:
    def __init__(self, config):
        self.config = config
        self.patch = None

    def __enter__(self):
        from unittest import mock
        from enhancia_flashvsrplus import cli

        self.patch = mock.patch.object(cli, "Config", return_value=self.config)
        return self.patch.__enter__()

    def __exit__(self, *exc):
        return self.patch.__exit__(*exc)


if __name__ == "__main__":
    unittest.main()
