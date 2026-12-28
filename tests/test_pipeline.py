"""Pipeline chunking, resume, publish safety and validation tests (CPU stubs)."""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from enhancia_flashvsrplus import checkpoints, pipeline
from enhancia_flashvsrplus.control import JobControl
from enhancia_flashvsrplus.errors import ChunkAborted
from enhancia_flashvsrplus.jobspec import JobOptions
from enhancia_flashvsrplus.media import build_layout, geometry_from_luma
from tests.support import make_media


class FakeBatch:
    def __init__(self, n: int):
        self.n = int(n)
        self.shape = (1, 3, self.n, 1, 1)

    def __getitem__(self, key):
        return self


class FakeRuntime:
    device = "cpu"


class FakeWriter:
    instances: list["FakeWriter"] = []

    def __init__(self, output_path, layout, fps, ui, *, skip_frames=0,
                 progress_base=0, label="", grain_table=None, abort_check=None):
        self.output_path = Path(output_path)
        self.frames = 0
        self.skip_frames = skip_frames
        self.grain_table = grain_table
        self.grain_text = (
            Path(grain_table).read_text() if grain_table is not None else None
        )
        self.aborted = False
        self.closed = False
        FakeWriter.instances.append(self)

    def close(self):
        self.closed = True
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_bytes(f"chunk{self.frames}".encode())
        return self.output_path, self.frames

    def abort(self):
        self.aborted = True
        self.output_path.unlink(missing_ok=True)


def fake_chunks(input_path, media, geom, layout, temp_dir, chunk_frames=16,
                on_decode_error=None, start_frame=0, max_frames=None,
                seek_time=None):
    total = int(getattr(media, "source_frames", media.packets))
    remaining = max(0, total - int(start_frame))
    if max_frames is not None:
        remaining = min(remaining, int(max_frames))
    if remaining:
        yield FakeBatch(remaining)


class PipelineStubTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input_path = self.root / "input.mkv"
        self.input_path.write_bytes(b"source")
        self.output_path = self.root / "output" / "movie - Upscaled.mkv"
        self.checkpoint_dir = self.root / "state" / "checkpoints" / "job_1"
        self.work_dir = self.root / "state" / "work" / "job_1"
        self.media = make_media(
            width=640, height=480, sar=None, disp_width=640, disp_height=480,
            fps=make_media().fps, packets=40, video_duration=1.6,
            field_order="progressive",
        )
        self.geom = geometry_from_luma([], [], 640, 480)
        self.options = JobOptions(mode="4x-3x", grain_preset=None,
                                  input_pixels="native")
        FakeWriter.instances = []
        self.load_calls = []
        self.release_calls = []
        self.mux_calls = []
        self.inference_calls = []
        self.chunk_start_calls = []
        self.chunk_calls = []
        self.media.source_frames = self.media.packets
        self.probe_frames = self.media.source_frames

        def fake_load(model_root, layout, device, **kwargs):
            self.load_calls.append((model_root, layout, device, kwargs))
            return FakeRuntime(), {"compile_mode": "eager", "attn_kernel": "sdpa"}

        def fake_release(runtime):
            if runtime is not None:
                self.release_calls.append(runtime)

        def fake_inference(runtime, batches, writer, *, chunk_seed,
                           abort_check, progress):
            frames = 0
            for batch in batches:
                if abort_check is not None and abort_check():
                    raise ChunkAborted()
                frames += int(batch.shape[2])
            self.inference_calls.append(frames)
            writer.frames = frames - writer.skip_frames
            return None

        def fake_mux(chunk_paths, source, media, temp_dir, final_path, ui,
                     control=None):
            self.mux_calls.append([Path(p) for p in chunk_paths])
            final_path = Path(final_path)
            final_path.parent.mkdir(parents=True, exist_ok=True)
            final_path.write_bytes(
                b"|".join(Path(p).read_bytes() for p in chunk_paths)
            )

        def recording_chunks(*args, **kwargs):
            self.chunk_start_calls.append(kwargs.get("start_frame", 0))
            self.chunk_calls.append(dict(kwargs))
            return fake_chunks(*args, **kwargs)

        self.patches = [
            mock.patch.object(pipeline, "probe_media", return_value=self.media),
            mock.patch.object(
                pipeline, "probe_source_frames",
                side_effect=lambda *a, **k: self.probe_frames,
            ),
            mock.patch.object(pipeline, "detect_geometry", return_value=self.geom),
            mock.patch.object(pipeline, "build_layout", side_effect=build_layout),
            mock.patch.object(pipeline, "_load_runtime", side_effect=fake_load),
            mock.patch.object(pipeline, "_release_runtime", side_effect=fake_release),
            mock.patch.object(pipeline, "_run_inference", side_effect=fake_inference),
            mock.patch.object(pipeline.frames, "ffmpeg_frame_chunks",
                              side_effect=recording_chunks),
            mock.patch.object(pipeline, "AV1Writer", FakeWriter),
            mock.patch.object(pipeline, "mux_output", side_effect=fake_mux),
            mock.patch.object(pipeline, "verify_output", return_value=None),
            mock.patch.object(pipeline, "inspect_grain_headers", return_value=[]),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patches):
            patcher.stop()
        self.tmp.cleanup()

    def run_pipeline(self, **overrides):
        kwargs = {
            "checkpoint_dir": self.checkpoint_dir,
            "work_dir": self.work_dir,
            "model_root": self.root / "models",
            "grain_dir": self.root / "grains",
            "chunk_seconds": 0.64,
            "lead_in_frames": 0,
            "control": JobControl(),
        }
        kwargs.update(overrides)
        return pipeline.upscale_mkv(
            self.input_path, self.output_path, self.options, **kwargs
        )

    def manifest(self):
        return json.loads(
            checkpoints.manifest_path(self.checkpoint_dir).read_text()
        )

    def test_chunks_atomically_and_source_complete_rerun_reuses_chunks(self):
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.frames, 40)
        self.assertEqual(result.chunks_total, 3)
        self.assertEqual(result.chunks_reused, 0)
        self.assertEqual(result.processed_frames, 40)
        self.assertEqual(self.inference_calls, [16, 16, 8])
        self.assertEqual(self.chunk_start_calls, [0, 16, 32])
        self.assertEqual(len(self.load_calls), 1)
        self.assertEqual(len(self.release_calls), 1)
        self.assertEqual(self.output_path.read_bytes(), b"chunk16|chunk16|chunk8")
        manifest = self.manifest()
        self.assertTrue(manifest["source_complete"])
        self.assertEqual(manifest["total_frames"], 40)
        self.assertEqual(manifest["input_pixels"], "native")
        self.assertEqual(manifest["chunk_frames"], 16)
        self.assertEqual(
            [(c["start"], c["end"], c["frames"]) for c in manifest["chunks"]],
            [(0, 16, 16), (16, 32, 16), (32, 40, 8)],
        )
        self.assertFalse(self.work_dir.exists())

        self.output_path.unlink()
        result2 = self.run_pipeline()
        self.assertEqual(result2.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result2.chunks_reused, 3)
        self.assertEqual(result2.processed_frames, 0)
        self.assertEqual(len(self.load_calls), 1)
        self.assertEqual(self.inference_calls, [16, 16, 8])
        self.assertEqual(self.output_path.read_bytes(), b"chunk16|chunk16|chunk8")

    def _assert_yield_after_chunk_resumes(self, action):
        control = JobControl()

        def yield_after_first(runtime, batches, writer, *, chunk_seed,
                              abort_check, progress):
            frames = sum(int(b.shape[2]) for b in batches)
            writer.frames = frames - writer.skip_frames
            self.inference_calls.append(frames)
            if len(self.inference_calls) == 1:
                getattr(control, f"request_{action}")()
            return None

        with mock.patch.object(pipeline, "_run_inference", side_effect=yield_after_first):
            first = self.run_pipeline(control=control)
        self.assertEqual(first.outcome, pipeline.RunOutcome.STOPPED)
        self.assertEqual(first.frames, 16)
        self.assertEqual(first.chunks_total, 1)
        self.assertEqual(self.inference_calls, [16])
        self.assertFalse(self.output_path.exists())
        manifest = self.manifest()
        self.assertEqual(len(manifest["chunks"]), 1)
        self.assertFalse(manifest["source_complete"])
        self.assertTrue((self.checkpoint_dir / "chunk_00000.mkv").is_file())
        self.assertFalse(self.work_dir.exists())
        self.assertEqual(len(self.release_calls), 1)

        second = self.run_pipeline()
        self.assertEqual(second.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(second.frames, 40)
        self.assertEqual(second.chunks_total, 3)
        self.assertEqual(second.chunks_reused, 1)
        self.assertEqual(second.processed_frames, 24)
        self.assertEqual(self.inference_calls, [16, 16, 8])
        self.assertEqual(len(self.load_calls), 2)
        self.assertEqual(self.output_path.read_bytes(), b"chunk16|chunk16|chunk8")

    def test_pause_after_chunk_resume_reuses_saved_chunks(self):
        self._assert_yield_after_chunk_resumes("pause")

    def test_suspend_after_chunk_resume_reuses_saved_chunks(self):
        self._assert_yield_after_chunk_resumes("suspend")

    def test_cancel_aborts_inflight_chunk_and_keeps_previous_chunks(self):
        control = JobControl()

        def stop_first(runtime, batches, writer, *, chunk_seed,
                       abort_check, progress):
            frames = sum(int(b.shape[2]) for b in batches)
            writer.frames = frames - writer.skip_frames
            self.inference_calls.append(frames)
            control.request_pause()
            return None

        with mock.patch.object(pipeline, "_run_inference", side_effect=stop_first):
            first = self.run_pipeline(control=control)
        self.assertEqual(first.outcome, pipeline.RunOutcome.STOPPED)
        self.assertEqual(len(self.manifest()["chunks"]), 1)

        def abort_next(runtime, batches, writer, *, chunk_seed,
                       abort_check, progress):
            raise ChunkAborted()

        with mock.patch.object(pipeline, "_run_inference", side_effect=abort_next):
            second = self.run_pipeline()
        self.assertEqual(second.outcome, pipeline.RunOutcome.STOPPED)
        self.assertEqual(second.chunks_total, 1)
        manifest = self.manifest()
        self.assertEqual(len(manifest["chunks"]), 1)
        self.assertFalse((self.checkpoint_dir / "chunk_00001.mkv").exists())
        self.assertFalse((self.work_dir / "chunk_00001.partial.mkv").exists())
        self.assertTrue(any(w.aborted for w in FakeWriter.instances))
        self.assertTrue((self.checkpoint_dir / "chunk_00000.mkv").is_file())

    def test_lead_in_frames_are_decoded_and_skipped_per_chunk(self):
        result = self.run_pipeline(lead_in_frames=8)
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.frames, 40)
        self.assertEqual(self.chunk_start_calls, [0, 8, 24])
        self.assertEqual(self.inference_calls, [16, 24, 16])
        self.assertEqual(self.output_path.read_bytes(), b"chunk16|chunk16|chunk8")
        self.assertEqual(
            [(c["start"], c["end"], c["frames"]) for c in self.manifest()["chunks"]],
            [(0, 16, 16), (16, 32, 16), (32, 40, 8)],
        )

    def test_source_shorter_than_probe_frame_count_fails_instead_of_publishing(self):
        self.media.packets = 40
        self.media.source_frames = 37
        self.probe_frames = 40
        with self.assertRaises(RuntimeError) as ctx:
            self.run_pipeline()
        self.assertIn(
            "Input decode ended at 37 frames, expected 40", str(ctx.exception)
        )
        self.assertFalse(self.output_path.exists())
        manifest = self.manifest()
        self.assertFalse(manifest["source_complete"])
        self.assertEqual(manifest["total_frames"], 32)

    def test_source_longer_than_probe_frame_count_fails_instead_of_truncating(self):
        self.media.packets = 10
        self.media.source_frames = 40
        self.probe_frames = 10
        with self.assertRaises(RuntimeError) as ctx:
            self.run_pipeline()
        self.assertIn(
            "Input decode produced 16 frames, expected 10", str(ctx.exception)
        )
        self.assertFalse(self.output_path.exists())
        self.assertEqual(self.manifest()["chunks"], [])

    def test_writer_frame_shortfall_fails_instead_of_ending_source(self):
        def short_inference(runtime, batches, writer, *, chunk_seed,
                            abort_check, progress):
            frames = sum(int(b.shape[2]) for b in batches)
            self.inference_calls.append(frames)
            writer.frames = max(0, frames - writer.skip_frames - 1)
            return None

        with mock.patch.object(pipeline, "_run_inference", side_effect=short_inference):
            with self.assertRaises(RuntimeError) as ctx:
                self.run_pipeline()
        self.assertIn("Chunk wrote", str(ctx.exception))
        self.assertEqual(self.manifest()["chunks"], [])
        self.assertFalse(self.output_path.exists())

    def test_lead_in_zero_uses_keyframe_seek_for_later_chunks(self):
        with mock.patch.object(
            pipeline.frames, "keyframe_seek",
            side_effect=lambda input_path, media, target, control=None: (1.25, target),
        ) as seek:
            result = self.run_pipeline(lead_in_frames=0)
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.frames, 40)
        self.assertEqual(seek.call_count, 2)
        self.assertIsNone(self.chunk_calls[0]["seek_time"])
        self.assertEqual(self.chunk_calls[1]["seek_time"], 1.25)
        self.assertEqual(self.chunk_calls[1]["start_frame"], 16)
        self.assertEqual(self.chunk_calls[2]["seek_time"], 1.25)
        self.assertEqual(self.chunk_calls[2]["start_frame"], 32)

    def test_default_grain_tables_are_written_and_cleaned(self):
        grain_dir = Path(__file__).resolve().parent.parent / "grain_presets" / "grav1synth"
        self.options = JobOptions(
            mode="4x-3x", grain_preset="Classic35", input_pixels="native"
        )
        result = self.run_pipeline(grain_dir=grain_dir)
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        writer_tables = [
            w.grain_text for w in FakeWriter.instances if w.grain_text is not None
        ]
        self.assertEqual(len(writer_tables), 3)
        self.assertTrue(all(t.startswith("filmgrn1\n") for t in writer_tables))
        seeds = [int(t.splitlines()[1].split()[4]) for t in writer_tables]
        self.assertEqual(len(set(seeds)), 3)
        self.assertEqual(self.manifest()["grain_preset"], "Classic35")
        self.assertFalse(self.work_dir.exists())
        self.assertEqual(list(self.checkpoint_dir.glob(".grain_chunk_*.tbl")), [])

    def test_manifest_mismatch_rejected_before_runtime_load(self):
        first = self.run_pipeline()
        self.assertEqual(first.outcome, pipeline.RunOutcome.COMPLETED)
        self.output_path.unlink()
        changed = JobOptions(mode="4x-2x", grain_preset=None,
                             input_pixels="native")
        with self.assertRaises(RuntimeError) as ctx:
            pipeline.upscale_mkv(
                self.input_path,
                self.output_path,
                changed,
                checkpoint_dir=self.checkpoint_dir,
                work_dir=self.work_dir,
                model_root=self.root / "models",
                grain_dir=self.root / "grains",
                chunk_seconds=0.64,
                lead_in_frames=0,
                control=JobControl(),
            )
        self.assertIn("does not match", str(ctx.exception))
        self.assertEqual(len(self.load_calls), 1)
        self.assertFalse(self.output_path.exists())

    def test_existing_output_is_never_overwritten(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            self.run_pipeline()
        self.assertEqual(self.output_path.read_bytes(), b"existing")
        self.assertEqual(self.load_calls, [])
        self.assertFalse(self.checkpoint_dir.exists())

    def test_exact_chunk_multiple_finishes_without_empty_chunk(self):
        self.media.packets = 32
        self.media.source_frames = 32
        self.probe_frames = 32
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.frames, 32)
        self.assertEqual(result.chunks_total, 2)
        self.assertEqual(result.processed_frames, 32)
        manifest = self.manifest()
        self.assertEqual(len(manifest["chunks"]), 2)
        self.assertTrue(manifest["source_complete"])
        self.assertEqual(manifest["total_frames"], 32)
        self.assertEqual(self.chunk_start_calls, [0, 16])
        self.assertEqual(self.output_path.read_bytes(), b"chunk16|chunk16")

    def test_exact_chunk_multiple_with_lead_in_avoids_extra_inference(self):
        self.media.packets = 32
        self.media.source_frames = 32
        self.probe_frames = 32
        result = self.run_pipeline(lead_in_frames=8)
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.frames, 32)
        self.assertEqual(result.chunks_total, 2)
        self.assertEqual(self.chunk_start_calls, [0, 8])
        self.assertEqual(self.inference_calls, [16, 24])
        self.assertEqual(len(self.chunk_calls), 2)
        self.assertEqual(
            [(c["start"], c["end"], c["frames"]) for c in self.manifest()["chunks"]],
            [(0, 16, 16), (16, 32, 16)],
        )
        self.assertTrue(self.manifest()["source_complete"])
        self.assertEqual(self.output_path.read_bytes(), b"chunk16|chunk16")

    def test_publish_race_never_overwrites_existing_output(self):
        def race_in_verify(*args, **kwargs):
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_bytes(b"raced output")
            return None

        with mock.patch.object(pipeline, "verify_output", side_effect=race_in_verify):
            with self.assertRaises(FileExistsError):
                self.run_pipeline()
        self.assertEqual(self.output_path.read_bytes(), b"raced output")
        self.assertFalse(list(self.output_path.parent.glob(".*.partial.mkv")))
        self.assertEqual(len(self.manifest()["chunks"]), 3)
        self.assertFalse(self.work_dir.exists())

    def test_verify_failure_publishes_nothing_and_reuses_chunks(self):
        with mock.patch.object(
            pipeline, "verify_output", side_effect=RuntimeError("bad output")
        ):
            with self.assertRaises(RuntimeError) as ctx:
                self.run_pipeline()
        self.assertIn("bad output", str(ctx.exception))
        self.assertFalse(self.output_path.exists())
        self.assertFalse(list(self.output_path.parent.glob(".*.partial.mkv")))
        self.assertEqual(len(self.manifest()["chunks"]), 3)
        self.assertFalse(self.work_dir.exists())

        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.chunks_reused, 3)
        self.assertEqual(result.processed_frames, 0)
        self.assertTrue(self.output_path.is_file())

    def test_decode_error_is_not_committed_as_source_end(self):
        def failing_chunks(
            input_path, media, geom, layout, temp_dir, chunk_frames=16,
            on_decode_error=None, start_frame=0, max_frames=None, seek_time=None,
        ):
            if on_decode_error is not None:
                on_decode_error("decoder failed")
            yield FakeBatch(8)

        with mock.patch.object(
            pipeline.frames, "ffmpeg_frame_chunks", side_effect=failing_chunks
        ):
            with self.assertRaises(RuntimeError) as ctx:
                self.run_pipeline()
        self.assertIn("Input decode failed", str(ctx.exception))
        manifest = self.manifest()
        self.assertEqual(manifest["chunks"], [])
        self.assertFalse(manifest["source_complete"])
        self.assertEqual(manifest["total_frames"], 0)
        self.assertFalse(self.output_path.exists())

    def test_stop_during_verify_prevents_publish_and_keeps_chunks(self):
        for action in ("pause", "suspend", "shutdown", "cancel"):
            with self.subTest(action=action):
                control = JobControl()

                def stop_in_verify(*args, **kwargs):
                    getattr(control, f"request_{action}")()
                    return None

                with mock.patch.object(
                    pipeline, "verify_output", side_effect=stop_in_verify
                ):
                    result = self.run_pipeline(control=control)
                self.assertEqual(result.outcome, pipeline.RunOutcome.STOPPED)
                self.assertFalse(self.output_path.exists())
                self.assertFalse(list(self.output_path.parent.glob(".*.partial.mkv")))
                manifest = self.manifest()
                self.assertEqual(len(manifest["chunks"]), 3)
                self.assertTrue(manifest["source_complete"])
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertTrue(self.output_path.is_file())
        self.assertEqual(result.chunks_reused, 3)
        self.assertEqual(result.processed_frames, 0)

    def test_abort_during_verify_returns_stopped(self):
        control = JobControl()

        def abort_in_verify(*args, **kwargs):
            control.request_shutdown()
            raise ChunkAborted()

        with mock.patch.object(pipeline, "verify_output", side_effect=abort_in_verify):
            result = self.run_pipeline(control=control)
        self.assertEqual(result.outcome, pipeline.RunOutcome.STOPPED)
        self.assertFalse(self.output_path.exists())
        self.assertFalse(list(self.output_path.parent.glob(".*.partial.mkv")))


class ProgressTests(unittest.TestCase):
    def test_progress_callback_only_tracks_upscale_stage(self):
        import contextlib
        import io

        from enhancia_flashvsrplus import progress

        calls = []
        ui = progress.TimelineUI(
            on_progress=lambda percent, eta: calls.append((percent, eta))
        )
        with contextlib.redirect_stdout(io.StringIO()):
            ui.stage(0, "Analyze")
            ui.update(extra="12 packets")
            ui.stage(1, "Geometry")
            ui.update(extra="active")
            ui.stage(2, "Load model")
            ui.update(extra="loaded")
            self.assertEqual(calls, [])
            ui.stage(3, "Upscale + AV1", total_frames=100, start_frames=0)
            ui.update(frames=25, extra="chunk 1")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], 25)
            ui.stage(5, "Verify")
            ui.update(extra="verified")
            ui.close()
        self.assertEqual(len(calls), 1)
        self.assertLess(calls[0][0], 100)


class OutputValidationTests(unittest.TestCase):
    def setUp(self):
        self.media = make_media(
            streams=[
                {"codec_type": "video", "codec_name": "mpeg2video"},
                {"codec_type": "audio", "codec_name": "ac3"},
                {"codec_type": "subtitle", "codec_name": "dvd_subtitle"},
            ]
        )
        geom = geometry_from_luma([], [], 1024, 576)
        self.layout = build_layout("4x-3x", geom, self.media, "native")
        self.good = {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "av1",
                    "width": self.layout.output_w,
                    "height": self.layout.output_h,
                    "pix_fmt": "yuv420p10le",
                    "color_range": "tv",
                    "color_space": "bt709",
                    "color_transfer": "bt709",
                    "color_primaries": "bt709",
                    "avg_frame_rate": "25/1",
                    "nb_read_packets": "100",
                },
                {"codec_type": "audio", "codec_name": "ac3"},
                {"codec_type": "subtitle", "codec_name": "dvd_subtitle"},
            ]
        }

    def test_good_probe_passes(self):
        self.assertEqual(
            pipeline.validate_output_probe(self.good, self.media, self.layout, 100),
            [],
        )

    def test_problems_detected(self):
        cases = [
            ("codec_name", "hevc", "codec=hevc"),
            ("width", 10, "size=10x"),
            ("pix_fmt", "yuv420p", "pix_fmt=yuv420p"),
            ("color_range", "pc", "color_range=pc"),
            ("color_space", "bt601", "color_space=bt601"),
            ("color_transfer", "smpte170m", "color_transfer=smpte170m"),
            ("color_primaries", "bt470bg", "color_primaries=bt470bg"),
            ("avg_frame_rate", "30000/1001", "fps="),
            ("nb_read_packets", "99", "frames=99"),
            ("nb_read_packets", "0", "frames=0"),
        ]
        for key, value, expected in cases:
            with self.subTest(key=key):
                data = json.loads(json.dumps(self.good))
                data["streams"][0][key] = value
                problems = pipeline.validate_output_probe(
                    data, self.media, self.layout, 100
                )
                self.assertTrue(any(expected in p for p in problems), problems)

    def test_non_video_and_video_count_problems(self):
        data = json.loads(json.dumps(self.good))
        data["streams"] = data["streams"][:1]
        problems = pipeline.validate_output_probe(
            data, self.media, self.layout, 100
        )
        self.assertTrue(any("non-video streams" in p for p in problems))
        data = json.loads(json.dumps(self.good))
        data["streams"].append(dict(data["streams"][0]))
        problems = pipeline.validate_output_probe(
            data, self.media, self.layout, 100
        )
        self.assertTrue(any("Expected one video stream" in p for p in problems))

    def test_attached_picture_is_not_counted_as_video_stream(self):
        data = json.loads(json.dumps(self.good))
        data["streams"].append({
            "codec_type": "video",
            "codec_name": "mjpeg",
            "width": 300,
            "height": 300,
            "disposition": {"attached_pic": 1, "default": 0, "forced": 0},
        })
        self.assertEqual(
            pipeline.validate_output_probe(
                data, self.media, self.layout, 100
            ),
            [],
        )

    def test_stream_metadata_and_format_tags_are_verified(self):
        self.media.streams = [
            {"codec_type": "video", "codec_name": "mpeg2video"},
            {"codec_type": "audio", "codec_name": "ac3", "channels": 6,
             "channel_layout": "5.1", "disposition": {"default": 1, "forced": 0},
             "tags": {"language": "eng", "title": "Surround 5.1",
                      "ENCODER": "Lavc", "DURATION": "00:00:01",
                      "BPS-eng": "256000", "DURATION-eng": "00:00:01",
                      "NUMBER_OF_FRAMES-eng": "25",
                      "NUMBER_OF_BYTES-eng": "1000",
                      "SOURCE_ID-eng": "0180BD",
                      "_STATISTICS_WRITING_APP-eng": "MakeMKV",
                      "_STATISTICS_TAGS-eng": "BPS DURATION"}},
            {"codec_type": "subtitle", "codec_name": "dvd_subtitle",
             "disposition": {"default": 0, "forced": 1},
             "tags": {"language": "eng"}},
        ]
        self.media.format_tags = {"title": "Film", "ENCODER": "Lavf"}
        good = json.loads(json.dumps(self.good))
        good["streams"][1].update({
            "channels": 6, "channel_layout": "5.1",
            "disposition": {"default": 1, "forced": 0},
            "tags": {"language": "eng", "title": "Surround 5.1",
                     "BPS": "256000", "DURATION": "00:00:01",
                     "NUMBER_OF_FRAMES": "25",
                     "NUMBER_OF_BYTES": "1000",
                     "SOURCE_ID": "0180BD",
                     "_STATISTICS_WRITING_APP": "mkvmerge",
                     "_STATISTICS_TAGS": "BPS DURATION"},
        })
        good["streams"][2].update({
            "disposition": {"default": 0, "forced": 1},
            "tags": {"language": "eng"},
        })
        good["format"] = {"tags": {"title": "Film", "creation_time": "now",
                                   "ENCODER": "Lavf"}}
        self.assertEqual(
            pipeline.validate_output_probe(good, self.media, self.layout, 100),
            [],
        )
        bad = json.loads(json.dumps(good))
        bad["streams"][1]["disposition"]["default"] = 0
        problems = pipeline.validate_output_probe(
            bad, self.media, self.layout, 100
        )
        self.assertTrue(any("metadata differs" in p for p in problems), problems)
        bad = json.loads(json.dumps(good))
        bad["streams"][2]["tags"]["language"] = "fre"
        problems = pipeline.validate_output_probe(
            bad, self.media, self.layout, 100
        )
        self.assertTrue(any("metadata differs" in p for p in problems), problems)
        bad = json.loads(json.dumps(good))
        bad["format"]["tags"]["title"] = "Wrong"
        problems = pipeline.validate_output_probe(
            bad, self.media, self.layout, 100
        )
        self.assertTrue(any("format tag" in p for p in problems), problems)

    def _grain_headers_output(self, text):
        from contextlib import contextmanager
        @contextmanager
        def fake_run_command(*args, **kwargs):
            yield text
        return mock.patch.object(pipeline, "_run_command",
                                 side_effect=lambda *a, **k: text)

    def test_inspect_grain_headers_positive_disabled_and_seed(self):
        headers = (
            "film_grain_params_present = 1\n"
            "apply_grain = 1\n"
            "grain_seed = 10956\n"
        )
        with mock.patch.object(pipeline, "_run_command", return_value=headers):
            self.assertEqual(
                pipeline.inspect_grain_headers(
                    Path("x.mkv"), "Classic35", expected_seed=10956
                ),
                [],
            )
            problems = pipeline.inspect_grain_headers(
                Path("x.mkv"), "Classic35", expected_seed=123
            )
            self.assertTrue(any("grain seed" in p for p in problems))
            problems = pipeline.inspect_grain_headers(
                Path("x.mkv"), None
            )
            self.assertTrue(any("disabled" in p for p in problems))
        clean = "film_grain_params_present = 0\napply_grain = 0\n"
        with mock.patch.object(pipeline, "_run_command", return_value=clean):
            self.assertEqual(pipeline.inspect_grain_headers(Path("x.mkv"), None), [])
            problems = pipeline.inspect_grain_headers(Path("x.mkv"), "Classic35")
            self.assertTrue(any("missing" in p for p in problems))

    def test_metadata_signature_detects_flags_chapters_attachments_and_tags(self):
        source = {
            "tracks": [
                {"type": "video", "codec": "MPEG-1/2", "properties": {"uid": 1}},
                {"type": "audio", "codec": "AC-3", "properties": {
                    "codec_id": "A_AC3", "language": "eng",
                    "track_name": "Surround 5.1", "default_track": True,
                    "forced_track": False, "enabled_track": True,
                    "audio_channels": 6, "audio_sampling_frequency": 48000,
                    "uid": 2,
                }},
                {"type": "subtitle", "codec": "DVD subtitles", "properties": {
                    "codec_id": "S_VOBSUB", "language": "eng",
                    "track_name": "English", "default_track": False,
                    "forced_track": True, "enabled_track": True, "uid": 3,
                }},
            ],
            "chapters": [{"num_entries": 2}],
            "attachments": [{"file_name": "cover.jpg", "size": 12,
                             "content_type": "image/jpeg", "uid": 9}],
            "global_tags": [{"title": "Film"}],
            "track_tags": [{"track": 1, "tags": [{"language": "eng"}]}],
        }
        output = json.loads(json.dumps(source))
        output["tracks"][1]["properties"]["uid"] = 99
        output["tracks"][2]["properties"]["forced_track"] = False
        problems = pipeline.validate_output_metadata(source, output)
        self.assertTrue(any("tracks" in p for p in problems), problems)

        good = json.loads(json.dumps(source))
        good["tracks"][1]["properties"]["uid"] = 55
        good["attachments"][0]["uid"] = 77
        self.assertEqual(pipeline.validate_output_metadata(source, good), [])
        for key in ("chapters", "attachments"):
            bad = json.loads(json.dumps(good))
            bad[key] = []
            problems = pipeline.validate_output_metadata(source, bad)
            self.assertTrue(any(key in p for p in problems), (key, problems))


if __name__ == "__main__":
    unittest.main()


class WriterCommandTests(unittest.TestCase):
    def _writer(self, grain_table=None):
        from fractions import Fraction
        from enhancia_flashvsrplus.writer import AV1Writer
        from enhancia_flashvsrplus.media import build_layout, geometry_from_luma
        from tests.support import make_media

        writer = AV1Writer.__new__(AV1Writer)
        media = make_media(width=640, height=480, sar=None,
                           disp_width=640, disp_height=480)
        writer.layout = build_layout("4x-3x", geometry_from_luma([], [], 640, 480), media)
        writer.fps = Fraction(25, 1)
        writer.fps_text = "25/1"
        writer.grain_table = Path(grain_table) if grain_table else None
        writer.output_path = Path("/tmp/chunk.mkv")
        return writer

    def test_commands_use_pinned_svt_for_both_grain_modes(self):
        writer = self._writer()
        prep, svt, mux = writer._commands()
        self.assertIn("ffmpeg", prep[0])
        self.assertEqual(svt[0], "SvtAv1EncApp")
        self.assertIn("--enable-variance-boost", svt)
        self.assertEqual(svt[svt.index("--enable-variance-boost") + 1], "1")
        self.assertIn("--preset", svt)
        self.assertEqual(svt[svt.index("--preset") + 1], "3")
        self.assertEqual(svt[svt.index("--crf") + 1], "32")
        self.assertEqual(svt[svt.index("--tune") + 1], "0")
        self.assertNotIn("--fgs-table", svt)
        self.assertNotIn("libsvtav1", prep)
        self.assertNotIn("libsvtav1", svt)
        self.assertIn("-f", mux)

        writer_grain = self._writer("/tmp/grain.tbl")
        _prep, svt_grain, _mux = writer_grain._commands()
        self.assertIn("--film-grain", svt_grain)
        self.assertEqual(svt_grain[svt_grain.index("--fgs-table") + 1], "/tmp/grain.tbl")

    def test_missing_svt_binary_raises_readable_error(self):
        from unittest import mock
        writer = self._writer()
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                writer._start()
        self.assertIn("SvtAv1EncApp", str(ctx.exception))
