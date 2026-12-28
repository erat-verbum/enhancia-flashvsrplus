"""Geometry, native storage mapping, layout and filter construction tests."""
from __future__ import annotations

import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from enhancia_flashvsrplus import media as media_mod
from enhancia_flashvsrplus.media import (
    MODE_OUTPUT_CANVAS,
    build_layout,
    decode_filter,
    geometry_from_luma,
    map_display_span_to_storage,
    parse_fraction,
)
from tests.support import make_media


class GeometryTests(unittest.TestCase):
    def test_parse_fraction(self):
        self.assertEqual(parse_fraction("64:45"), Fraction(64, 45))
        self.assertEqual(parse_fraction("30000/1001"), Fraction(30000, 1001))
        self.assertIsNone(parse_fraction("N/A"))
        self.assertIsNone(parse_fraction("0/0"))
        self.assertIsNone(parse_fraction("0:1"))
        self.assertIsNone(parse_fraction("garbage"))

    def test_geometry_no_samples_and_threshold_exclusive(self):
        geom = geometry_from_luma([], [], 1024, 576)
        self.assertEqual(
            (geom.crop_x, geom.crop_y, geom.crop_w, geom.crop_h),
            (0, 0, 1024, 576),
        )
        self.assertEqual(geom.note, "no-sample/full frame")
        dim = geometry_from_luma([3.0] * 10, [3.0] * 10, 10, 10)
        self.assertEqual((dim.crop_w, dim.crop_h), (10, 10))
        visible = geometry_from_luma([3.1] * 10, [3.1] * 10, 10, 10)
        self.assertEqual((visible.crop_w, visible.crop_h), (10, 10))

    def test_standard_cinematic_letterbox_uses_centered_16_7(self):
        # 1024x576 active 1024x420 => detected aspect 2.438, in [2.05, 2.55].
        rows = [0.0] * 78 + [50.0] * 420 + [0.0] * 78
        cols = [50.0] * 1024
        geom = geometry_from_luma(rows, cols, 1024, 576)
        self.assertTrue(geom.letterboxed)
        self.assertFalse(geom.pillarboxed)
        self.assertEqual((geom.crop_x, geom.crop_y), (0, 64))
        self.assertEqual((geom.crop_w, geom.crop_h), (1024, 448))
        self.assertIn("standard 16:7 crop", geom.note)

    def test_non_cinematic_letterbox_uses_even_detected_bounds(self):
        # Active aspect ~2.62 is outside the standard 16:7 range.
        rows = [0.0] * 80 + [50.0] * 400 + [0.0] * 96
        geom = geometry_from_luma(rows, [50.0] * 1024, 1024, 576)
        self.assertTrue(geom.letterboxed)
        self.assertEqual((geom.crop_y, geom.crop_h), (80, 400))
        media = make_media(
            width=1024, height=576, sar=None, disp_width=1024, disp_height=576
        )
        layout = build_layout("4x", geom, media)
        self.assertEqual((layout.active_w, layout.active_h), (4096, 1600))
        self.assertEqual((layout.pad_x, layout.pad_y), (0, 352))

    def test_pillarbox_geometry_maps_to_storage_and_layout(self):
        cols = [0.0] * 128 + [50.0] * 768 + [0.0] * 128
        geom = geometry_from_luma([50.0] * 576, cols, 1024, 576)
        self.assertTrue(geom.pillarboxed)
        self.assertFalse(geom.letterboxed)
        self.assertEqual((geom.crop_x, geom.crop_y), (128, 0))
        self.assertEqual((geom.crop_w, geom.crop_h), (768, 576))
        media = make_media()
        layout = build_layout("4x-3x", geom, media)
        self.assertEqual(
            (layout.decode_crop_x, layout.decode_crop_y,
             layout.decode_crop_w, layout.decode_crop_h),
            (90, 0, 540, 576),
        )
        self.assertEqual((layout.input_w, layout.input_h), (540, 576))
        self.assertEqual((layout.active_w, layout.active_h), (2304, 1728))
        self.assertEqual((layout.pad_x, layout.pad_y), (384, 0))
        self.assertEqual((layout.model_w, layout.model_h), (2048, 2304))
        self.assertEqual((layout.output_w, layout.output_h), (3072, 1728))
        self.assertIn("scale=3072:2304:flags=lanczos", layout.vf_chain)
        self.assertIn("scale=2304:1728:flags=lanczos", layout.vf_chain)
        self.assertIn("pad=3072:1728:384:0:color=black", layout.vf_chain)

    def test_map_display_span_to_storage(self):
        self.assertEqual(map_display_span_to_storage(0, 1024, 720, 1024), (0, 720))
        self.assertEqual(map_display_span_to_storage(0, 512, 720, 1024), (0, 360))
        self.assertEqual(map_display_span_to_storage(200, 600, 720, 1024), (141, 421))
        self.assertEqual(map_display_span_to_storage(0, 512, 512, 512), (0, 512))

    def test_native_letterbox_layout_uses_storage_crop_and_11_16_model(self):
        media = make_media()
        geom = geometry_from_luma(
            [0.0] * 64 + [50.0] * 448 + [0.0] * 64,
            [50.0] * 1024,
            1024,
            576,
        )
        layout = build_layout("4x-3x", geom, media)
        self.assertEqual(layout.input_pixels, "native")
        self.assertEqual(
            (layout.decode_crop_x, layout.decode_crop_y,
             layout.decode_crop_w, layout.decode_crop_h),
            (0, 64, 720, 448),
        )
        self.assertEqual((layout.input_w, layout.input_h), (720, 448))
        # 4096*11/16 = 2816; active 16:7 height 1792 is already 256-multiple.
        self.assertEqual((layout.model_w, layout.model_h), (2816, 1792))
        self.assertEqual((layout.model_scale, layout.output_w, layout.output_h),
                         (4, 3072, 1728))
        self.assertEqual((layout.active_w, layout.active_h), (3072, 1344))
        self.assertEqual((layout.pad_x, layout.pad_y), (0, 192))
        self.assertIn("scale=4096:1792:flags=lanczos", layout.vf_chain)
        self.assertIn("scale=3072:1344:flags=lanczos", layout.vf_chain)
        self.assertIn("pad=3072:1728:0:192:color=black", layout.vf_chain)
        self.assertIn("zscale=matrixin=gbr:matrix=709:range=limited", layout.vf_chain)

    def test_all_modes_have_fixed_full_canvases_and_2x_half_grid(self):
        media = make_media()
        geom = geometry_from_luma([], [], 1024, 576)
        expected = {
            "2x": (2048, 1152),
            "4x": (4096, 2304),
            "4x-2x": (2048, 1152),
            "4x-3x": (3072, 1728),
        }
        self.assertEqual(
            {m: (w, h) for m, (w, h) in MODE_OUTPUT_CANVAS.items()}, expected
        )
        for mode, dims in expected.items():
            with self.subTest(mode=mode):
                layout = build_layout(mode, geom, media)
                self.assertEqual((layout.output_w, layout.output_h), dims)
                if mode == "2x":
                    self.assertEqual((layout.model_w, layout.model_h),
                                     (1408, 1152))
                    self.assertEqual(layout.model_scale, 2)
                else:
                    self.assertEqual((layout.model_w, layout.model_h),
                                     (2816, 2304))
                    self.assertEqual(layout.model_scale, 4)

    def test_4_3_display_cinematic_letterbox_uses_true_16_7(self):
        media = make_media(
            width=640, height=480, sar=None, disp_width=640, disp_height=480
        )
        rows = [0.0] * 104 + [50.0] * 272 + [0.0] * 104
        geom = geometry_from_luma(rows, [50.0] * 640, 640, 480)
        self.assertTrue(geom.letterboxed)
        self.assertEqual((geom.crop_x, geom.crop_y), (0, 100))
        self.assertEqual((geom.crop_w, geom.crop_h), (640, 280))
        layout = build_layout("4x-3x", geom, media)
        self.assertEqual((layout.active_w, layout.active_h), (3072, 1344))
        self.assertEqual((layout.pad_x, layout.pad_y), (0, 192))
        self.assertEqual((layout.model_w, layout.model_h), (2816, 1792))

    def test_arbitrary_pillarbox_preserves_detected_aspect(self):
        media = make_media()
        cols = [0.0] * 80 + [50.0] * 864 + [0.0] * 80
        geom = geometry_from_luma([50.0] * 576, cols, 1024, 576)
        self.assertEqual((geom.crop_x, geom.crop_w), (80, 864))
        layout = build_layout("4x", geom, media)
        self.assertEqual((layout.active_w, layout.active_h), (3456, 2304))
        self.assertEqual((layout.pad_x, layout.pad_y), (320, 0))
        self.assertEqual((layout.model_w, layout.model_h), (2304, 2304))
        self.assertIn("scale=3456:2304:flags=lanczos", layout.vf_chain)
        self.assertIn("pad=4096:2304:320:0:color=black", layout.vf_chain)
        layout3 = build_layout("4x-3x", geom, media)
        self.assertEqual((layout3.active_w, layout3.active_h), (2592, 1728))
        self.assertEqual((layout3.pad_x, layout3.pad_y), (240, 0))
        self.assertIn("scale=2592:1728:flags=lanczos", layout3.vf_chain)

    def test_layout_rejects_square_unknown_mode_and_bad_geometry(self):
        media = make_media()
        geom = geometry_from_luma([], [], 1024, 576)
        with self.assertRaises(ValueError):
            build_layout("4x-3x", geom, media, "square")
        with self.assertRaises(ValueError):
            build_layout("4x-3x", geom, media, "anime")
        with self.assertRaises(ValueError):
            build_layout("3x", geom, media)
        bad = geom.__class__(1024, 576, 0, 0, 0, 0, False, False, 1.0, "bad")
        with self.assertRaises(RuntimeError):
            build_layout("4x", bad, media)

    def test_decode_filter_uses_storage_crop_without_pre_model_resample(self):
        media = make_media(field_order="tt")
        geom = geometry_from_luma(
            [0.0] * 64 + [50.0] * 448 + [0.0] * 64,
            [50.0] * 1024,
            1024,
            576,
        )
        layout = build_layout("4x-3x", geom, media)
        vf = decode_filter(media, geom, layout, start_frame=100, max_frames=50)
        self.assertIn("fps=25/1", vf)
        self.assertNotIn("bwdif", vf)
        self.assertNotIn("scale=1024:576", vf)
        self.assertIn("trim=start_frame=100:end_frame=150,setpts=PTS-STARTPTS", vf)
        self.assertIn("format=rgb24,crop=720:448:0:64", vf)

    def test_probe_uses_duration_tag_without_subtracting_start(self):
        stream = {
            "codec_type": "video",
            "codec_name": "mpeg2video",
            "width": 720,
            "height": 480,
            "sample_aspect_ratio": "853:720",
            "avg_frame_rate": "30000/1001",
            "r_frame_rate": "30000/1001",
            "start_time": "0.084000",
            "nb_read_packets": "240",
            "tags": {"DURATION": "00:00:10.010000000"},
        }
        data = {
            "streams": [stream],
            "format": {"duration": "10.090000", "size": "1000"},
        }
        with mock.patch.object(media_mod, "probe_json", return_value=data):
            probed = media_mod.probe_media(Path("dummy.mkv"))
        self.assertEqual(probed.fps, Fraction(24000, 1001))
        self.assertAlmostEqual(probed.video_duration, 10.01)
        self.assertEqual((probed.disp_width, probed.disp_height), (854, 480))

    def test_probe_uses_frame_rate_when_packets_missing_and_rejects_zero_fps(self):
        stream = {
            "codec_type": "video", "codec_name": "mpeg2video",
            "width": 720, "height": 480, "sample_aspect_ratio": "853:720",
            "avg_frame_rate": "24000/1001", "r_frame_rate": "24000/1001",
            "duration": "10.000",
        }
        data = {
            "streams": [stream],
            "format": {"duration": "10.010", "size": "1000"},
        }
        with mock.patch.object(media_mod, "probe_json", return_value=data):
            probed = media_mod.probe_media(Path("dummy.mkv"))
        self.assertEqual(probed.fps, Fraction(24000, 1001))
        stream_bad = {
            "codec_type": "video", "codec_name": "mpeg2video",
            "width": 720, "height": 480,
            "avg_frame_rate": "0/1", "r_frame_rate": "0/1",
        }
        data_bad = {"streams": [stream_bad], "format": {"duration": "10.0", "size": "1000"}}
        with mock.patch.object(media_mod, "probe_json", return_value=data_bad):
            probed_bad = media_mod.probe_media(Path("dummy.mkv"))
        self.assertEqual(probed_bad.fps, Fraction(25, 1))

    def test_probe_rejects_missing_or_multiple_video_streams(self):
        path = Path("dummy.mkv")
        with mock.patch.object(
            media_mod, "probe_json", return_value={"streams": [], "format": {}}
        ):
            with self.assertRaises(RuntimeError) as ctx:
                media_mod.probe_media(path)
        self.assertIn("No video stream", str(ctx.exception))
        video = {
            "codec_type": "video", "codec_name": "mpeg2video",
            "width": 720, "height": 576, "nb_read_packets": "25",
        }
        data = {
            "streams": [video, dict(video)],
            "format": {"duration": "1.0", "size": "1000"},
        }
        with mock.patch.object(media_mod, "probe_json", return_value=data):
            with self.assertRaises(RuntimeError) as ctx:
                media_mod.probe_media(path)
        self.assertIn("Expected one video stream", str(ctx.exception))

    def test_count_video_frames_parses_ffprobe_and_rejects_missing_count(self):
        with mock.patch.object(
            media_mod, "run_process",
            return_value=(0, '{"streams":[{"nb_read_frames":"42"}]}', ""),
        ) as run:
            count = media_mod.count_video_frames(Path("dummy.mkv"))
        self.assertEqual(count, 42)
        cmd = run.call_args.args[0]
        self.assertIn("-count_frames", cmd)
        self.assertEqual(cmd[cmd.index("-select_streams") + 1], "V:0")
        with mock.patch.object(
            media_mod, "run_process",
            return_value=(0, '{"streams":[{}]}', ""),
        ):
            with self.assertRaises(RuntimeError):
                media_mod.count_video_frames(Path("dummy.mkv"))

    def test_probe_ignores_attached_picture_video_streams(self):
        cover = {
            "index": 0,
            "codec_type": "video",
            "codec_name": "mjpeg",
            "width": 300,
            "height": 300,
            "disposition": {"attached_pic": 1, "default": 0, "forced": 0},
        }
        main = {
            "index": 1,
            "codec_type": "video",
            "codec_name": "mpeg2video",
            "width": 720,
            "height": 576,
            "sample_aspect_ratio": "1:1",
            "avg_frame_rate": "25/1",
            "r_frame_rate": "25/1",
            "nb_read_packets": "25",
            "disposition": {"attached_pic": 0, "default": 1, "forced": 0},
        }
        data = {
            "streams": [cover, main],
            "format": {"duration": "1.0", "size": "1000"},
        }
        with mock.patch.object(media_mod, "probe_json", return_value=data):
            probed = media_mod.probe_media(Path("dummy.mkv"))
        self.assertEqual((probed.width, probed.height), (720, 576))
        self.assertEqual(probed.video_index, 1)
        self.assertEqual(probed.packets, 25)


if __name__ == "__main__":
    unittest.main()
