"""Keyframe seek selection and frame helper tests (no GPU/media required)."""
from __future__ import annotations

import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from enhancia_flashvsrplus import frames
from enhancia_flashvsrplus.errors import ChunkAborted
from tests.support import make_media


class KeyframeSeekTests(unittest.TestCase):
    def test_keyframe_seek_chooses_latest_keyframe_at_or_before_target(self):
        media = make_media()
        with mock.patch.object(
            frames, "_video_keyframes",
            return_value=[(2, 0.08), (14, 0.56), (26, 1.04)],
        ):
            self.assertEqual(
                frames.keyframe_seek(Path("movie.mkv"), media, 20),
                (0.56, 6),
            )
            self.assertEqual(
                frames.keyframe_seek(Path("movie.mkv"), media, 14),
                (0.56, 0),
            )
            self.assertIsNone(
                frames.keyframe_seek(Path("movie.mkv"), media, 1)
            )
            self.assertIsNone(
                frames.keyframe_seek(Path("movie.mkv"), media, 0)
            )

    def test_keyframe_seek_propagates_abort_and_falls_back_on_probe_error(self):
        media = make_media()
        with mock.patch.object(
            frames, "_video_keyframes", side_effect=ChunkAborted()
        ):
            with self.assertRaises(ChunkAborted):
                frames.keyframe_seek(Path("movie.mkv"), media, 20)
        with mock.patch.object(
            frames, "_video_keyframes", side_effect=RuntimeError("ffprobe failed")
        ):
            self.assertIsNone(frames.keyframe_seek(Path("movie.mkv"), media, 20))

    def test_video_keyframes_maps_pts_to_display_frame_indices(self):
        first = '{"frames":[{"pts_time":"0.040000"}]}'
        keys = (
            '{"frames":[{"pts_time":"0.040000"},'
            '{"pts_time":"0.560000"},{"pts_time":"1.040000"}]}'
        )
        media = make_media(fps=Fraction(25, 1))
        frames._KEYFRAME_CACHE.clear()
        with mock.patch.object(
            frames, "run_process", side_effect=[(0, first, ""), (0, keys, "")]
        ):
            result = frames._video_keyframes(Path(__file__), media)
        self.assertEqual(result, [(0, 0.04), (13, 0.56), (25, 1.04)])


if __name__ == "__main__":
    unittest.main()
