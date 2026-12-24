"""Submission validation and option defaults/rejection tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from enhancia_flashvsrplus.errors import ValidationError
from enhancia_flashvsrplus.jobspec import JobOptions, resolve_submission, validate_options
from tests.support import make_config, make_mkv


class JobspecTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.mkv = make_mkv(self.config)
        self.output_dir = Path(self.config.output_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_mode_required_and_defaults(self):
        params = {"input": str(self.mkv), "options": {"mode": "4x-3x"}}
        resolved = resolve_submission(params, self.config)
        self.assertEqual(
            resolved.options,
            JobOptions(mode="4x-3x", grain_preset="Classic35", input_pixels="native"),
        )
        self.assertEqual(
            resolved.output_path,
            (self.output_dir / "movie - Upscaled.mkv").resolve(),
        )
        self.assertIs(resolved.parameters, params)
        for missing in (
            {"input": str(self.mkv)},
            {"input": str(self.mkv), "options": {}},
            {"input": str(self.mkv), "options": None},
        ):
            with self.subTest(params=missing):
                with self.assertRaises(ValidationError):
                    resolve_submission(missing, self.config)

    def test_explicit_options_and_case_insensitive_grain(self):
        resolved = resolve_submission(
            {
                "input": str(self.mkv),
                "output": str(self.output_dir / "custom.mkv"),
                "options": {
                    "mode": "4x-2x",
                    "grain_preset": "modern35-1",
                    "input_pixels": "native",
                },
            },
            self.config,
        )
        self.assertEqual(
            resolved.options,
            JobOptions(mode="4x-2x", grain_preset="Modern35-1", input_pixels="native"),
        )
        self.assertEqual(
            resolved.output_path, (self.output_dir / "custom.mkv").resolve()
        )
        disabled = resolve_submission(
            {"input": str(self.mkv), "options": {"mode": "2x", "grain_preset": None}},
            self.config,
        )
        self.assertIsNone(disabled.options.grain_preset)
        disabled2 = resolve_submission(
            {"input": str(self.mkv), "options": {"mode": "2x", "grain_preset": "None"}},
            self.config,
        )
        self.assertIsNone(disabled2.options.grain_preset)

    def test_square_input_pixels_deferred_and_rejected(self):
        with self.assertRaises(ValidationError) as ctx:
            resolve_submission(
                {
                    "input": str(self.mkv),
                    "options": {"mode": "4x", "input_pixels": "square"},
                },
                self.config,
            )
        self.assertIn("square", str(ctx.exception).lower())
        self.assertIn("not supported", str(ctx.exception).lower())
        with self.assertRaises(ValidationError):
            validate_options({"mode": "4x", "input_pixels": "anime"})
        with self.assertRaises(ValidationError):
            validate_options({"mode": "4x", "input_pixels": None})

    def test_input_validation(self):
        cases = [
            None, [], {}, {"input": ""}, {"input": "relative.mkv"},
            {"input": str(self.mkv), "extra": 1, "options": {"mode": "4x"}},
            {"input": str(self.root / "missing.mkv"), "options": {"mode": "4x"}},
            {"input": str(self.config.output_dir / "x.mkv"), "options": {"mode": "4x"}},
        ]
        for params in cases:
            with self.subTest(params=params):
                with self.assertRaises(ValidationError):
                    resolve_submission(params, self.config)
        not_mkv = make_mkv(self.config, "movie.avi")
        with self.assertRaises(ValidationError):
            resolve_submission({"input": str(not_mkv), "options": {"mode": "4x"}}, self.config)
        directory = Path(self.config.input_dir) / "dir.mkv"
        directory.mkdir()
        with self.assertRaises(ValidationError):
            resolve_submission({"input": str(directory), "options": {"mode": "4x"}}, self.config)

    def test_output_validation_and_never_overwrite(self):
        existing = self.output_dir / "exists.mkv"
        existing.write_bytes(b"x")
        invalid_outputs = [
            "relative.mkv",
            str(self.config.input_dir / "out.mkv"),
            str(self.output_dir),
            str(self.output_dir / "out.mp4"),
            str(existing),
        ]
        for output in invalid_outputs:
            with self.subTest(output=output):
                with self.assertRaises(ValidationError):
                    resolve_submission(
                        {"input": str(self.mkv), "output": output,
                         "options": {"mode": "4x"}},
                        self.config,
                    )
        symlink = self.output_dir / "link.mkv"
        symlink.symlink_to(existing)
        with self.assertRaises(ValidationError):
            resolve_submission(
                {"input": str(self.mkv), "output": str(symlink),
                 "options": {"mode": "4x"}},
                self.config,
            )
        broken = self.output_dir / "broken.mkv"
        broken.symlink_to(self.output_dir / "missing.mkv")
        for check_existing in (True, False):
            with self.subTest(broken_symlink=check_existing):
                with self.assertRaises(ValidationError):
                    resolve_submission(
                        {"input": str(self.mkv), "output": str(broken),
                         "options": {"mode": "4x"}},
                        self.config,
                        check_existing=check_existing,
                    )
        alias = Path(self.config.input_dir) / "alias.mkv"
        alias.symlink_to(self.mkv)
        resolved_alias = resolve_submission(
            {"input": str(alias), "options": {"mode": "4x"}}, self.config
        )
        self.assertEqual(
            resolved_alias.output_path,
            (self.output_dir / "alias - Upscaled.mkv").resolve(),
        )
        for bad in ("/input/a\x00b.mkv", "/output/a\x00b.mkv"):
            with self.subTest(nul_path=bad):
                with self.assertRaises(ValidationError):
                    resolve_submission(
                        {"input": str(self.mkv), "output": bad,
                         "options": {"mode": "4x"}},
                        self.config,
                    )
        resolved = resolve_submission(
            {"input": str(self.mkv), "output": str(existing),
             "options": {"mode": "4x"}},
            self.config,
            check_existing=False,
        )
        self.assertEqual(resolved.output_path, existing.resolve())

    def test_option_validation(self):
        valid = validate_options({"mode": "4x-3x"})
        self.assertEqual(
            valid,
            JobOptions(mode="4x-3x", grain_preset="Classic35",
                       input_pixels="native"),
        )
        invalid = [
            None, [], "x", 1, {},
            {"unknown": True, "mode": "4x"},
            {"mode": None}, {"mode": 4},
            {"mode": "3x"}, {"mode": "4x-4x"},
            {"mode": "4x", "grain_preset": "bogus"},
            {"mode": "4x", "grain_preset": 1},
            {"mode": "4x", "input_pixels": "square"},
            {"mode": "4x", "input_pixels": "anime"},
            {"mode": "4x", "input_pixels": None},
        ]
        for options in invalid:
            with self.subTest(options=options):
                with self.assertRaises(ValidationError):
                    validate_options(options)


if __name__ == "__main__":
    unittest.main()
