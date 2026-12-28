"""Atomic filesystem helpers and resumable checkpoint manifest tests."""
from __future__ import annotations

import errno
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from enhancia_flashvsrplus import checkpoints
from enhancia_flashvsrplus import utils as utils_mod
from enhancia_flashvsrplus.errors import ChunkAborted
from enhancia_flashvsrplus.utils import (
    file_sha256,
    publish_file,
    run_process,
    read_json,
    remove_path,
    write_json_atomic,
)


class UtilsTests(unittest.TestCase):
    def test_write_json_atomic_and_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "data.json"
            write_json_atomic(path, {"a": [1, 2], "b": "ü"})
            self.assertEqual(read_json(path), {"a": [1, 2], "b": "ü"})
            self.assertIsNone(read_json(Path(tmp) / "missing.json"))

    def test_publish_file_atomic_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "work" / "final.mkv"
            src.parent.mkdir()
            src.write_bytes(b"output")
            dest = root / "output" / "final.mkv"
            publish_file(src, dest)
            self.assertEqual(dest.read_bytes(), b"output")
            self.assertFalse(src.exists())

            other = root / "other.mkv"
            other.write_bytes(b"new")
            with self.assertRaises(FileExistsError):
                publish_file(other, dest)
            self.assertEqual(dest.read_bytes(), b"output")
            self.assertTrue(other.exists())

    def test_run_process_allowed_codes_and_abort(self):
        import sys
        from enhancia_flashvsrplus.control import JobControl

        rc, out, err = run_process(
            [sys.executable, "-c", "import sys; print('hi'); sys.exit(1)"],
            allowed_codes=(0, 1),
            merge_stderr=False,
        )
        self.assertEqual(rc, 1)
        self.assertEqual(out.strip(), "hi")
        with self.assertRaises(RuntimeError):
            run_process([sys.executable, "-c", "import sys; sys.exit(1)"])
        control = JobControl()
        control.request_cancel()
        with self.assertRaises(ChunkAborted):
            run_process([sys.executable, "-c", "import time; time.sleep(5)"], control=control)

    def test_control_suspend_is_cooperative_yield_not_abort(self):
        from enhancia_flashvsrplus.control import JobControl

        control = JobControl()
        self.assertFalse(control.stop_requested)
        control.request_suspend()
        self.assertTrue(control.suspend_requested)
        self.assertTrue(control.stop_requested)
        self.assertFalse(control.abort_requested)

    def test_publish_file_aborts_before_publish(self):
        from enhancia_flashvsrplus.control import JobControl
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "final.mkv"
            src.write_bytes(b"data")
            dest = root / "out" / "final.mkv"
            control = JobControl()
            control.request_cancel()
            with self.assertRaises(ChunkAborted):
                publish_file(src, dest, control=control)
            self.assertFalse(dest.exists())
            self.assertTrue(src.exists())

    def test_publish_file_fsyncs_and_ignores_source_unlink_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "work" / "final.mkv"
            src.parent.mkdir()
            src.write_bytes(b"output")
            dest = root / "out" / "final.mkv"
            real_unlink = os.unlink

            def fail_source_unlink(path, *args, **kwargs):
                if Path(path) == src:
                    raise PermissionError("source is read-only")
                return real_unlink(path, *args, **kwargs)

            with mock.patch.object(utils_mod, "_fsync_file") as fsync_file, \
                    mock.patch.object(utils_mod, "_fsync_directory") as fsync_dir, \
                    mock.patch.object(utils_mod.os, "unlink",
                                      side_effect=fail_source_unlink):
                publish_file(src, dest)
            fsync_file.assert_called_once_with(src)
            fsync_dir.assert_called_once_with(dest.parent)
            self.assertEqual(dest.read_bytes(), b"output")
            self.assertTrue(src.exists())

    def test_publish_file_cross_device_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "work" / "final.mkv"
            src.parent.mkdir()
            src.write_bytes(b"cross-device output")
            dest = root / "out" / "final.mkv"
            calls = []
            real_link = os.link

            def cross_device_once(source, destination):
                calls.append((Path(source), Path(destination)))
                if len(calls) == 1:
                    raise OSError(errno.EXDEV, "cross-device link")
                return real_link(source, destination)

            with mock.patch.object(utils_mod.os, "link",
                                   side_effect=cross_device_once):
                publish_file(src, dest)
            self.assertEqual(dest.read_bytes(), b"cross-device output")
            self.assertFalse(src.exists())
            self.assertEqual(len(calls), 2)
            self.assertEqual(list(dest.parent.glob(".*.tmp")), [])

    def test_remove_path_files_and_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "file"
            f.write_text("x")
            d = root / "dir"
            d.mkdir()
            (d / "child").write_text("y")
            remove_path(f)
            remove_path(d)
            self.assertFalse(f.exists())
            self.assertFalse(d.exists())
            remove_path(root / "missing")


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.checkpoints = self.root / "checkpoints"
        self.work = self.root / "work"
        self.identity = {"input": "/input/movie.mkv", "mode": "4x-3x"}

    def tearDown(self):
        self.tmp.cleanup()

    def _add_chunk(self, manifest, index, start, frames, size=8):
        name = checkpoints.chunk_filename(index)
        data = bytes([index % 256]) * size
        (self.checkpoints / name).write_bytes(data)
        entry = {
            "index": index,
            "start": start,
            "end": start + frames,
            "frames": frames,
            "file": name,
            "size": len(data),
            "sha256": file_sha256(self.checkpoints / name),
        }
        manifest["chunks"].append(entry)
        manifest["total_frames"] = start + frames
        write_json_atomic(checkpoints.manifest_path(self.checkpoints), manifest)
        return entry

    def test_fresh_prepare_creates_manifest_and_cleans_leftovers(self):
        self.checkpoints.mkdir()
        (self.checkpoints / "chunk_00000.mkv").write_bytes(b"orphan")
        (self.checkpoints / "state.pt").write_bytes(b"stale")
        (self.checkpoints / ".grain_chunk_00000.tbl").write_text("stale")
        (self.checkpoints / ".manifest.json.stale").write_text("stale")
        self.work.mkdir()
        (self.work / "chunk_00000.partial.mkv").write_bytes(b"partial")
        (self.work / ".grain_chunk_00000.tbl").write_text("stale")
        manifest, mpath = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["chunks"], [])
        self.assertFalse(manifest["source_complete"])
        self.assertEqual(manifest["total_frames"], 0)
        self.assertEqual(manifest["mode"], "4x-3x")
        self.assertEqual(json.loads(mpath.read_text())["input"], "/input/movie.mkv")
        self.assertFalse((self.checkpoints / "chunk_00000.mkv").exists())
        self.assertFalse((self.checkpoints / "state.pt").exists())
        self.assertFalse((self.checkpoints / ".grain_chunk_00000.tbl").exists())
        self.assertFalse((self.checkpoints / ".manifest.json.stale").exists())
        self.assertTrue(self.checkpoints.exists())
        self.assertTrue(self.work.exists())
        self.assertEqual(list(self.work.iterdir()), [])

    def test_resume_reuses_valid_completed_chunks(self):
        manifest, mpath = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        first = self._add_chunk(manifest, 0, 0, 32)
        second = self._add_chunk(manifest, 1, 32, 32)
        manifest["source_complete"] = True
        write_json_atomic(mpath, manifest)
        (self.work / "stale.log").write_text("log")
        (self.checkpoints / ".grain_chunk_00001.tbl").write_text("stale")
        (self.checkpoints / ".manifest.json.stale").write_text("stale")

        resumed, _ = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        self.assertEqual(resumed["chunks"], [first, second])
        self.assertTrue(resumed["source_complete"])
        self.assertEqual(resumed["total_frames"], 64)
        self.assertFalse((self.work / "stale.log").exists())
        self.assertFalse((self.checkpoints / ".grain_chunk_00001.tbl").exists())
        self.assertFalse((self.checkpoints / ".manifest.json.stale").exists())

    def test_manifest_mismatch_is_rejected(self):
        checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        with self.assertRaises(RuntimeError) as ctx:
            checkpoints.prepare_checkpoints(
                self.checkpoints,
                self.work,
                {"input": "/input/other.mkv", "mode": "4x-3x"},
            )
        self.assertIn("input", str(ctx.exception))
        self.assertIn("does not match", str(ctx.exception))

    def test_corrupt_manifest_is_rejected(self):
        self.checkpoints.mkdir()
        checkpoints.manifest_path(self.checkpoints).write_text("{broken")
        with self.assertRaises(RuntimeError):
            checkpoints.prepare_checkpoints(
                self.checkpoints, self.work, self.identity
            )

    def test_invalid_tail_missing_or_corrupt_chunk_is_discarded(self):
        manifest, mpath = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        self._add_chunk(manifest, 0, 0, 32)
        self._add_chunk(manifest, 1, 32, 32)
        manifest["source_complete"] = True
        manifest["state"] = {"file": "state.pt", "frame": 64}
        write_json_atomic(mpath, manifest)
        (self.checkpoints / "state.pt").write_bytes(b"bad-state")
        # Corrupt chunk 1 size -> chunk 1 must be discarded (and source flag reset).
        (self.checkpoints / "chunk_00001.mkv").write_bytes(b"x" * 8)

        resumed, _ = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        self.assertEqual([c["index"] for c in resumed["chunks"]], [0])
        self.assertEqual(resumed["total_frames"], 32)
        self.assertFalse(resumed["source_complete"])
        self.assertFalse((self.checkpoints / "chunk_00001.mkv").exists())
        self.assertFalse((self.checkpoints / "state.pt").exists())
        self.assertNotIn("state", resumed)

    def test_unreferenced_chunk_and_restart_discard_state(self):
        manifest, mpath = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        self._add_chunk(manifest, 0, 0, 32)
        (self.checkpoints / "chunk_00001.mkv").write_bytes(b"orphan")
        resumed, _ = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        self.assertEqual(len(resumed["chunks"]), 1)
        self.assertFalse((self.checkpoints / "chunk_00001.mkv").exists())

        fresh, _ = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity, restart=True
        )
        self.assertEqual(fresh["chunks"], [])
        self.assertEqual(fresh["total_frames"], 0)
        self.assertFalse((self.checkpoints / "chunk_00000.mkv").exists())


    def test_chunk_filename_sequence(self):
        self.assertEqual(checkpoints.chunk_filename(0), "chunk_00000.mkv")
        self.assertEqual(checkpoints.chunk_filename(12), "chunk_00012.mkv")

    def test_stale_state_and_total_frames_are_dropped_and_rewritten(self):
        manifest, mpath = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        self._add_chunk(manifest, 0, 0, 32)
        manifest["state"] = {"file": "state.pt", "frame": 32}
        manifest["total_frames"] = 999
        write_json_atomic(mpath, manifest)

        resumed, _ = checkpoints.prepare_checkpoints(
            self.checkpoints, self.work, self.identity
        )
        self.assertEqual(resumed["total_frames"], 32)
        self.assertNotIn("state", resumed)
        on_disk = json.loads(mpath.read_text())
        self.assertEqual(on_disk["total_frames"], 32)
        self.assertNotIn("state", on_disk)


if __name__ == "__main__":
    unittest.main()
