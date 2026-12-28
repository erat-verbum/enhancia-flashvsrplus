"""Resumable chunk manifest and completed-chunk storage."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

from .utils import file_sha256, remove_path, write_json_atomic


def chunk_filename(index: int) -> str:
    return f"chunk_{index:05d}.mkv"


def manifest_path(checkpoint_dir: Path) -> Path:
    return Path(checkpoint_dir) / "manifest.json"


def _clear_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in list(path.iterdir()):
        remove_path(child)


def _clean_temp_files(directory: Path) -> None:
    directory = Path(directory)
    if not directory.is_dir():
        return
    for pattern in (
        ".grain_chunk_*.tbl", ".manifest.json.*", "*.tmp", "*.partial.mkv",
        "state.pt", "state.pt.*", "anchor*.u8",
    ):
        for path in directory.glob(pattern):
            with contextlib.suppress(FileNotFoundError):
                path.unlink()


def prepare_checkpoints(
    checkpoint_dir: Path,
    work_dir: Path,
    identity: dict,
    restart: bool = False,
) -> tuple[dict, Path]:
    """Load/resume or create a persistent chunk checkpoint directory.

    Transient work files are always discarded. A saved manifest must match the
    current immutable identity; an invalid trailing chunk entry causes that
    chunk and everything after it to be discarded and recomputed.
    """
    checkpoint_dir = Path(checkpoint_dir)
    work_dir = Path(work_dir)
    if restart:
        remove_path(checkpoint_dir)
        remove_path(work_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    _clear_dir(work_dir)
    _clean_temp_files(checkpoint_dir)
    mpath = manifest_path(checkpoint_dir)

    if mpath.exists():
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Resume manifest is unreadable: {mpath} ({exc})"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"Resume manifest is invalid: {mpath}")
        for key, value in identity.items():
            if data.get(key) != value:
                raise RuntimeError(
                    f"Cannot resume {checkpoint_dir}: saved {key}={data.get(key)!r} "
                    f"does not match current {key}={value!r}. "
                    "Delete the checkpoint/work directory to discard saved chunks."
                )
        chunks = data.get("chunks", [])
        if not isinstance(chunks, list):
            raise RuntimeError(
                f"Resume manifest is invalid: chunks must be a list ({mpath})"
            )
        valid: list[dict] = []
        valid_names: set[str] = set()
        expected_start = 0
        for idx, entry in enumerate(chunks):
            if not isinstance(entry, dict):
                break
            file_name = entry.get("file")
            frames = entry.get("frames")
            digest = entry.get("sha256")
            ok = (
                file_name == chunk_filename(idx)
                and entry.get("index") == idx
                and entry.get("start") == expected_start
                and isinstance(frames, int)
                and not isinstance(frames, bool)
                and frames > 0
                and entry.get("end") == expected_start + frames
                and isinstance(entry.get("size"), int)
                and not isinstance(entry.get("size"), bool)
                and isinstance(digest, str)
                and len(digest) == 64
            )
            path = checkpoint_dir / str(file_name)
            if (
                not ok
                or not path.is_file()
                or path.stat().st_size != entry["size"]
                or file_sha256(path) != digest
            ):
                break
            valid.append(dict(entry))
            valid_names.add(file_name)
            expected_start = int(entry["end"])
        changed = len(valid) != len(chunks)
        if changed:
            data["chunks"] = valid
            data["source_complete"] = False
        for legacy_key in ("state", "anchor"):
            if legacy_key in data:
                data.pop(legacy_key, None)
                changed = True
        expected_total = valid[-1]["end"] if valid else 0
        if data.get("total_frames") != expected_total:
            data["total_frames"] = expected_total
            changed = True
        if data.get("source_complete") and not valid:
            data["source_complete"] = False
            changed = True
        data.setdefault("chunks", valid)
        data.setdefault("source_complete", False)
        data.setdefault("total_frames", expected_total)
        for path in checkpoint_dir.glob("chunk_*.mkv"):
            if path.name not in valid_names:
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
        if changed:
            write_json_atomic(mpath, data)
        return data, mpath

    _clear_dir(checkpoint_dir)
    _clean_temp_files(checkpoint_dir)
    data = dict(identity)
    data.update({
        "version": 1,
        "chunks": [],
        "source_complete": False,
        "total_frames": 0,
    })
    write_json_atomic(mpath, data)
    return data, mpath
