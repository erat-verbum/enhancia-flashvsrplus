"""Runtime locations and worker configuration."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_GRAIN_DIR = PROJECT_ROOT / "grain_presets" / "grav1synth"
DEFAULT_MODEL_ROOT = PROJECT_ROOT


def _env_path(name: str, default: str | os.PathLike) -> Path:
    return Path(os.getenv(name, str(default)))


def _env_float(name: str, default: str) -> float:
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: str) -> int:
    raw = os.getenv(name, default)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    input_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_INPUT_DIR", "/input")
    )
    output_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_OUTPUT_DIR", "/output")
    )
    state_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_STATE_DIR", "/state")
    )
    host: str = field(default_factory=lambda: os.getenv("WORKER_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("WORKER_PORT", "8080")))

    model_root: Path = field(
        default_factory=lambda: _env_path(
            "FLASHVSRPLUS_MODEL_ROOT", DEFAULT_MODEL_ROOT
        )
    )
    grain_dir: Path = field(
        default_factory=lambda: _env_path(
            "FLASHVSRPLUS_GRAIN_DIR", DEFAULT_GRAIN_DIR
        )
    )
    cache_dir: Path = field(
        default_factory=lambda: _env_path(
            "FLASHVSRPLUS_CACHE_DIR", PROJECT_ROOT / ".cache"
        )
    )
    device: str = field(
        default_factory=lambda: os.getenv("FLASHVSRPLUS_DEVICE", "cuda:0")
    )
    chunk_seconds: float = field(
        default_factory=lambda: _env_float("FLASHVSRPLUS_CHUNK_SECONDS", "60")
    )
    lead_in_frames: int = field(
        default_factory=lambda: _env_int("FLASHVSRPLUS_LEAD_IN_FRAMES", "128")
    )

    def __post_init__(self) -> None:
        if not math.isfinite(self.chunk_seconds) or self.chunk_seconds <= 0:
            raise ValueError(
                f"FLASHVSRPLUS_CHUNK_SECONDS must be a finite positive number, "
                f"got {self.chunk_seconds!r}"
            )
        if (
            not isinstance(self.lead_in_frames, int)
            or isinstance(self.lead_in_frames, bool)
            or self.lead_in_frames < 0
        ):
            raise ValueError(
                "FLASHVSRPLUS_LEAD_IN_FRAMES must be a non-negative integer, "
                f"got {self.lead_in_frames!r}"
            )


def checkpoint_dir_for(config: Config, job_id: str) -> Path:
    return Path(config.state_dir) / "checkpoints" / job_id


def work_dir_for(config: Config, job_id: str) -> Path:
    return Path(config.state_dir) / "work" / job_id


def ensure_runtime_dirs(config: Config) -> None:
    for path in (config.state_dir, config.output_dir, config.cache_dir):
        Path(path).mkdir(parents=True, exist_ok=True)
