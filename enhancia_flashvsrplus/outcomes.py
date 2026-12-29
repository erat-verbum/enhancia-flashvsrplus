"""Lightweight conversion outcome shared by worker and engine modules."""
from __future__ import annotations

from enum import Enum


class RunOutcome(str, Enum):
    COMPLETED = "completed"
    STOPPED = "stopped"
