from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Problem(str, Enum):
    RPS = "rps"
    CARDS = "cards"

    @property
    def display_name(self) -> str:
        return {
            Problem.RPS: "Gunting-Batu-Kertas",
            Problem.CARDS: "Kartu Remi (52 kelas)",
        }[self]


class Method(str, Enum):
    CLASSIC = "classic"
    YOLO = "yolo"

    @property
    def display_name(self) -> str:
        return {
            Method.CLASSIC: "Klasik",
            Method.YOLO: "YOLO",
        }[self]


class ModelUnavailableError(RuntimeError):
    """Raised when a required model artifact or weight file is missing or unreadable."""


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float | None


@dataclass
class Result:
    label: str | None
    confidence: float | None
    time_ms: float
    boxes: list[Box] = field(default_factory=list)
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)
    details: list[str] = field(default_factory=list)
