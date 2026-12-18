from dataclasses import dataclass, field

import numpy as np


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
