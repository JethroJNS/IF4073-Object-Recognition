from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from .models import Result


@runtime_checkable
class Recognizer(Protocol):
    """Port for any image recognizer (classic or deep learning)."""

    def predict(self, image: np.ndarray) -> Result: ...
