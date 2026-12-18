from __future__ import annotations

from pathlib import Path

import numpy as np

from object_recognition.classic.rps.classifier import RpsClassifier
from object_recognition.common.paths import RPS_MODEL
from object_recognition.domain.models import ModelUnavailableError, Result


class RpsClassicAdapter:
    """Adapter for classical RPS (skin segmentation + HOG + SVM)."""

    def __init__(self, model_path: Path = RPS_MODEL):
        if not model_path.exists():
            raise ModelUnavailableError(
                f"Model klasik RPS belum ada: {model_path}. "
                "Latih dengan: uv run python -m object_recognition.classic.rps.train"
            )
        self._classifier = RpsClassifier.load(model_path)

    def predict(self, image: np.ndarray) -> Result:
        res = self._classifier.predict(image)
        intermediates = {}
        if "mask" in res.intermediates:
            intermediates["Mask kulit"] = res.intermediates["mask"]
        if "crop" in res.intermediates:
            intermediates["Crop tangan"] = res.intermediates["crop"]
        details = ["Metode: Segmentasi kulit (YCrCb/HSV) + HOG + SVM"]
        if res.label is None:
            details.append("Kontur tangan tidak terdeteksi pada citra.")
        return Result(
            label=res.label,
            confidence=res.confidence,
            time_ms=res.time_ms,
            boxes=res.boxes,
            intermediates=intermediates,
            details=details,
        )
