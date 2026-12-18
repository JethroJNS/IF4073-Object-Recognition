from __future__ import annotations

from pathlib import Path

import numpy as np

from object_recognition.domain.models import Box, ModelUnavailableError, Result


class CardsClassicAdapter:
    """Adapter bridging objrec's classical playing-card pipeline into the unified Recognizer port."""

    def __init__(self, model_path: Path | None = None):
        from objrec.classic.cards.classifier import ModelNotFoundError as CardsModelNotFoundError
        from objrec.classic.cards.pipeline import CardRecognizerClassic
        from objrec.common.errors import ModelNotFoundError

        try:
            self._recognizer = CardRecognizerClassic.load(model_path)
        except (CardsModelNotFoundError, ModelNotFoundError, FileNotFoundError) as exc:
            raise ModelUnavailableError(str(exc)) from exc

    def predict(self, image: np.ndarray) -> Result:
        pred = self._recognizer.predict(image, return_debug=True, topk=3)
        boxes: list[Box] = []
        if pred.quad is not None and len(pred.quad) >= 4:
            xs = pred.quad[:, 0]
            ys = pred.quad[:, 1]
            boxes.append(
                Box(
                    x1=int(np.min(xs)),
                    y1=int(np.min(ys)),
                    x2=int(np.max(xs)),
                    y2=int(np.max(ys)),
                    label=pred.label,
                    confidence=None,
                )
            )

        intermediates: dict[str, np.ndarray] = {}
        if pred.debug:
            intermediates = {
                "Mask segmentasi": pred.debug["mask"],
                "Kontur & sudut": pred.debug["overlay"],
                "Koreksi perspektif": pred.debug["warped"],
                "Pojok biner": pred.debug["corner"],
            }

        details = [
            f"Skor: {pred.score:.3f} | Margin top-1/top-2: {pred.margin:.3f}",
            "Top-3: " + ", ".join(f"{name} ({score:.2f})" for name, score in pred.topk),
            f"Orientasi: {pred.orientation}° | Segmentasi: {pred.detect_method}"
            + ("" if pred.detect_found else " (fallback seluruh citra)"),
        ]

        return Result(
            label=pred.label,
            confidence=None,
            time_ms=pred.time_ms,
            boxes=boxes,
            intermediates=intermediates,
            details=details,
        )
