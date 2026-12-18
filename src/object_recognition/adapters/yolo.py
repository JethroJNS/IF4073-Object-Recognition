from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from object_recognition.common.paths import yolo_weights
from object_recognition.domain.models import ModelUnavailableError, Problem, Result
from object_recognition.yolo.detector import YoloDetector

DEFAULT_YOLO_PARAMS = {"conf": 0.25, "iou": 0.45, "imgsz": None, "max_det": None}


def _load_yolo_params(weights_path: Path) -> dict:
    params = dict(DEFAULT_YOLO_PARAMS)
    infer_json = weights_path.parent / "inference.json"
    if infer_json.exists():
        data = json.loads(infer_json.read_text(encoding="utf-8"))
        for key in ("conf", "iou", "imgsz", "max_det"):
            if key in data:
                params[key] = data[key]
    return params


class YoloAdapter:
    """Adapter for YOLO detectors (RPS and Playing Cards)."""

    def __init__(self, problem: Problem, weights_path: Path | None = None):
        weights = weights_path or yolo_weights(problem.value)
        if not weights.exists():
            raise ModelUnavailableError(
                f"Bobot YOLO untuk '{problem.display_name}' belum ada: {weights}."
            )
        self._params = _load_yolo_params(weights)
        self._detector = YoloDetector(
            weights=weights,
            conf=self._params["conf"],
            iou=self._params["iou"],
            imgsz=self._params["imgsz"],
            max_det=self._params["max_det"],
        )

    def predict(self, image: np.ndarray) -> Result:
        res = self._detector.predict(image)
        details: list[str] = []
        if res.boxes:
            details.append(f"Jumlah deteksi: {len(res.boxes)}")
            top3 = ", ".join(
                f"{b.label} ({b.confidence:.2f})" for b in res.boxes[:3] if b.confidence is not None
            )
            if top3:
                details.append(f"Top-3: {top3}")
        else:
            details.append(f"Tidak ada objek terdeteksi (conf >= {self._params['conf']}).")
        param_str = f"Parameter: conf={self._params['conf']} | iou={self._params['iou']}"
        if self._params["imgsz"] is not None:
            param_str += f" | imgsz={self._params['imgsz']}"
        details.append(param_str)

        return Result(
            label=res.label,
            confidence=res.confidence,
            time_ms=res.time_ms,
            boxes=res.boxes,
            intermediates=res.intermediates,
            details=details,
        )
