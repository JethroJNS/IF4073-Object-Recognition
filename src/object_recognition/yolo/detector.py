from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
from ultralytics import YOLO

from object_recognition.common.types import Box, Result


class YoloDetector:
    def __init__(
        self,
        weights: Path,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int | None = None,
        max_det: int | None = None,
    ):
        self.model = YOLO(str(weights))
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det

    def predict(self, image: np.ndarray) -> Result:
        start = perf_counter()
        kwargs: dict = {"conf": self.conf, "iou": self.iou, "verbose": False}
        if self.imgsz is not None:
            kwargs["imgsz"] = self.imgsz
        if self.max_det is not None:
            kwargs["max_det"] = self.max_det
        found = self.model.predict(image, **kwargs)[0]
        boxes = [
            Box(int(x1), int(y1), int(x2), int(y2), str(self.model.names[int(cls)]), float(conf))
            for (x1, y1, x2, y2), cls, conf in zip(
                found.boxes.xyxy.tolist(), found.boxes.cls.tolist(), found.boxes.conf.tolist()
            )
        ]
        boxes.sort(key=lambda b: b.confidence or 0.0, reverse=True)
        best = boxes[0] if boxes else None
        return Result(
            best.label if best else None,
            best.confidence if best else None,
            (perf_counter() - start) * 1000,
            boxes,
        )
