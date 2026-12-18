from pathlib import Path
from time import perf_counter

import numpy as np
from ultralytics import YOLO

from object_recognition.common.types import Box, Result


class YoloDetector:
    def __init__(self, weights: Path, conf: float = 0.25, iou: float = 0.45):
        self.model = YOLO(str(weights))
        self.conf = conf
        self.iou = iou

    def predict(self, image: np.ndarray) -> Result:
        start = perf_counter()
        found = self.model.predict(image, conf=self.conf, iou=self.iou, verbose=False)[0]
        boxes = [
            Box(int(x1), int(y1), int(x2), int(y2), self.model.names[int(cls)], float(conf))
            for (x1, y1, x2, y2), cls, conf in zip(
                found.boxes.xyxy.tolist(), found.boxes.cls.tolist(), found.boxes.conf.tolist()
            )
        ]
        best = max(boxes, key=lambda box: box.confidence, default=None)
        return Result(
            best.label if best else None,
            best.confidence if best else None,
            (perf_counter() - start) * 1000,
            boxes,
        )
