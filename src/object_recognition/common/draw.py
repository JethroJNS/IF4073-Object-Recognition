from collections.abc import Sequence

import cv2
import numpy as np

from object_recognition.common.types import Box

COLOR = (0, 200, 0)


def draw_boxes(image: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
    out = image.copy()
    for box in boxes:
        cv2.rectangle(out, (box.x1, box.y1), (box.x2, box.y2), COLOR, 2)
        text = box.label if box.confidence is None else f"{box.label} {box.confidence:.2f}"
        cv2.putText(out, text, (box.x1, max(box.y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR, 2)
    return out
