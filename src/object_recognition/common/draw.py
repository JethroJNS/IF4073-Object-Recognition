from collections.abc import Sequence

import cv2
import numpy as np

from object_recognition.common.types import Box

COLOR = (0, 200, 0)
TEXT_COLOR = (0, 0, 0)


def draw_boxes(image: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
    out = image.copy()
    thickness = max(2, int(round(max(image.shape[:2]) / 320)))
    font_scale = max(0.6, max(image.shape[:2]) / 900)
    for box in boxes:
        cv2.rectangle(out, (box.x1, box.y1), (box.x2, box.y2), COLOR, thickness)
        text = box.label if box.confidence is None else f"{box.label} {box.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        y_top = max(0, box.y1 - th - baseline - 6)
        cv2.rectangle(out, (box.x1, y_top), (box.x1 + tw + 8, y_top + th + baseline + 6), COLOR, -1)
        cv2.putText(
            out,
            text,
            (box.x1 + 4, y_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            TEXT_COLOR,
            thickness,
            cv2.LINE_AA,
        )
    return out
