from dataclasses import dataclass

import cv2
import numpy as np

WORK_HEIGHT = 240
CROP_SIZE = 128
MIN_AREA_RATIO = 0.02
MAX_AREA_RATIO = 0.5
YCRCB_LOWER = np.array((0, 133, 77), np.uint8)
YCRCB_UPPER = np.array((255, 160, 127), np.uint8)
HOG = cv2.HOGDescriptor((CROP_SIZE, CROP_SIZE), (32, 32), (16, 16), (16, 16), 9)
FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
FACE_MARGIN = 1.4


@dataclass(frozen=True)
class Hand:
    scale: float
    mask: np.ndarray
    box: tuple[int, int, int, int]
    crop: np.ndarray


def segment(image: np.ndarray) -> Hand | None:
    scale = WORK_HEIGHT / image.shape[0]
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb), YCRCB_LOWER, YCRCB_UPPER)
    for x, y, w, h in FACE.detectMultiScale(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 1.1, 5):
        cx, cy = x + w / 2, y + h / 2
        half_w, half_h = w * FACE_MARGIN / 2, h * FACE_MARGIN / 2
        cv2.ellipse(mask, (int(cx), int(cy)), (int(half_w), int(half_h)), 0, 0, 360, 0, cv2.FILLED)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    areas = [cv2.contourArea(c) for c in contours]
    candidates = [c for c, a in zip(contours, areas) if MIN_AREA_RATIO * mask.size <= a <= MAX_AREA_RATIO * mask.size]
    if not candidates:
        return None
    largest = max(candidates, key=cv2.contourArea)
    hand = np.zeros_like(mask)
    cv2.drawContours(hand, [largest], -1, 255, cv2.FILLED)
    box = cv2.boundingRect(largest)
    return Hand(scale, hand, box, _normalize(hand, box))


def _normalize(mask: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    scale = CROP_SIZE / (max(w, h) * 1.2)
    cx, cy = x + w / 2, y + h / 2
    matrix = np.float32([[scale, 0, CROP_SIZE / 2 - scale * cx], [0, scale, CROP_SIZE / 2 - scale * cy]])
    return cv2.warpAffine(mask, matrix, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR)


def features(crop: np.ndarray) -> np.ndarray:
    return HOG.compute(crop).ravel()
