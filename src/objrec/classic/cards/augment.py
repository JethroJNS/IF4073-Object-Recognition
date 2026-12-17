# Augmentasi ringan pada kartu terkoreksi
from __future__ import annotations

import cv2
import numpy as np


def augment_card(warped: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = warped.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), rng.uniform(0.95, 1.05))
    M[:, 2] += (rng.uniform(-0.02, 0.02) * w, rng.uniform(-0.02, 0.02) * h)
    out = cv2.warpAffine(warped, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.convertScaleAbs(out, alpha=rng.uniform(0.75, 1.25), beta=rng.uniform(-25, 25))
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.4:
        out = np.clip(out + rng.normal(0, rng.uniform(2, 8), out.shape), 0, 255).astype(np.uint8)
    return out
