# Panel visual untuk contoh hasil (benar / salah) pada laporan
from __future__ import annotations

import cv2
import numpy as np


def _fit_h(img: np.ndarray, h: int) -> np.ndarray:
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def compose_sample(pred, gt_name: str | None, h: int = 300) -> np.ndarray:
    d = pred.debug
    tiles = [_fit_h(d["overlay"], h), _fit_h(d["mask"], h), _fit_h(d["warped"], h), _fit_h(d["corner"], h)]
    row = np.hstack(tiles)
    ok = gt_name is None or gt_name == pred.label
    head = np.full((44, row.shape[1], 3), (60, 140, 60) if ok else (50, 50, 170), np.uint8)
    txt = f"Prediksi: {pred.label}" + (f" | GT: {gt_name}" if gt_name else "") + f" | {pred.time_ms:.1f} ms"
    cv2.putText(head, txt, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([head, row])
