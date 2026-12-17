# Ekstraksi fitur kartu terkoreksi: HOG pojok (rank+suit, biner) + HOG seluruh kartu + statistik warna
from __future__ import annotations

from dataclasses import dataclass, fields

import cv2
import numpy as np


@dataclass
class FeatureConfig:
    corner_box: tuple = (0, 0, 64, 112)
    corner_size: tuple = (48, 88)
    whole_size: tuple = (64, 96)
    red_thr: float = 0.03
    black_thr: float = 0.008

    @classmethod
    def from_dict(cls, d: dict | None) -> "FeatureConfig":
        names = {f.name for f in fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in (d or {}).items() if k in names}
        return cls(**kw)


def hog(gray: np.ndarray, cell: int = 8, block_stride: int = 1, nbins: int = 9) -> np.ndarray:
    # HOG implementasi sendiri (NumPy + cv2.Sobel), blok 2x2 sel, normalisasi L2-Hys
    img = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180.0
    ch, cw = img.shape[0] // cell, img.shape[1] // cell
    mag, ang = mag[: ch * cell, : cw * cell], ang[: ch * cell, : cw * cell]
    pos = ang / (180.0 / nbins)
    b0 = np.floor(pos).astype(np.int64)
    w1 = (pos - b0).astype(np.float32)
    b0 %= nbins
    b1 = (b0 + 1) % nbins
    yy, xx = np.mgrid[0: ch * cell, 0: cw * cell]
    cid = ((yy // cell) * cw + (xx // cell)).ravel() * nbins
    hist = np.bincount(cid + b0.ravel(), (mag * (1 - w1)).ravel(), minlength=ch * cw * nbins)
    hist += np.bincount(cid + b1.ravel(), (mag * w1).ravel(), minlength=ch * cw * nbins)
    hist = hist.reshape(ch, cw, nbins).astype(np.float32)
    win = np.lib.stride_tricks.sliding_window_view(hist, (2, 2), axis=(0, 1)) # (ch-1, cw-1, nbins, 2, 2)
    blocks = win[::block_stride, ::block_stride].reshape(-1, nbins * 4)
    blocks = blocks / np.sqrt((blocks ** 2).sum(1, keepdims=True) + 1e-6)
    blocks = np.minimum(blocks, 0.2)
    blocks = blocks / np.sqrt((blocks ** 2).sum(1, keepdims=True) + 1e-6)
    return blocks.ravel().astype(np.float32)


def red_fraction(bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float((((h < 10) | (h > 165)) & (s > 90) & (v > 60)).mean())


def dark_fraction(bgr: np.ndarray) -> float:
    return float((cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 90).mean())


def ink_mask(gray: np.ndarray) -> np.ndarray:
    # Binarisasi Otsu (tinta=255). Tahan terhadap variasi pencahayaan
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    if float(g.std()) < 8:
        return np.zeros_like(g)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return m


def corner_region(warped: np.ndarray, fc: FeatureConfig) -> np.ndarray:
    x0, y0, x1, y1 = fc.corner_box
    return warped[y0:y1, x0:x1]


def corner_ink(warped: np.ndarray, fc: FeatureConfig) -> np.ndarray:
    gray = cv2.cvtColor(corner_region(warped, fc), cv2.COLOR_BGR2GRAY)
    return cv2.resize(ink_mask(gray), tuple(fc.corner_size), interpolation=cv2.INTER_AREA)


def extract_features(warped: np.ndarray, fc: FeatureConfig) -> np.ndarray:
    # Vektor fitur: [HOG pojok | HOG kartu | red_corner, dark_corner, red_whole, dark_whole]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    f_corner = hog(corner_ink(warped, fc), block_stride=1)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    whole = cv2.resize(clahe.apply(gray), tuple(fc.whole_size), interpolation=cv2.INTER_AREA)
    f_whole = hog(whole, block_stride=2)
    corner = corner_region(warped, fc)
    color = np.array([red_fraction(corner), dark_fraction(corner), red_fraction(warped), dark_fraction(warped)],
                     np.float32)
    return np.concatenate([f_corner, f_whole, color]).astype(np.float32)


def red_corner_value(feat: np.ndarray) -> float:
    return float(feat[-4])
