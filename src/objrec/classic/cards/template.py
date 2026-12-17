# Template matching eksplisit untuk rank dan suit
from __future__ import annotations

import re

import cv2
import numpy as np

from .features import FeatureConfig, corner_region, ink_mask, red_fraction

RANK_SIZE, SUIT_SIZE = (32, 48), (32, 32) # (lebar, tinggi)
_RANKS = {"ace": "A", "a": "A", "jack": "J", "j": "J", "queen": "Q", "q": "Q", "king": "K", "k": "K",
          "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
          "eight": "8", "nine": "9", "ten": "10", "t": "10", **{str(i): str(i) for i in range(2, 11)}}
_SUITS = {"c": "C", "clubs": "C", "d": "D", "diamonds": "D", "h": "H", "hearts": "H", "s": "S", "spades": "S"}


def parse_name(name: str) -> tuple[str, str]:
    # '10C', 'Ah', 'ace of spades', 'king_hearts' -> (rank, suit)
    t = re.sub(r"[\s_\-]|of", "", name.lower())
    for key in sorted(_SUITS, key=len, reverse=True):
        if t.endswith(key) and t[: -len(key)] in _RANKS:
            return _RANKS[t[: -len(key)]], _SUITS[key]
    raise ValueError(f"Nama kelas tidak dikenali: {name!r}; sesuaikan parse_name().")


def _fit(mask: np.ndarray, size) -> np.ndarray:
    pts = cv2.findNonZero(mask)
    if pts is None:
        return np.zeros((size[1], size[0]), np.float32)
    x, y, w, h = cv2.boundingRect(pts)
    return cv2.resize(mask[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA).astype(np.float32)


def split_symbols(warped: np.ndarray, fc: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    # Potong pojok menjadi simbol rank (atas) dan suit (bawah)
    region = corner_region(warped, fc)
    m = (ink_mask(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)) > 127).astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    H, W = m.shape
    for i in range(1, n): # Buang noise dan garis tepi yang menempel pada batas potongan
        x, y, w, h, a = st[i]
        if a < 12 or ((x == 0 or y == 0) and (w > 0.8 * W or h > 0.8 * H)):
            m[lab == i] = 0
    rows = np.flatnonzero(m.any(axis=1))
    cut = int(0.55 * H)
    if len(rows) > 1: # Celah horizontal terbesar di bagian tengah memisahkan rank dan suit
        gaps = [(b - a, (a + b) // 2 + 1) for a, b in zip(rows[:-1], rows[1:])
                if b - a > 1 and 0.25 * H < (a + b) / 2 < 0.75 * H]
        if gaps:
            cut = int(max(gaps)[1])
    top, bottom = m[:cut], m[cut:].copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(bottom)
    if n > 2: # Hanya komponen terbesar = lambang suit kecil (bukan pip di bawahnya)
        first = min((i for i in range(1, n) if st[i, 4] >= 0.4 * st[1:, 4].max()), key=lambda i: st[i, 1])
        bottom = (lab == first).astype(np.uint8) * 255
    return _fit(top, RANK_SIZE), _fit(bottom, SUIT_SIZE)


def _ncc(img: np.ndarray, tpl: np.ndarray) -> float:
    # Korelasi ternormalisasi dengan toleransi geser 2 piksel
    if img.std() < 1e-3:
        return -1.0
    return float(cv2.matchTemplate(np.pad(img, 2).astype(np.float32), tpl, cv2.TM_CCOEFF_NORMED).max())


class TemplateClassifier:
    def __init__(self, names: list[str], fc: FeatureConfig):
        self.names, self.fc = names, fc
        self.parsed = [parse_name(n) for n in names]
        self.ranks: dict[str, np.ndarray] = {}
        self.suits: dict[str, np.ndarray] = {}

    def fit(self, warps, class_ids) -> "TemplateClassifier":
        acc_r, acc_s = {}, {}
        for w, c in zip(warps, class_ids):
            rank, suit = self.parsed[int(c)]
            for img in (w, cv2.rotate(w, cv2.ROTATE_180)):
                r, s = split_symbols(img, self.fc)
                acc_r.setdefault(rank, []).append(r)
                acc_s.setdefault(suit, []).append(s)
        self.ranks = {k: np.mean(v, axis=0).astype(np.float32) for k, v in acc_r.items()}
        self.suits = {k: np.mean(v, axis=0).astype(np.float32) for k, v in acc_s.items()}
        return self

    def predict(self, warped: np.ndarray) -> tuple[int, float]:
        # Kembalikan (class_id, skor) terbaik dari orientasi 0 dan 180 derajat
        best = (-1, -np.inf)
        for img in (warped, cv2.rotate(warped, cv2.ROTATE_180)):
            r, s = split_symbols(img, self.fc)
            red = red_fraction(corner_region(img, self.fc))
            sr = {k: _ncc(r, t) for k, t in self.ranks.items()}
            ss = {k: _ncc(s, t) for k, t in self.suits.items()}
            if red >= self.fc.red_thr:
                ss = {k: v for k, v in ss.items() if k in "HD"} or ss
            elif red <= self.fc.black_thr:
                ss = {k: v for k, v in ss.items() if k in "SC"} or ss
            for c, (rank, suit) in enumerate(self.parsed):
                if rank in sr and suit in ss and sr[rank] + ss[suit] > best[1]:
                    best = (c, sr[rank] + ss[suit])
        return best
