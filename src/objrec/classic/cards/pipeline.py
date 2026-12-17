# Pipeline inferensi kartu remi metode klasik: citra BGR -> label 52 kelas
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from objrec.common.paths import DEFAULT_CARDS_MODEL
from .classifier import CardArtifact, gate_scores, load_artifact, pick_best
from .detector import DetectorConfig, detect_card
from .features import FeatureConfig, corner_ink, extract_features, red_corner_value


@dataclass
class CardPrediction:
    class_id: int
    label: str
    score: float
    margin: float
    topk: list
    orientation: int
    detect_method: str
    detect_found: bool
    time_ms: float
    quad: np.ndarray | None = None
    debug: dict | None = field(default=None, repr=False)


class CardRecognizerClassic:
    def __init__(self, artifact: CardArtifact):
        self.art = artifact
        cfg = artifact.config
        self.card_size = tuple(cfg.get("card_size", (200, 300)))
        self.det_cfg = DetectorConfig.from_dict(cfg.get("detector"), self.card_size)
        self.fc = FeatureConfig.from_dict(cfg.get("features"))

    @classmethod
    def load(cls, path: str | Path | None = None) -> "CardRecognizerClassic":
        return cls(load_artifact(Path(path) if path else DEFAULT_CARDS_MODEL))

    def predict(self, img_bgr: np.ndarray, return_debug: bool = False, topk: int = 3) -> CardPrediction:
        # Hanya menerima citra. Waktu mencakup deteksi + fitur + klasifikasi (tanpa baca berkas/muat model)
        t0 = time.perf_counter()
        det = detect_card(img_bgr, self.det_cfg, self.art.ranker, getattr(self.art, 'seed_ranker', None))
        warps = [det.warped, cv2.rotate(det.warped, cv2.ROTATE_180)]
        X = np.stack([extract_features(w, self.fc) for w in warps])
        S = self.art.scores(X)
        if self.art.color_gating:
            S = gate_scores(S, [red_corner_value(x) for x in X], self.art.class_is_red,
                            self.fc.red_thr, self.fc.black_thr)
        o, k = pick_best(S)
        s = S[o]
        order = np.argsort(-s)
        cid = int(self.art.class_ids[k])
        margin = float(np.nan_to_num(s[order[0]] - s[order[1]], nan=0.0, posinf=0.0, neginf=0.0))
        top = [(self.art.names[int(self.art.class_ids[j])], float(s[j])) for j in order[:topk] if np.isfinite(s[j])]
        t_ms = (time.perf_counter() - t0) * 1000.0
        dbg = self._debug(img_bgr, det, warps[o]) if return_debug else None
        return CardPrediction(cid, self.art.names[cid], float(s[k]), margin, top, 180 if o else 0,
                              det.method, det.found, t_ms, det.quad, dbg)

    def _debug(self, img, det, warped) -> dict:
        overlay = img.copy()
        th = max(2, int(round(max(img.shape[:2]) / 250)))
        cv2.polylines(overlay, [det.quad.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), th)
        for i, p in enumerate(det.quad):
            cv2.circle(overlay, tuple(int(v) for v in p), th * 3, (0, 0, 255) if i == 0 else (255, 0, 0), -1)
        mask = det.mask if det.mask is not None else np.zeros(img.shape[:2], np.uint8)
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        w = warped.copy()
        x0, y0, x1, y1 = self.fc.corner_box
        cv2.rectangle(w, (x0, y0), (x1 - 1, y1 - 1), (0, 200, 255), 2)
        corner = cv2.cvtColor(corner_ink(warped, self.fc), cv2.COLOR_GRAY2BGR)
        return {"overlay": overlay, "mask": mask, "warped": w, "corner": corner}
