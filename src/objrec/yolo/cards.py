# Inferensi YOLO untuk kartu remi (1 bounding box + 1 label dari 52 kelas per kartu)
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from objrec.common.errors import ModelNotFoundError
from objrec.common.paths import DEFAULT_CARDS_YOLO_INFER, DEFAULT_CARDS_YOLO_WEIGHTS

DEFAULT_INFER = {"conf": 0.25, "iou": 0.7, "imgsz": 640, "max_det": 10}


@dataclass
class YoloDetection:
    class_id: int
    label: str
    conf: float
    box: tuple


@dataclass
class YoloPrediction:
    class_id: int
    label: str
    conf: float
    box: tuple | None
    detections: list
    time_ms: float
    speed: dict = field(default_factory=dict)
    debug: dict | None = field(default=None, repr=False)


def load_infer_params(path: Path | None = None) -> dict:
    # Parameter inferensi (conf dipilih dengan validation set; lihat scripts.tune_cards_yolo)
    p = Path(path) if path else DEFAULT_CARDS_YOLO_INFER
    params = dict(DEFAULT_INFER)
    if p.exists():
        params.update({k: v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if k in DEFAULT_INFER})
    return params


def draw_detections(img: np.ndarray, dets: list[YoloDetection], highlight: int = 0) -> np.ndarray:
    out = img.copy()
    th = max(2, int(round(max(img.shape[:2]) / 300)))
    fs = max(0.5, max(img.shape[:2]) / 900)
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        col = (0, 200, 0) if i == highlight else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        txt = f"{d.label} {d.conf:.2f}"
        (tw, tht), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        y0 = max(0, y1 - tht - bl - 4)
        cv2.rectangle(out, (x1, y0), (x1 + tw + 6, y0 + tht + bl + 4), col, -1)
        cv2.putText(out, txt, (x1 + 3, y0 + tht + 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th, cv2.LINE_AA)
    return out


class CardRecognizerYolo:
    def __init__(self, model, names: list[str], params: dict, weights: Path, device=None):
        self.model, self.names, self.params, self.weights, self.device = model, names, params, weights, device

    @classmethod
    def load(cls, weights: str | Path | None = None, infer_json: str | Path | None = None,
             device: str | None = None) -> "CardRecognizerYolo":
        w = Path(weights) if weights else DEFAULT_CARDS_YOLO_WEIGHTS
        if not w.exists():
            raise ModelNotFoundError(
                f"Bobot YOLO kartu remi belum tersedia: {w}\n"
                "Latih terlebih dahulu dengan:\n"
                "    uv run python -m scripts.train_cards_yolo\n"
                "(dataset di data/playing-cards/), atau letakkan best.pt hasil training di models/yolo/cards/."
            )
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ModelNotFoundError("Library 'ultralytics' belum terpasang. Jalankan: uv sync") from e
        try:
            model = YOLO(str(w))
        except Exception as e:
            raise ModelNotFoundError(f"Bobot '{w}' gagal dimuat ({type(e).__name__}: {e}).") from e
        raw = model.names
        names = [raw[i] for i in sorted(raw)] if isinstance(raw, dict) else list(raw)
        return cls(model, [str(n) for n in names], load_infer_params(infer_json), w, device)

    def predict(self, img_bgr: np.ndarray, conf: float | None = None, iou: float | None = None,
                imgsz: int | None = None, return_debug: bool = False) -> YoloPrediction:
        # Hanya menerima citra. Waktu = preprocess + inferensi + postprocess (NMS), tanpa muat model
        p = self.params
        t0 = time.perf_counter()
        res = self.model.predict(
            source=img_bgr, conf=p["conf"] if conf is None else conf, iou=p["iou"] if iou is None else iou,
            imgsz=p["imgsz"] if imgsz is None else imgsz, max_det=p["max_det"], device=self.device, verbose=False)[0]
        b = res.boxes
        if b is not None and len(b):
            xyxy, cf, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
        else:
            xyxy, cf, cl = np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
        t_ms = (time.perf_counter() - t0) * 1000.0
        order = np.argsort(-cf)
        dets = [YoloDetection(int(cl[i]), self.names[int(cl[i])], float(cf[i]), tuple(float(v) for v in xyxy[i]))
                for i in order]
        top = dets[0] if dets else None
        dbg = {"annotated": draw_detections(img_bgr, dets)} if return_debug else None
        return YoloPrediction(top.class_id if top else -1, top.label if top else "-", top.conf if top else 0.0,
                              top.box if top else None, dets, t_ms, dict(getattr(res, "speed", {}) or {}), dbg)


def select_conf_on_valid(rec: CardRecognizerYolo, samples, read_image, grid=(0.001, 0.01, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6),
                         tol: float = 0.002) -> dict:
    # Pilih confidence threshold dari validation set
    lo = min(grid)
    top1 = []  # (conf top-1, benar?)
    for s in samples:
        pr = rec.predict(read_image(s.image_path), conf=lo)
        top1.append((pr.conf if pr.class_id >= 0 else -1.0, pr.class_id == s.class_id))
    table = {}
    for c in grid:
        table[c] = float(np.mean([(ok and cf >= c) for cf, ok in top1]))  # Di bawah threshold = gagal deteksi
    best = max(table.values())
    chosen = max(c for c, a in table.items() if a >= best - tol)
    return {"conf": float(chosen), "val_accuracy_by_conf": {str(k): v for k, v in table.items()},
            "val_accuracy_at_conf": table[chosen]}
