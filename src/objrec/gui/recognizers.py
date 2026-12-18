# Registry pengenal untuk GUI: (permasalahan, metode) -> adapter
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PROBLEMS = ["Kartu Remi (52 kelas)", "Gestur Batu-Gunting-Kertas"]
METHODS = ["Klasik", "YOLO"]


@dataclass
class GuiResult:
    headline: str
    details: list = field(default_factory=list)
    panels: list = field(default_factory=list)
    time_ms: float = 0.0


class NotImplementedRecognizer(Exception):
    pass


class CardsClassicAdapter:
    def __init__(self, model_path=None):
        from objrec.classic.cards.pipeline import CardRecognizerClassic

        self.rec = CardRecognizerClassic.load(model_path)  # Bisa melempar ModelNotFoundError

    def recognize(self, img: np.ndarray) -> GuiResult:
        p = self.rec.predict(img, return_debug=True, topk=3)
        d = p.debug
        details = [f"Skor: {p.score:.3f} | margin top-1/top-2: {p.margin:.3f}",
                   "Top-3: " + ", ".join(f"{n} ({s:.2f})" for n, s in p.topk),
                   f"Orientasi dipilih: {p.orientation}°",
                   f"Segmentasi: {p.detect_method}" + ("" if p.detect_found else "  (PERINGATAN: kontur kartu tidak ditemukan, memakai seluruh citra)")]
        panels = [("Hasil segmentasi (mask)", d["mask"]), ("Deteksi kartu (kontur & sudut)", d["overlay"]),
                  ("Koreksi perspektif + area pojok", d["warped"]), ("Pojok (rank+suit) biner", d["corner"])]
        return GuiResult(f"Kartu: {p.label}", details, panels, p.time_ms)


class CardsYoloAdapter:
    def __init__(self, weights=None):
        from objrec.yolo.cards import CardRecognizerYolo

        self.rec = CardRecognizerYolo.load(weights)  # ModelNotFoundError bila bobot belum ada

    def recognize(self, img: np.ndarray) -> GuiResult:
        p = self.rec.predict(img, return_debug=True)
        prm = self.rec.params
        if p.class_id < 0:
            head = "Tidak ada kartu terdeteksi"
            details = [f"Tidak ada deteksi dengan confidence >= {prm['conf']} (kegagalan deteksi).",
                       "Coba citra dengan kartu lebih jelas/utuh."]
        else:
            head = f"Kartu: {p.label}  ({p.conf:.2f})"
            details = [f"Bounding box: " + ", ".join(f"{v:.0f}" for v in p.box),
                       f"Jumlah deteksi: {len(p.detections)}"]
            details += ["Top-3: " + ", ".join(f"{d.label} ({d.conf:.2f})" for d in p.detections[:3])]
        sp = p.speed
        if sp:
            details.append("Rincian (ms): pre {:.1f} | infer {:.1f} | post {:.1f}".format(
                sp.get("preprocess", 0), sp.get("inference", 0), sp.get("postprocess", 0)))
        details.append(f"Parameter: conf={prm['conf']} | IoU NMS={prm['iou']} | imgsz={prm['imgsz']}")
        return GuiResult(head, details, [("Hasil deteksi YOLO (bbox, label, confidence)", p.debug["annotated"])], p.time_ms)


def create_recognizer(problem: str, method: str, model_path=None):
    if problem == PROBLEMS[0] and method == "Klasik":
        return CardsClassicAdapter(model_path)
    if problem == PROBLEMS[0] and method == "YOLO":
        return CardsYoloAdapter(model_path)
    raise NotImplementedRecognizer(
        f"Kombinasi '{problem}' + '{method}' belum diimplementasikan pada repositori ini.\n"
        "Saat ini tersedia: Kartu Remi + Klasik dan Kartu Remi + YOLO."
    )
