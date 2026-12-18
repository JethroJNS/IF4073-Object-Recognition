# Registry pengenal untuk GUI Tkinter: (permasalahan, metode) -> adapter
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from objrec.common.errors import ModelNotFoundError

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

        self.rec = CardRecognizerClassic.load(model_path)

    def recognize(self, img: np.ndarray) -> GuiResult:
        p = self.rec.predict(img, return_debug=True, topk=3)
        d = p.debug
        details = [
            f"Skor: {p.score:.3f} | margin top-1/top-2: {p.margin:.3f}",
            "Top-3: " + ", ".join(f"{n} ({s:.2f})" for n, s in p.topk),
            f"Orientasi dipilih: {p.orientation}°",
            f"Segmentasi: {p.detect_method}"
            + ("" if p.detect_found else "  (PERINGATAN: kontur kartu tidak ditemukan, memakai seluruh citra)"),
        ]
        panels = [
            ("Hasil segmentasi (mask)", d["mask"]),
            ("Deteksi kartu (kontur & sudut)", d["overlay"]),
            ("Koreksi perspektif + area pojok", d["warped"]),
            ("Pojok (rank+suit) biner", d["corner"]),
        ]
        return GuiResult(f"Kartu: {p.label}", details, panels, p.time_ms)


class CardsYoloAdapter:
    def __init__(self, weights=None):
        from objrec.yolo.cards import CardRecognizerYolo

        self.rec = CardRecognizerYolo.load(weights)

    def recognize(self, img: np.ndarray) -> GuiResult:
        p = self.rec.predict(img, return_debug=True)
        prm = self.rec.params
        if p.class_id < 0:
            head = "Tidak ada kartu terdeteksi"
            details = [
                f"Tidak ada deteksi dengan confidence >= {prm['conf']} (kegagalan deteksi).",
                "Coba citra dengan kartu lebih jelas/utuh.",
            ]
        else:
            head = f"Kartu: {p.label}  ({p.conf:.2f})"
            details = [
                "Bounding box: " + ", ".join(f"{v:.0f}" for v in p.box),
                f"Jumlah deteksi: {len(p.detections)}",
                "Top-3: " + ", ".join(f"{d.label} ({d.conf:.2f})" for d in p.detections[:3]),
            ]
        sp = p.speed
        if sp:
            details.append(
                "Rincian (ms): pre {:.1f} | infer {:.1f} | post {:.1f}".format(
                    sp.get("preprocess", 0), sp.get("inference", 0), sp.get("postprocess", 0)
                )
            )
        details.append(f"Parameter: conf={prm['conf']} | IoU NMS={prm['iou']} | imgsz={prm['imgsz']}")
        return GuiResult(head, details, [("Hasil deteksi YOLO (bbox, label, confidence)", p.debug["annotated"])], p.time_ms)


class UnifiedServiceAdapter:
    """Bridges object_recognition's clean Recognizer port into the Tkinter GUI."""

    def __init__(self, problem_key: str, method_key: str):
        from object_recognition.application import RecognitionService
        from object_recognition.domain import Method, ModelUnavailableError, Problem

        try:
            self._recognizer = RecognitionService().get_recognizer(Problem(problem_key), Method(method_key))
        except ModelUnavailableError as exc:
            raise ModelNotFoundError(str(exc)) from exc

    def recognize(self, img: np.ndarray) -> GuiResult:
        from object_recognition.common.draw import draw_boxes

        res = self._recognizer.predict(img)
        if res.label is None:
            headline = "Tidak ada objek terdeteksi"
        elif res.confidence is not None:
            headline = f"Gestur: {res.label} ({res.confidence:.2f})"
        else:
            headline = f"Gestur: {res.label}"

        panels: list[tuple[str, np.ndarray]] = [("Hasil deteksi", draw_boxes(img, res.boxes))]
        for name, stage_img in res.intermediates.items():
            bgr = cv2.cvtColor(stage_img, cv2.COLOR_GRAY2BGR) if stage_img.ndim == 2 else stage_img
            panels.append((name, bgr))
        return GuiResult(headline, list(res.details), panels[:4], res.time_ms)


def create_recognizer(problem: str, method: str, model_path=None):
    if problem == PROBLEMS[0] and method == "Klasik":
        return CardsClassicAdapter(model_path)
    if problem == PROBLEMS[0] and method == "YOLO":
        return CardsYoloAdapter(model_path)
    if problem == PROBLEMS[1] and method == "Klasik":
        return UnifiedServiceAdapter("rps", "classic")
    if problem == PROBLEMS[1] and method == "YOLO":
        return UnifiedServiceAdapter("rps", "yolo")
    raise NotImplementedRecognizer(f"Kombinasi '{problem}' + '{method}' tidak dikenali.")
