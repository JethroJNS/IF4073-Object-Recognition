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


def create_recognizer(problem: str, method: str, model_path=None):
    if problem == PROBLEMS[0] and method == "Klasik":
        return CardsClassicAdapter(model_path)
    raise NotImplementedRecognizer(
        f"Kombinasi '{problem}' + '{method}' belum diimplementasikan pada repositori ini.\n"
        "Saat ini hanya tersedia: Kartu Remi + Klasik."
    )
