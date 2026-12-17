# Artefak classifier kartu (disimpan dengan joblib) + gating warna + pemilihan orientasi
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np


class ModelNotFoundError(FileNotFoundError):
    """Artefak model belum ada / tidak bisa dibaca."""


@dataclass
class CardArtifact:
    pipeline: object
    class_ids: np.ndarray
    names: list
    class_is_red: np.ndarray
    color_gating: bool
    config: dict
    meta: dict = field(default_factory=dict)
    ranker: object = None
    seed_ranker: object = None

    def scores(self, X: np.ndarray) -> np.ndarray:
        p = self.pipeline
        return p.decision_function(X) if hasattr(p, "decision_function") else p.predict_proba(X)


def save_artifact(art: CardArtifact, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, path, compress=3)


def load_artifact(path: Path) -> CardArtifact:
    path = Path(path)
    if not path.exists():
        raise ModelNotFoundError(
            f"Model classifier kartu belum tersedia: {path}\n"
            "Latih terlebih dahulu dengan:\n"
            "    uv run python -m scripts.train_cards_classic\n"
            "(pastikan dataset ada di data/playing-cards/), atau letakkan berkas "
            "cards_classic.joblib hasil training di models/classic/."
        )
    try:
        art = joblib.load(path)
    except Exception as e:
        raise ModelNotFoundError(
            f"Model '{path}' gagal dimuat ({type(e).__name__}: {e}).\n"
            "Latih ulang dengan: uv run python -m scripts.train_cards_classic"
        ) from e
    if not isinstance(art, CardArtifact):
        raise ModelNotFoundError(f"Berkas '{path}' bukan artefak classifier kartu yang valid.")
    return art


def gate_scores(S: np.ndarray, red_obs, class_is_red: np.ndarray, red_thr: float, black_thr: float) -> np.ndarray:
    # Batasi kandidat kelas berdasarkan warna tinta pojok (merah/hitam). S: (n_orientasi, K)
    S = S.astype(np.float64).copy()
    for i in range(S.shape[0]):
        keep = np.ones(S.shape[1], bool)
        if red_obs[i] >= red_thr:
            keep = class_is_red.copy()
        elif red_obs[i] <= black_thr:
            keep = ~class_is_red
        if keep.any():
            S[i, ~keep] = -np.inf
    return S


def pick_best(S: np.ndarray) -> tuple[int, int]:
    # Pilih (orientasi, indeks kolom) dengan skor tertinggi di semua orientasi
    o = int(np.argmax(S.max(axis=1)))
    return o, int(np.argmax(S[o]))
