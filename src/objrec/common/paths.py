# Lokasi standar di dalam repositori
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    env = os.environ.get("OBJREC_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[3]


ROOT = repo_root()
DEFAULT_CARDS_DATA = ROOT / "data" / "playing-cards"
DEFAULT_CARDS_MODEL = ROOT / "models" / "classic" / "cards_classic.joblib"
DEFAULT_CARDS_CONFIG = ROOT / "configs" / "cards_classic.yaml"
DEFAULT_CARDS_RESULTS = ROOT / "results" / "classic_cards"
DEFAULT_CARDS_SAMPLES = ROOT / "results" / "samples" / "classic_cards"


def resolve(p: str | os.PathLike) -> Path:
    # Path relatif dianggap relatif terhadap root repositori
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_yaml(path: str | os.PathLike) -> dict:
    import yaml

    with open(resolve(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

# YOLO kartu remi
DEFAULT_CARDS_YOLO_CONFIG = ROOT / "configs" / "cards_yolo.yaml"
DEFAULT_CARDS_YOLO_DIR = ROOT / "models" / "yolo" / "cards"
DEFAULT_CARDS_YOLO_WEIGHTS = DEFAULT_CARDS_YOLO_DIR / "best.pt"
DEFAULT_CARDS_YOLO_INFER = DEFAULT_CARDS_YOLO_DIR / "inference.json"
DEFAULT_YOLO_CARDS_RESULTS = ROOT / "results" / "yolo_cards"
DEFAULT_YOLO_CARDS_SAMPLES = ROOT / "results" / "samples" / "yolo_cards"
