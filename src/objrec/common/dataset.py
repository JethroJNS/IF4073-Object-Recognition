# Pembaca dataset format YOLO (images/, labels/, data.yaml)
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    image_path: Path
    class_id: int
    bbox: tuple[float, float, float, float] | None # (cx, cy, w, h) ternormalisasi


def load_class_names(dataset_dir: Path) -> list[str]:
    import yaml

    yml = Path(dataset_dir) / "data.yaml"
    if not yml.exists():
        raise FileNotFoundError(f"data.yaml tidak ditemukan di {dataset_dir}")
    with open(yml, "r", encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n) for n in names]


def list_samples(dataset_dir: Path, split: str) -> list[Sample]:
    # Daftar citra + label. Label hanya dipakai untuk training/evaluasi, bukan inferensi
    dataset_dir = Path(dataset_dir)
    img_dir = dataset_dir / split / "images"
    lbl_dir = dataset_dir / split / "labels"
    if not img_dir.is_dir():
        raise FileNotFoundError(
            f"Folder '{img_dir}' tidak ditemukan. Pastikan dataset diekstrak ke data/playing-cards/."
        )
    out: list[Sample] = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.exists():
            raise FileNotFoundError(f"Label YOLO tidak ditemukan: {lp}")
        line = next((l.split() for l in lp.read_text().splitlines() if l.strip()), None)
        if line is None:
            raise ValueError(f"Label kosong: {lp}")
        bbox = tuple(float(v) for v in line[1:5]) if len(line) >= 5 else None
        out.append(Sample(p, int(float(line[0])), bbox))
    if not out:
        raise FileNotFoundError(f"Tidak ada citra pada {img_dir}")
    return out


def read_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Gagal membaca citra: {path}")
    return img
