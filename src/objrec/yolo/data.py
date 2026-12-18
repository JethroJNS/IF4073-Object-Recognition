# Penyiapan konfigurasi data YOLO dari dataset resmi
from __future__ import annotations

from pathlib import Path

import yaml

from objrec.common.dataset import load_class_names


def check_dataset(data_dir: Path) -> list[str]:
    # Pastikan struktur dataset benar; kembalikan nama kelas dari data.yaml
    data_dir = Path(data_dir)
    problems = []
    if not (data_dir / "data.yaml").exists():
        problems.append("data.yaml")
    for sp in ("train", "valid", "test"):
        for sub in ("images", "labels"):
            if not (data_dir / sp / sub).is_dir():
                problems.append(f"{sp}/{sub}/")
    if problems:
        raise FileNotFoundError(
            f"Dataset tidak lengkap di {data_dir}; belum ada: {', '.join(problems)}\n"
            "Salin dataset ke data/playing-cards/ (data.yaml, train/, valid/, test/) atau gunakan --data-dir."
        )
    return load_class_names(data_dir)


def write_resolved_data_yaml(data_dir: Path, out_path: Path) -> Path:
    # Tulis data.yaml dengan path absolut + split bawaan dataset (train/valid/test) + nama kelas dari data.yaml asli
    data_dir = Path(data_dir).resolve()
    names = check_dataset(data_dir)
    cfg = {
        "path": data_dir.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": {i: n for i, n in enumerate(names)},
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out_path
