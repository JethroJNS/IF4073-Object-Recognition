# Pilih conf dan iou YOLO RPS hanya dari validation set
# uv run python -m scripts.tune_rps_yolo

from __future__ import annotations

import argparse
import json
from pathlib import Path

from object_recognition.common.paths import DATASET, yolo_weights
from object_recognition.yolo.detector import YoloDetector
from objrec.common.dataset import list_samples, load_class_names, read_image
from objrec.common.metrics import FAIL

RPS_DATA = DATASET / "rock-paper-scissors"
WEIGHTS = yolo_weights("rps")
INFER_JSON = WEIGHTS.parent / "inference.json"
CONF_GRID = (0.001, 0.01, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6)
IOU_GRID = (0.45, 0.7)


def predict_ids(detector, samples, names: list[str]) -> tuple[list[int], list[int], list[float]]:
    y_true, y_pred, times = [], [], []
    for sample in samples:
        result = detector.predict(read_image(sample.image_path))
        y_true.append(sample.class_id)
        y_pred.append(names.index(result.label) if result.label in names else FAIL)
        times.append(result.time_ms)
    return y_true, y_pred, times


def tune(weights: Path = WEIGHTS, out: Path = INFER_JSON) -> dict:
    names = load_class_names(RPS_DATA)
    samples = list_samples(RPS_DATA, "valid")
    detector = YoloDetector(weights)
    by_params, best = {}, (-1.0, None, None)
    for iou in IOU_GRID:
        for conf in CONF_GRID:
            detector.conf, detector.iou = conf, iou
            y_true, y_pred, _ = predict_ids(detector, samples, names)
            acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
            by_params[f"conf={conf},iou={iou}"] = round(acc, 4)
            if acc > best[0]:
                best = (acc, conf, iou)
    acc, conf, iou = best
    result = {"conf": conf, "iou": iou, "imgsz": None, "max_det": None, "selected_on": "valid",
              "val_accuracy_at_params": acc, "val_accuracy_by_params": by_params}
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"TERPILIH conf={conf} iou={iou} (val acc={acc:.4f}) -> {out}")
    return result


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    tune()


if __name__ == "__main__":
    main()
