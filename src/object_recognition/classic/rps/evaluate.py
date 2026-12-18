import csv
import json
from statistics import mean

import cv2
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from object_recognition.classic.rps.classifier import RpsClassifier
from object_recognition.classic.rps.train import SPLIT_DIR
from object_recognition.common.draw import draw_boxes
from object_recognition.common.imageio import read_image
from object_recognition.common.paths import RESULTS, RPS_CLASSES
from object_recognition.common.plots import save_confusion

NONE = "none"
OUT = RESULTS / "classic" / "rps"
EXAMPLES = 6


def main() -> None:
    classifier = RpsClassifier.load()
    (OUT / "errors").mkdir(parents=True, exist_ok=True)
    (OUT / "correct").mkdir(parents=True, exist_ok=True)
    rows, y_true, y_pred, times = [], [], [], []
    correct_saved = 0
    with (SPLIT_DIR / "test" / "annotations.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            image = read_image(SPLIT_DIR / "test" / "images" / row["filename"])
            result = classifier.predict(image)
            pred = result.label or NONE
            y_true.append(row["class_name"])
            y_pred.append(pred)
            times.append(result.time_ms)
            rows.append({"filename": row["filename"], "truth": row["class_name"], "pred": pred,
                         "confidence": result.confidence, "time_ms": result.time_ms})
            overlay = draw_boxes(image, result.boxes)
            if pred != row["class_name"]:
                cv2.imwrite(str(OUT / "errors" / f"{row['filename']}_{row['class_name']}_as_{pred}.jpg"), overlay)
            elif correct_saved < EXAMPLES:
                cv2.imwrite(str(OUT / "correct" / f"{row['filename']}_{row['class_name']}.jpg"), overlay)
                correct_saved += 1

    labels = [*RPS_CLASSES, NONE]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=list(RPS_CLASSES), average="macro", zero_division=0),
        "mean_time_ms": mean(times),
        "labels": labels,
        "confusion": matrix.tolist(),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (OUT / "predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_confusion(matrix, labels, OUT / "confusion.png", "Klasik RPS (test)")
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion"}, indent=2))


if __name__ == "__main__":
    main()
