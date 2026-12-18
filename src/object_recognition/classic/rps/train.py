import csv

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from object_recognition.classic.rps.classifier import RpsClassifier
from object_recognition.classic.rps.pipeline import features, segment
from object_recognition.common.imageio import read_image
from object_recognition.common.paths import DATASET

SPLIT_DIR = DATASET / "rock-paper-scissors"
C_GRID = (0.1, 1, 10, 100)
SEED = 4073


def load(split: str) -> tuple[np.ndarray, np.ndarray]:
    features_list, labels, skipped = [], [], 0
    with (SPLIT_DIR / split / "annotations.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            hand = segment(read_image(SPLIT_DIR / split / "images" / row["filename"]))
            if hand is None:
                skipped += 1
                continue
            features_list.append(features(hand.crop))
            labels.append(row["class_name"])
    print(f"{split}: {len(labels)} citra dipakai, {skipped} dilewati")
    return np.array(features_list), np.array(labels)


def make_model(c: float):
    return make_pipeline(StandardScaler(), SVC(C=c, kernel="rbf", gamma="scale", probability=True, random_state=SEED))


def pipeline_accuracy(model, split: str) -> float:
    classifier = RpsClassifier(model)
    hits = total = 0
    with (SPLIT_DIR / split / "annotations.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            result = classifier.predict(read_image(SPLIT_DIR / split / "images" / row["filename"]))
            hits += result.label == row["class_name"]
            total += 1
    return hits / total


def main() -> None:
    x_train, y_train = load("train")
    best_acc, best_c, best_model = -1.0, None, None
    for c in C_GRID:
        model = make_model(c).fit(x_train, y_train)
        acc = pipeline_accuracy(model, "valid")
        print(f"C={c} valid_acc={acc:.4f}")
        if acc > best_acc:
            best_acc, best_c, best_model = acc, c, model
    RpsClassifier(best_model).save()
    print(f"Model dipilih: C={best_c}, valid_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()
