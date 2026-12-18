import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from object_recognition.common.paths import DATASET, RESULTS, yolo_weights

DATASETS = {"rps": "rock-paper-scissors", "cards": "playing-cards"}
SEED = 4073


def write_data_yaml(problem: str) -> Path:
    root = DATASET / DATASETS[problem]
    config = yaml.safe_load((root / "data.yaml").read_text())
    config["path"] = str(root)
    out = RESULTS / "yolo" / problem / "data.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(config, sort_keys=False))
    return out


def train(problem: str, epochs: int, imgsz: int = 640, batch: int = 16) -> Path:
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(write_data_yaml(problem)),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=SEED,
        project=str(RESULTS / "yolo"),
        name=problem,
        exist_ok=True,
    )
    weights = yolo_weights(problem)
    weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model.trainer.best, weights)
    return weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("problem", choices=DATASETS)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    print(train(args.problem, args.epochs))


if __name__ == "__main__":
    main()
