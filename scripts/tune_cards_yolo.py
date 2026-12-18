# Pilih confidence threshold YOLO kartu hanya dari validation set
# uv run python -m scripts.tune_cards_yolo

from __future__ import annotations

import argparse
import json
from pathlib import Path

from objrec.common.dataset import list_samples, read_image
from objrec.common.paths import DEFAULT_CARDS_YOLO_INFER, DEFAULT_CARDS_YOLO_WEIGHTS, resolve, DEFAULT_CARDS_DATA
from objrec.yolo.cards import CardRecognizerYolo, load_infer_params, select_conf_on_valid


def tune(data_dir, weights, infer_json, device=None) -> dict:
    rec = CardRecognizerYolo.load(weights, infer_json, device)
    samples = list_samples(Path(data_dir), "valid")
    rec.predict(read_image(samples[0].image_path))  # warm-up
    res = select_conf_on_valid(rec, samples, read_image)
    params = load_infer_params(infer_json)
    params["conf"] = res["conf"]
    Path(infer_json).write_text(json.dumps({**params, "selected_on": "valid",
                                            "val_accuracy_at_conf": res["val_accuracy_at_conf"],
                                            "val_accuracy_by_conf": res["val_accuracy_by_conf"]}, indent=2),
                                encoding="utf-8")
    print("      akurasi valid per conf: " + ", ".join(f"{k}:{v:.3f}" for k, v in res["val_accuracy_by_conf"].items()))
    print(f"      TERPILIH conf={res['conf']} (val acc={res['val_accuracy_at_conf']:.4f}) -> {infer_json}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_CARDS_DATA))
    ap.add_argument("--weights", default=str(DEFAULT_CARDS_YOLO_WEIGHTS))
    ap.add_argument("--infer-json", default=str(DEFAULT_CARDS_YOLO_INFER))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    tune(resolve(a.data_dir), resolve(a.weights), resolve(a.infer_json), a.device)


if __name__ == "__main__":
    main()
