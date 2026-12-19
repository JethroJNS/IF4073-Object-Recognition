# Evaluasi YOLO RPS pada test set: accuracy, macro-F1, confusion matrix, waktu, mAP50 / mAP50-95
# uv run python -m scripts.evaluate_rps_yolo

from __future__ import annotations

import argparse
import csv
import json

import cv2
import numpy as np
from ultralytics import YOLO

from object_recognition.common.draw import draw_boxes
from object_recognition.yolo.detector import YoloDetector
from object_recognition.yolo.train import write_data_yaml
from objrec.common.dataset import list_samples, load_class_names, read_image
from objrec.common.metrics import FAIL, classification_metrics, confusion_with_fail, plot_confusion
from objrec.common.paths import resolve
from scripts.tune_rps_yolo import INFER_JSON, RPS_DATA, WEIGHTS

N_SAMPLES = 12


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--out", default="results/yolo_rps")
    ap.add_argument("--samples-out", default="results/samples/yolo_rps")
    ap.add_argument("--skip-map", action="store_true")
    args = ap.parse_args()
    out, samples_out = resolve(args.out), resolve(args.samples_out)

    params = json.loads(INFER_JSON.read_text(encoding="utf-8"))
    detector = YoloDetector(WEIGHTS, conf=params["conf"], iou=params["iou"])
    names = load_class_names(RPS_DATA)
    samples = list_samples(RPS_DATA, args.split)
    detector.predict(read_image(samples[0].image_path))

    y_true, y_pred, times, rows = [], [], [], []
    kept = {"benar": 0, "salah_klasifikasi": 0, "gagal_deteksi": 0}
    for sample in samples:
        image = read_image(sample.image_path)
        result = detector.predict(image)
        pred = names.index(result.label) if result.label in names else FAIL
        y_true.append(sample.class_id)
        y_pred.append(pred)
        times.append(result.time_ms)
        rows.append([sample.image_path.name, names[sample.class_id], result.label or "FAIL",
                     int(pred == sample.class_id), result.confidence or "", len(result.boxes), f"{result.time_ms:.2f}"])
        kind = "gagal_deteksi" if pred == FAIL else ("benar" if pred == sample.class_id else "salah_klasifikasi")
        if kept[kind] < N_SAMPLES:
            folder = samples_out / kind
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{sample.image_path.stem}_gt-{names[sample.class_id]}_pred-{result.label}.jpg"),
                        draw_boxes(image, result.boxes))
            kept[kind] += 1

    metrics = classification_metrics(y_true, y_pred, len(names), names)
    matrix = confusion_with_fail(y_true, y_pred, len(names))
    t = np.array(times)
    metrics.update(
        split=args.split,
        inference_params=params,
        time_ms={"mean": float(t.mean()), "median": float(np.median(t)), "p95": float(np.percentile(t, 95)),
                 "note": "preprocess + inferensi + postprocess (NMS), tanpa baca berkas & muat model"},
        confusion={"labels": names + ["FAIL"], "matrix": matrix.tolist()},
    )

    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_map:
        val = YOLO(str(WEIGHTS)).val(
            data=str(write_data_yaml("rps")), split="test" if args.split == "test" else "val", imgsz=640,
            batch=16, conf=0.001, iou=0.7, max_det=300, plots=False, project=str(out), name="ultralytics_val",
            exist_ok=True, verbose=False,
        )
        metrics["mAP50"] = float(val.box.map50)
        metrics["mAP50-95"] = float(val.box.map)
        metrics["map_note"] = "prosedur evaluasi object detection standar Ultralytics; semua deteksi pasca-NMS, tanpa batas 1/citra"

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "gt", "pred", "correct", "confidence", "n_detections", "time_ms"])
        writer.writerows(rows)
    plot_confusion(matrix, names, out / "confusion_matrix.png",
                   f"RPS - YOLO ({args.split}, acc={metrics['accuracy']:.3f}, F1={metrics['macro_f1']:.3f})")

    print(f"Accuracy   : {metrics['accuracy']:.4f} ({sum(a == b for a, b in zip(y_true, y_pred))}/{len(y_true)})")
    print(f"Macro F1   : {metrics['macro_f1']:.4f}")
    print(f"Waktu/citra: mean {t.mean():.1f} ms | median {np.median(t):.1f} ms | p95 {np.percentile(t, 95):.1f} ms")
    if "mAP50" in metrics:
        print(f"mAP50 = {metrics['mAP50']:.4f} | mAP50-95 = {metrics['mAP50-95']:.4f}")
    print(f"Hasil: {out}")


if __name__ == "__main__":
    main()
