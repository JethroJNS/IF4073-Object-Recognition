# Evaluasi YOLO kartu remi pada test set: accuracy, macro-F1, confusion matrix (52 kelas), waktu, mAP50 / mAP50-95
# uv run python -m scripts.evaluate_cards_yolo

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from objrec.classic.cards.detector import bbox_iou
from objrec.common.dataset import list_samples, load_class_names, read_image
from objrec.common.errors import ModelNotFoundError
from objrec.common.metrics import FAIL, classification_metrics, confusion_with_fail, plot_confusion
from objrec.common.paths import (DEFAULT_CARDS_DATA, DEFAULT_CARDS_YOLO_INFER, DEFAULT_CARDS_YOLO_WEIGHTS,
                                 DEFAULT_YOLO_CARDS_RESULTS, DEFAULT_YOLO_CARDS_SAMPLES, resolve)
from objrec.yolo.cards import CardRecognizerYolo, draw_detections
from objrec.yolo.data import write_resolved_data_yaml


def run_map(rec: CardRecognizerYolo, data_dir: Path, split: str, out: Path, device) -> dict:
    # mAP50 & mAP50-95 dengan prosedur val standar Ultralytics
    yml = write_resolved_data_yaml(data_dir, out / "data_resolved.yaml")
    m = rec.model.val(data=str(yml), split="test" if split == "test" else "val", imgsz=rec.params["imgsz"],
                      batch=16, conf=0.001, iou=0.7, max_det=300, device=device, plots=True,
                      project=str(out), name="ultralytics_val", exist_ok=True, verbose=False)
    b = m.box
    res = {"split": split, "mAP50": float(b.map50), "mAP50-95": float(b.map), "precision": float(b.mp),
           "recall": float(b.mr), "conf": 0.001, "iou_nms": 0.7,
           "note": "prosedur evaluasi object detection standar Ultralytics; semua deteksi pasca-NMS, tanpa batas 1/citra"}
    try:
        names = rec.names
        res["per_class_mAP50-95"] = {names[int(c)]: float(v) for c, v in zip(b.ap_class_index, b.maps[b.ap_class_index])}
    except Exception:
        pass
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_CARDS_DATA))
    ap.add_argument("--weights", default=str(DEFAULT_CARDS_YOLO_WEIGHTS))
    ap.add_argument("--infer-json", default=str(DEFAULT_CARDS_YOLO_INFER))
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--out", default=str(DEFAULT_YOLO_CARDS_RESULTS))
    ap.add_argument("--samples-out", default=str(DEFAULT_YOLO_CARDS_SAMPLES))
    ap.add_argument("--n-samples", type=int, default=12)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-map", action="store_true")
    args = ap.parse_args()

    out, samples_out, data_dir = resolve(args.out), resolve(args.samples_out), resolve(args.data_dir)
    try:
        rec = CardRecognizerYolo.load(resolve(args.weights), resolve(args.infer_json), args.device)
    except ModelNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(2)
    if not resolve(args.infer_json).exists():
        print("[PERINGATAN] inference.json belum ada -> conf default dipakai. Jalankan scripts.tune_cards_yolo "
              "(pemilihan conf di validation set) sebelum evaluasi test.")

    names = load_class_names(data_dir)
    if rec.names != names:
        print("[PERINGATAN] nama kelas pada bobot berbeda dari data.yaml; memakai urutan data.yaml untuk metrik.")
    samples = list_samples(data_dir, args.split)
    n = len(names)
    print(f"Evaluasi YOLO split='{args.split}': {len(samples)} citra, {n} kelas | params={rec.params}")
    rec.predict(read_image(samples[0].image_path))  # warm-up

    y_true, y_pred, times, rows, ious = [], [], [], [], []
    kept = {"benar": 0, "salah_klasifikasi": 0, "gagal_deteksi": 0}
    for i, s in enumerate(samples):
        img = read_image(s.image_path)
        try:
            p = rec.predict(img, return_debug=True)
            ok_run = True
        except Exception as e:
            print(f"  [FAIL] {s.image_path.name}: {e}")
            p, ok_run = None, False
        gt = s.class_id
        pred_id = p.class_id if ok_run else FAIL # Tidak ada deteksi => -1 = FAIL
        iou = float("nan")
        if ok_run and p.box is not None and s.bbox is not None:
            H, W = img.shape[:2]
            cx, cy, bw, bh = s.bbox
            iou = bbox_iou(p.box, ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H))
        y_true.append(gt), y_pred.append(pred_id), ious.append(iou)
        if ok_run:
            times.append(p.time_ms)
        rows.append([s.image_path.name, gt, names[gt], pred_id, names[pred_id] if pred_id >= 0 else "FAIL",
                     int(gt == pred_id), f"{p.conf:.4f}" if ok_run else "", len(p.detections) if ok_run else 0,
                     f"{iou:.3f}", f"{p.time_ms:.2f}" if ok_run else ""])
        kind = "gagal_deteksi" if pred_id < 0 else ("benar" if gt == pred_id else "salah_klasifikasi")
        if ok_run and kept[kind] < args.n_samples:
            vis = p.debug["annotated"].copy()
            cv2.putText(vis, f"GT: {names[gt]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 128, 0), 2, cv2.LINE_AA)
            d = samples_out / kind
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{s.image_path.stem}_gt-{names[gt]}_pred-{p.label}.jpg"), vis)
            kept[kind] += 1
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(samples)}")

    m = classification_metrics(y_true, y_pred, n, names)
    cm = confusion_with_fail(y_true, y_pred, n)
    t = np.array(times)
    yt, yp, iou_a = np.array(y_true), np.array(y_pred), np.array(ious)
    loc_ok = np.nan_to_num(iou_a, nan=0.0) >= 0.5
    conf_pairs = Counter((names[a], names[b]) for a, b in zip(yt, yp) if a != b and b >= 0)
    m.update(
        split=args.split, n_classes=n, inference_params=rec.params, weights=str(rec.weights),
        time_ms={"mean": float(t.mean()), "median": float(np.median(t)), "p95": float(np.percentile(t, 95)),
                 "note": "preprocess + inferensi + postprocess (NMS), tanpa baca berkas & muat model"},
        error_analysis={
            "n_no_detection": int((yp < 0).sum()),
            "n_wrong_class": int(((yp >= 0) & (yp != yt)).sum()),
            "n_wrong_class_localization_ok_iou05": int(((yp >= 0) & (yp != yt) & loc_ok).sum()),
            "n_wrong_class_bad_localization": int(((yp >= 0) & (yp != yt) & ~loc_ok).sum()),
            "top1_localization_ok_rate_iou05": float(loc_ok.mean()),
            "top_confusions": [[f"{a}->{b}", c] for (a, b), c in conf_pairs.most_common(12)],
        },
        hardware={"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
                  "device": str(args.device or "auto"), "python": platform.python_version()},
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "gt_id", "gt", "pred_id", "pred", "correct", "conf", "n_detections", "iou_vs_bbox", "time_ms"])
        w.writerows(rows)
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(names + ["FAIL"]), comments="")
    plot_confusion(cm, names, out / "confusion_matrix.png",
                   f"Kartu remi - YOLO ({args.split}, acc={m['accuracy']:.3f}, F1={m['macro_f1']:.3f})")

    ea = m["error_analysis"]
    print(f"\nAccuracy         : {m['accuracy']:.4f}  ({int(round(m['accuracy'] * len(yt)))}/{len(yt)})")
    print(f"Macro F1 (52 kls): {m['macro_f1']:.4f}")
    print(f"Gagal deteksi    : {ea['n_no_detection']} | salah kelas: {ea['n_wrong_class']} "
          f"(lokalisasi benar {ea['n_wrong_class_localization_ok_iou05']}, lokalisasi buruk {ea['n_wrong_class_bad_localization']})")
    print(f"Waktu / citra    : mean {t.mean():.1f} ms | median {np.median(t):.1f} ms | p95 {np.percentile(t, 95):.1f} ms")
    print("Konfusi terbanyak: " + ", ".join(f"{k} x{c}" for k, c in ea["top_confusions"][:6]))

    if not args.skip_map:
        print("\nMenghitung mAP50 / mAP50-95 (prosedur standar Ultralytics)...")
        mp = run_map(rec, data_dir, args.split, out, args.device)
        (out / "map.json").write_text(json.dumps(mp, indent=2), encoding="utf-8")
        print(f"mAP50 = {mp['mAP50']:.4f} | mAP50-95 = {mp['mAP50-95']:.4f} | P = {mp['precision']:.4f} | R = {mp['recall']:.4f}")
    print(f"\nHasil disimpan di: {out}\nContoh benar/salah/gagal: {samples_out}")


if __name__ == "__main__":
    main()
