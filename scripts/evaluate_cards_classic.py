# Evaluasi metode klasik kartu remi pada test set

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

from collections import Counter

from objrec.classic.cards.classifier import ModelNotFoundError
from objrec.classic.cards.detector import bbox_iou, quad_bounds
from objrec.classic.cards.pipeline import CardRecognizerClassic
from objrec.classic.cards.visualize import compose_sample
from objrec.common.dataset import list_samples, load_class_names, read_image
from objrec.common.metrics import FAIL, classification_metrics, confusion_with_fail, plot_confusion
from objrec.common.paths import (DEFAULT_CARDS_DATA, DEFAULT_CARDS_MODEL, DEFAULT_CARDS_RESULTS,
                                 DEFAULT_CARDS_SAMPLES, resolve)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_CARDS_DATA))
    ap.add_argument("--model", default=str(DEFAULT_CARDS_MODEL))
    ap.add_argument("--split", default="test", choices=["test", "valid", "train"])
    ap.add_argument("--out", default=str(DEFAULT_CARDS_RESULTS))
    ap.add_argument("--samples-out", default=str(DEFAULT_CARDS_SAMPLES))
    ap.add_argument("--n-samples", type=int, default=12, help="jumlah contoh benar & salah yang disimpan")
    args = ap.parse_args()

    out, samples_out = resolve(args.out), resolve(args.samples_out)
    try:
        rec = CardRecognizerClassic.load(resolve(args.model))
    except ModelNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(2)

    data_dir = resolve(args.data_dir)
    names = load_class_names(data_dir)
    samples = list_samples(data_dir, args.split)
    n = len(names)
    print(f"Evaluasi split='{args.split}' : {len(samples)} citra, {n} kelas")

    rec.predict(read_image(samples[0].image_path))

    y_true, y_pred, times, rows, ious = [], [], [], [], []
    kept = {"benar": 0, "salah": 0}
    for i, s in enumerate(samples):
        img = read_image(s.image_path)
        try:
            p = rec.predict(img, return_debug=True)
            pred_id, ok_run = p.class_id, True
        except Exception as e:  # Kegagalan pengenalan => prediksi salah, tetap dihitung
            print(f"  [FAIL] {s.image_path.name}: {e}")
            p, pred_id, ok_run = None, FAIL, False
        gt = s.class_id  # Ground truth hanya dipakai di sini (evaluasi & analisis kesalahan)
        iou = float("nan")
        if ok_run and s.bbox is not None and p.detect_found:
            H, W = img.shape[:2]
            cx, cy, bw, bh = s.bbox
            iou = bbox_iou(quad_bounds(p.quad), ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H))
        ious.append(iou)
        y_true.append(gt)
        y_pred.append(pred_id)
        if ok_run:
            times.append(p.time_ms)
        rows.append([s.image_path.name, gt, names[gt], pred_id, names[pred_id] if ok_run else "FAIL",
                     int(gt == pred_id), f"{p.margin:.4f}" if ok_run else "", p.detect_method if ok_run else "",
                     int(p.detect_found) if ok_run else 0, f"{p.time_ms:.2f}" if ok_run else "", f"{iou:.3f}"])
        if ok_run:
            kind = "benar" if gt == pred_id else "salah"
            if kind and kept[kind] < args.n_samples:
                d = samples_out / kind
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{s.image_path.stem}_gt-{names[gt]}_pred-{p.label}.jpg"),
                            compose_sample(p, names[gt]))
                kept[kind] += 1
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(samples)}")

    m = classification_metrics(y_true, y_pred, n, names)
    cm = confusion_with_fail(y_true, y_pred, n)
    t = np.array(times)
    found_rate = float(np.mean([r[8] for r in rows]))
    m.update(
        split=args.split, n_classes=n,
        detect_contour_found_rate=found_rate,
        time_ms={"mean": float(t.mean()), "median": float(np.median(t)), "p95": float(np.percentile(t, 95)),
                 "note": "preprocessing + deteksi kartu + fitur + klasifikasi; tanpa baca berkas & muat model"},
        model_meta=rec.art.meta,
        hardware={"platform": platform.platform(), "processor": platform.processor(),
                  "cpu_count": os.cpu_count(), "python": platform.python_version(), "opencv": cv2.__version__},
    )
    # Analisis kesalahan: deteksi kartu vs classifier
    yt, yp, iou_a = np.array(y_true), np.array(y_pred), np.array(ious)
    det_ok = np.nan_to_num(iou_a, nan=0.0) >= 0.85
    rank = lambda i: names[i][:-1] if i >= 0 else "?"
    suit = lambda i: names[i][-1] if i >= 0 else "?"
    conf = Counter((names[a], names[b]) for a, b in zip(yt, yp) if a != b and b >= 0)
    m["error_analysis"] = {
        "detection_ok_rate_iou085": float(det_ok.mean()),
        "accuracy_when_detection_ok": float((yt == yp)[det_ok].mean()) if det_ok.any() else None,
        "accuracy_when_detection_bad": float((yt == yp)[~det_ok].mean()) if (~det_ok).any() else None,
        "n_wrong_total": int((yt != yp).sum()),
        "n_wrong_detection_ok": int(((yt != yp) & det_ok).sum()),
        "n_wrong_detection_bad": int(((yt != yp) & ~det_ok).sum()),
        "rank_accuracy": float(np.mean([rank(a) == rank(b) for a, b in zip(yt, yp)])),
        "suit_accuracy": float(np.mean([suit(a) == suit(b) for a, b in zip(yt, yp)])),
        "top_confusions": [[f"{a}->{b}", c] for (a, b), c in conf.most_common(12)],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "gt_id", "gt", "pred_id", "pred", "correct", "margin", "detect_method",
                    "detect_contour_found", "time_ms", "detect_iou_vs_bbox"])
        w.writerows(rows)
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(names + ["FAIL"]), comments="")
    plot_confusion(cm, names, out / "confusion_matrix.png",
                   f"Kartu remi - metode klasik ({args.split}, acc={m['accuracy']:.3f}, F1={m['macro_f1']:.3f})")

    worst = sorted(m["per_class"].items(), key=lambda kv: kv[1]["f1"])[:8]
    print(f"\nAccuracy        : {m['accuracy']:.4f}  ({int(round(m['accuracy'] * len(y_true)))}/{len(y_true)})")
    print(f"Macro F1 (52 kls): {m['macro_f1']:.4f}")
    print(f"Gagal (FAIL)    : {m['n_failed']}")
    print(f"Kontur kartu ok : {found_rate:.1%}")
    print(f"Waktu / citra   : mean {t.mean():.1f} ms | median {np.median(t):.1f} ms | p95 {np.percentile(t, 95):.1f} ms")
    ea = m["error_analysis"]
    f = lambda v: "-" if v is None else f"{v:.1%}"
    print(f"Deteksi kartu benar (IoU>=0.85 vs bbox): {ea['detection_ok_rate_iou085']:.1%}")
    print(f"  acc jika deteksi benar: {f(ea['accuracy_when_detection_ok'])} | jika deteksi salah: {f(ea['accuracy_when_detection_bad'])}")
    print(f"  salah total {ea['n_wrong_total']}: {ea['n_wrong_detection_ok']} dgn deteksi benar (classifier), "
          f"{ea['n_wrong_detection_bad']} dgn deteksi salah (segmentasi)")
    print(f"  akurasi rank {ea['rank_accuracy']:.1%} | akurasi suit {ea['suit_accuracy']:.1%}")
    print("  konfusi terbanyak: " + ", ".join(f"{k} x{c}" for k, c in ea["top_confusions"][:6]))
    print("Kelas terlemah  : " + ", ".join(f"{k}({v['f1']:.2f})" for k, v in worst))
    print(f"\nHasil disimpan di: {out}\nContoh benar/salah: {samples_out}")


if __name__ == "__main__":
    main()
