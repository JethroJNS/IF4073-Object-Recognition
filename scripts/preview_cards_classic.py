# Pratinjau deteksi kartu / koreksi perspektif / area pojok pada beberapa citra

from __future__ import annotations

import argparse

import cv2
import numpy as np

from objrec.classic.cards.classifier import ModelNotFoundError, load_artifact
from objrec.classic.cards.detector import DetectorConfig, bbox_iou, detect_card, quad_bounds
from objrec.classic.cards.features import FeatureConfig, corner_ink
from objrec.common.dataset import list_samples, read_image
from objrec.common.paths import DEFAULT_CARDS_CONFIG, DEFAULT_CARDS_MODEL, DEFAULT_CARDS_DATA, DEFAULT_CARDS_RESULTS, load_yaml, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_CARDS_DATA))
    ap.add_argument("--config", default=str(DEFAULT_CARDS_CONFIG))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--model", default=str(DEFAULT_CARDS_MODEL), help="jika ada, ranker kontur dari model dipakai")
    ap.add_argument("--only-bad", action="store_true", help="tampilkan hanya deteksi yang salah (IoU bbox < 0.85)")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    dc = DetectorConfig.from_dict(cfg["detector"], cfg["card_size"])
    fc = FeatureConfig.from_dict(cfg["features"])
    ranker = seed_ranker = None
    try:
        art = load_artifact(resolve(args.model))
        ranker, seed_ranker = art.ranker, getattr(art, 'seed_ranker', None)
        dc = DetectorConfig.from_dict(art.config['detector'], art.config['card_size'])
        print("Ranker kontur dari model terlatih dipakai." if ranker else "Model tanpa ranker; memakai heuristik.")
    except ModelNotFoundError:
        print("Model belum ada; memakai skor heuristik (hasil akan lebih buruk daripada setelah training).")
    samples = list_samples(resolve(args.data_dir), args.split)
    step = max(1, len(samples) // args.n) if not args.only_bad else 1
    tiles, found, good, total = [], 0, 0, 0
    for s in samples[::step]:
        if len(tiles) >= args.n:
            break
        img = read_image(s.image_path)
        det = detect_card(img, dc, ranker, seed_ranker)
        H, W = img.shape[:2]
        cx, cy, bw, bh = s.bbox
        gt = ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
        iou = bbox_iou(quad_bounds(det.quad), gt)
        total += 1
        good += iou >= 0.85
        if args.only_bad and iou >= 0.85:
            continue
        found += det.found
        ov = img.copy()
        cv2.rectangle(ov, (int(gt[0]), int(gt[1])), (int(gt[2]), int(gt[3])), (255, 128, 0), 2)  # Biru = GT (hanya visualisasi)
        cv2.polylines(ov, [det.quad.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0) if iou >= 0.85 else (0, 0, 255), 3)
        ov = cv2.resize(ov, (int(300 * ov.shape[1] / ov.shape[0]), 300))
        w = det.warped.copy()
        x0, y0, x1, y1 = fc.corner_box
        cv2.rectangle(w, (x0, y0), (x1 - 1, y1 - 1), (0, 200, 255), 2)
        c = cv2.cvtColor(cv2.resize(corner_ink(det.warped, fc), (100, 184)), cv2.COLOR_GRAY2BGR)
        w = cv2.resize(w, (200, 300)); c = cv2.resize(c, (164, 300))
        row = np.hstack([ov, w, c])
        cv2.putText(row, f"{det.method} {det.score:.2f} IoU={iou:.2f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(row)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 4, 0, wmax - t.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles]
    out = resolve(DEFAULT_CARDS_RESULTS) / "preview"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(tiles), 4):
        cv2.imwrite(str(out / f"preview_{i // 4:02d}.jpg"), np.vstack(tiles[i:i + 4]))
    print(f"Kontur benar (IoU>=0.85 vs bbox GT) pada sampel yang diperiksa: {good}/{total} | montase di {out}")


if __name__ == "__main__":
    main()
