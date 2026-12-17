# Ablasi pada valid set: HOG+SVM/KNN vs template matching, detektor dengan ranker vs heuristik.

import cv2
import numpy as np
from joblib import Parallel, delayed

from objrec.classic.cards.classifier import gate_scores, load_artifact, pick_best
from objrec.classic.cards.detector import DetectorConfig, bbox_iou, crop_by_bbox, detect_card, quad_bounds
from objrec.classic.cards.features import FeatureConfig, extract_features, red_corner_value
from objrec.classic.cards.template import TemplateClassifier, parse_name
from objrec.common.dataset import list_samples, read_image
from objrec.common.metrics import classification_metrics
from objrec.common.paths import DEFAULT_CARDS_DATA, DEFAULT_CARDS_MODEL


def warp_train(s, det_cfg, art, min_iou):
    img = read_image(s.image_path)
    det = detect_card(img, det_cfg, art.ranker, art.seed_ranker)
    if s.bbox is not None:
        H, W = img.shape[:2]
        cx, cy, w, h = s.bbox
        gt = ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
        if not det.found or bbox_iou(quad_bounds(det.quad), gt) < min_iou:
            return crop_by_bbox(img, s.bbox, det_cfg.card_size), s.class_id
    return det.warped, s.class_id


def warp_valid(s, det_cfg, ranker, seed_ranker):
    return detect_card(read_image(s.image_path), det_cfg, ranker, seed_ranker).warped


def svm_predict(art, fc, warped):
    X = np.stack([extract_features(w, fc) for w in (warped, cv2.rotate(warped, cv2.ROTATE_180))])
    S = art.scores(X)
    if art.color_gating:
        S = gate_scores(S, [red_corner_value(x) for x in X], art.class_is_red, fc.red_thr, fc.black_thr)
    return int(art.class_ids[pick_best(S)[1]])


def main():
    art = load_artifact(DEFAULT_CARDS_MODEL)
    cfg = art.config
    det_cfg = DetectorConfig.from_dict(cfg["detector"], cfg["card_size"])
    fc = FeatureConfig.from_dict(cfg["features"])
    train = list_samples(DEFAULT_CARDS_DATA, "train")
    valid = list_samples(DEFAULT_CARDS_DATA, "valid")

    tr = Parallel(n_jobs=-1)(delayed(warp_train)(s, det_cfg, art, cfg["training"]["min_bbox_iou"]) for s in train)
    tm = TemplateClassifier(art.names, fc).fit([w for w, _ in tr], [c for _, c in tr])

    y = [s.class_id for s in valid]
    parsed = [parse_name(n) for n in art.names]
    print(f"{'detektor':10s} {'classifier':10s} {'acc':>7s} {'F1':>7s} {'rank':>7s} {'suit':>7s}")
    for det_name, rk, seed in (("ranker", art.ranker, art.seed_ranker), ("heuristik", None, None)):
        warps = Parallel(n_jobs=-1)(delayed(warp_valid)(s, det_cfg, rk, seed) for s in valid)
        for clf_name, pred in (("HOG+model", [svm_predict(art, fc, w) for w in warps]),
                               ("template", [tm.predict(w)[0] for w in warps])):
            m = classification_metrics(y, pred, len(art.names), art.names)
            rank, suit = (np.mean([p >= 0 and parsed[p][i] == parsed[t][i] for p, t in zip(pred, y)])
                          for i in (0, 1))
            print(f"{det_name:10s} {clf_name:10s} {m['accuracy']:7.4f} {m['macro_f1']:7.4f} {rank:7.4f} {suit:7.4f}")


if __name__ == "__main__":
    main()
