# Training classifier kartu remi (metode klasik: HOG + PCA + SVM/KNN)

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from objrec.classic.cards.augment import augment_card
from objrec.classic.cards.classifier import CardArtifact, gate_scores, pick_best, save_artifact
from objrec.classic.cards.detector import (DetectorConfig, bbox_iou, crop_by_bbox, detect_card, fit_ranker,
                                           generate_candidates, quad_bounds)
from objrec.classic.cards.features import FeatureConfig, extract_features, red_corner_value
from objrec.common.dataset import list_samples, load_class_names, read_image
from objrec.common.paths import (DEFAULT_CARDS_CONFIG, DEFAULT_CARDS_DATA, DEFAULT_CARDS_MODEL, load_yaml, resolve)


def _train_item(idx, sample, cfg, aug_n, seed, min_iou, ranker, seed_ranker):
    det_cfg = DetectorConfig.from_dict(cfg["detector"], cfg["card_size"])
    fc = FeatureConfig.from_dict(cfg["features"])
    img = read_image(sample.image_path)
    det = detect_card(img, det_cfg, ranker, seed_ranker)
    used = "detected"
    if sample.bbox is not None:
        H, W = img.shape[:2]
        cx, cy, w, h = sample.bbox
        gt = ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
        if (not det.found) or bbox_iou(quad_bounds(det.quad), gt) < min_iou:
            det_warp, used = crop_by_bbox(img, sample.bbox, det_cfg.card_size), "gt_bbox"
        else:
            det_warp = det.warped
    else:
        det_warp = det.warped
    rng = np.random.default_rng(seed + idx)
    feats = [extract_features(det_warp, fc), extract_features(cv2.rotate(det_warp, cv2.ROTATE_180), fc)]
    for _ in range(aug_n):
        a = augment_card(det_warp, rng)
        if rng.random() < 0.5:
            a = cv2.rotate(a, cv2.ROTATE_180)
        feats.append(extract_features(a, fc))
    return np.stack(feats), sample.class_id, used


def estimate_card_color(samples, n=300):
    # Warna kertas kartu (Lab 8-bit OpenCV) dari area tengah bbox pada train set
    labs, sig = [], []
    for s_ in samples[:: max(1, len(samples) // n)]:
        if s_.bbox is None:
            continue
        img = read_image(s_.image_path)
        H, W = img.shape[:2]
        cx, cy, w, h = s_.bbox
        x0, x1 = int((cx - 0.15 * w) * W), int((cx + 0.15 * w) * W) + 1
        y0, y1 = int((cy - 0.15 * h) * H), int((cy + 0.15 * h) * H) + 1
        lab = cv2.cvtColor(img[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        if len(lab) < 20:
            continue
        sel = lab[lab[:, 0] >= np.percentile(lab[:, 0], 60)] # Bagian paling terang = kertas
        med = np.median(sel, 0)
        labs.append(med)
        sig.append(np.percentile(np.linalg.norm(sel - med, axis=1), 90))
    labs = np.array(labs)
    card = np.median(labs, 0)
    spread = float(np.percentile(np.linalg.norm(labs - card, axis=1), 85))
    tau = float(np.clip(max(3 * np.median(sig), spread), 10, 45))
    return [float(v) for v in card], tau


def _cand_item(sample, cfg, seed_ranker=None):
    # Fitur kandidat kontur + IoU terhadap bbox GT
    det_cfg = DetectorConfig.from_dict(cfg["detector"], cfg["card_size"])
    img = read_image(sample.image_path)
    cands, sc = generate_candidates(img, det_cfg, seed_ranker)
    if not cands or sample.bbox is None:
        return np.zeros((0, 1), np.float32), np.zeros(0, np.float32)
    H, W = img.shape[:2]
    cx, cy, w, h = sample.bbox
    gt = tuple(v * sc for v in ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    F = np.stack([c.feats for c in cands])
    iou = np.array([bbox_iou(quad_bounds(c.quad), gt) for c in cands], np.float32)
    return F, iou


def _selection_rate(ranker, groups, pos):
    ok = 0
    for F, iou in groups:
        if len(iou):
            ok += iou[int(np.argmax(ranker.score(F)))] >= pos
    return ok / max(1, len(groups))


def _eval_item(sample, cfg, ranker, seed_ranker):
    # Jalur yang sama dengan inferensi: hanya citra -> deteksi -> fitur (2 orientasi)
    det_cfg = DetectorConfig.from_dict(cfg["detector"], cfg["card_size"])
    fc = FeatureConfig.from_dict(cfg["features"])
    det = detect_card(read_image(sample.image_path), det_cfg, ranker, seed_ranker)
    X = np.stack([extract_features(det.warped, fc), extract_features(cv2.rotate(det.warped, cv2.ROTATE_180), fc)])
    return X, sample.class_id, det.found


def _val_accuracy(S_all, X_val, y_val, class_ids, class_is_red, fc, gating):
    correct = 0
    for i in range(len(y_val)):
        S = S_all[i]
        if gating:
            S = gate_scores(S, [red_corner_value(x) for x in X_val[i]], class_is_red, fc.red_thr, fc.black_thr)
        _, k = pick_best(S)
        correct += int(class_ids[k] == y_val[i])
    return correct / len(y_val)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_CARDS_DATA))
    ap.add_argument("--config", default=str(DEFAULT_CARDS_CONFIG))
    ap.add_argument("--out", default=str(DEFAULT_CARDS_MODEL), help="berkas artefak .joblib keluaran")
    ap.add_argument("--aug", type=int, default=None, help="augmentasi per citra train (override config)")
    ap.add_argument("--jobs", type=int, default=-1, help="jumlah proses paralel (-1 = semua core)")
    ap.add_argument("--fast", action="store_true", help="tanpa grid search (pakai C=10, gamma=scale)")
    ap.add_argument("--limit", type=int, default=0, help="batasi jumlah citra per split (debug)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    data_dir, out = resolve(args.data_dir), resolve(args.out)
    tr_cfg, cl_cfg = cfg["training"], cfg["classifier"]
    aug_n = tr_cfg["augment_per_image"] if args.aug is None else args.aug
    fc = FeatureConfig.from_dict(cfg["features"])

    names = load_class_names(data_dir)
    train = list_samples(data_dir, "train")
    valid = list_samples(data_dir, "valid")
    if args.limit:
        train, valid = train[: args.limit], valid[: args.limit]
    print(f"[data] {len(names)} kelas | train={len(train)} valid={len(valid)} | augment/citra={aug_n}")

    t0 = time.time()
    det_cfg_d = cfg["detector"]
    card_lab, card_tau = estimate_card_color(train)
    det_cfg_d["card_lab"], det_cfg_d["card_tau"] = card_lab, card_tau
    print(f"      warna kertas kartu (Lab) = {[round(v, 1) for v in card_lab]}, toleransi tau = {card_tau:.1f}")
    pos = det_cfg_d.get("ranker_pos_iou", 0.85)
    fr = np.array([x.bbox[2] * x.bbox[3] for x in train if x.bbox is not None])
    det_cfg_d["min_area_frac"] = float(np.clip(0.4 * np.percentile(fr, 1), 0.005, 0.04))
    print(f"      luas bbox kartu / citra: p1={np.percentile(fr, 1):.2f} p50={np.median(fr):.2f} p99={np.percentile(fr, 99):.2f}"
          f" -> min_area_frac={det_cfg_d['min_area_frac']:.3f}")

    def stage(title, seed_ranker):
        g_tr = Parallel(n_jobs=args.jobs)(delayed(_cand_item)(s_, cfg, seed_ranker) for s_ in train)
        g_va = Parallel(n_jobs=args.jobs)(delayed(_cand_item)(s_, cfg, seed_ranker) for s_ in valid)
        F = np.concatenate([g[0] for g in g_tr if len(g[1])])
        y = np.concatenate([g[1] for g in g_tr if len(g[1])])
        rk = fit_ranker(F, y, tr_cfg["seed"])
        orc = lambda g, t: float(np.mean([len(x[1]) > 0 and x[1].max() >= t for x in g]))
        print(f"      [{title}] kandidat: {len(F)} | oracle IoU>={pos}: train {orc(g_tr, pos):.1%}, valid {orc(g_va, pos):.1%}"
              f" (IoU>=0.7: valid {orc(g_va, 0.7):.1%})")
        print(f"      [{title}] kontur BENAR dipilih ranker: train {_selection_rate(rk, g_tr, pos):.1%}, "
              f"valid {_selection_rate(rk, g_va, pos):.1%}")
        return rk, g_va

    print("[0/4] Melatih ranker kontur kartu (kandidat segmentasi -> IoU bbox train)...")
    seed_ranker, _ = stage("tahap-1", None)
    print("      tahap-2: tambah kandidat dari warna kertas per-citra (seed = kandidat terbaik tahap-1)...")
    ranker, g_va2 = stage("tahap-2", seed_ranker)
    det_sel_va = _selection_rate(ranker, g_va2, pos)
    oracle_va = float(np.mean([len(x[1]) > 0 and x[1].max() >= pos for x in g_va2]))
    if oracle_va < 0.9:
        print("      PERINGATAN: kandidat segmentasi belum mencakup kartu pada >10% citra valid; "
              "jalankan scripts.preview_cards_classic --only-bad untuk melihat kegagalannya.")

    print("[1/4] Ekstraksi fitur train (deteksi kartu + HOG + augmentasi)...")
    res = Parallel(n_jobs=args.jobs, verbose=0)(
        delayed(_train_item)(i, s, cfg, aug_n, tr_cfg["seed"], tr_cfg["min_bbox_iou"], ranker, seed_ranker) for i, s in enumerate(train))
    X_tr = np.concatenate([r[0] for r in res])
    y_tr = np.concatenate([[r[1]] * len(r[0]) for r in res]).astype(int)
    n_gt = sum(r[2] == "gt_bbox" for r in res)
    print(f"      sampel latih: {len(X_tr)} x {X_tr.shape[1]} dim | deteksi gagal -> crop bbox GT: {n_gt}/{len(train)}")

    print("[2/4] Ekstraksi fitur valid (jalur inferensi, tanpa anotasi)...")
    rv = Parallel(n_jobs=args.jobs)(delayed(_eval_item)(s, cfg, ranker, seed_ranker) for s in valid)
    X_va = np.stack([r[0] for r in rv]) # (N, 2, D)
    y_va = np.array([r[1] for r in rv])
    val_found = float(np.mean([r[2] for r in rv]))
    print(f"      deteksi kontur kartu berhasil pada valid: {val_found:.1%}")

    print("[3/4] Fit scaler + PCA pada train, lalu pilih hyperparameter dengan validation set...")
    scaler = StandardScaler().fit(X_tr)
    Z_tr = scaler.transform(X_tr)
    n_comp = min(int(cl_cfg["pca_components"]), Z_tr.shape[0] - 1, Z_tr.shape[1])
    pca = PCA(n_components=n_comp, random_state=tr_cfg["seed"]).fit(Z_tr)
    P_tr = pca.transform(Z_tr)
    P_va = pca.transform(scaler.transform(X_va.reshape(-1, X_va.shape[-1])))
    gamma0 = 1.0 / (P_tr.shape[1] * P_tr.var())

    if cl_cfg["type"] == "svm":
        grid = [dict(C=10.0, g=1.0)] if args.fast else [dict(C=c, g=g) for c in cl_cfg["grid"]["C"]
                                                        for g in cl_cfg["grid"]["gamma_mult"]]
        make = lambda p: SVC(kernel="rbf", C=p["C"], gamma=gamma0 * p["g"], decision_function_shape="ovr")
    else:
        grid = [dict(k=3)] if args.fast else [dict(k=k) for k in cl_cfg["grid"]["knn_k"]]
        make = lambda p: KNeighborsClassifier(n_neighbors=p["k"], weights="distance")

    best = None
    for p in grid:
        clf = make(p).fit(P_tr, y_tr)
        S = clf.decision_function(P_va) if hasattr(clf, "decision_function") else clf.predict_proba(P_va)
        S_all = S.reshape(len(y_va), 2, -1)
        class_ids = clf.classes_
        red_tr = X_tr[:, -4]
        mid = 0.5 * (fc.red_thr + fc.black_thr)
        class_is_red = np.array([np.median(red_tr[y_tr == c]) > mid for c in class_ids])
        acc_g = _val_accuracy(S_all, X_va, y_va, class_ids, class_is_red, fc, True)
        acc_n = _val_accuracy(S_all, X_va, y_va, class_ids, class_is_red, fc, False)
        print(f"      {p} -> val acc: tanpa gating {acc_n:.4f} | dengan gating {acc_g:.4f}")
        for gating, acc in ((False, acc_n), (True, acc_g)):
            mode = cl_cfg.get("color_gating", "auto")
            if mode != "auto" and bool(mode) != gating:
                continue
            if best is None or acc > best["acc"]:
                best = dict(acc=acc, p=p, gating=gating, clf=clf, class_is_red=class_is_red, class_ids=class_ids)
    print(f"      TERPILIH: {best['p']} | gating={best['gating']} | val acc={best['acc']:.4f}")

    print("[4/4] Menyimpan artefak...")
    pipe = Pipeline([("scaler", scaler), ("pca", pca), ("clf", best["clf"])])
    import cv2 as _cv2, sklearn
    meta = dict(
        val_accuracy=best["acc"], chosen_params=best["p"], color_gating=best["gating"],
        n_train_samples=int(len(X_tr)), n_train_images=len(train), n_valid_images=len(valid),
        train_gt_fallback=int(n_gt), valid_detect_found_rate=val_found, valid_contour_correct_rate=det_sel_va, ranker_oracle_valid=oracle_va, augment_per_image=aug_n,
        train_seconds=round(time.time() - t0, 1), python=platform.python_version(),
        sklearn=sklearn.__version__, opencv=_cv2.__version__,
    )
    art = CardArtifact(pipe, np.asarray(best["class_ids"]), names, best["class_is_red"], best["gating"], cfg, meta, ranker, seed_ranker)
    save_artifact(art, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"      tersimpan: {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    print("\nSelesai. Langkah berikutnya:\n"
          "  uv run python -m scripts.evaluate_cards_classic   # evaluasi test set\n"
          "  uv run python -m objrec.gui                        # jalankan GUI")


if __name__ == "__main__":
    main()
