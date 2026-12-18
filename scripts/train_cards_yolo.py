# Fine-tuning YOLO (Ultralytics) untuk kartu remi 52 kelas dari bobot pretrained umum
# uv run python -m scripts.train_cards_yolo

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import yaml

from objrec.common.dataset import list_samples, read_image
from objrec.common.paths import (DEFAULT_CARDS_YOLO_CONFIG, DEFAULT_CARDS_YOLO_DIR, DEFAULT_YOLO_CARDS_RESULTS,
                                 load_yaml, resolve)
from objrec.yolo.data import write_resolved_data_yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CARDS_YOLO_CONFIG))
    ap.add_argument("--data-dir", default=None, help="override data_dir pada config")
    ap.add_argument("--model", default=None, help="bobot pretrained umum, mis. yolo11n.pt / yolov8s.pt")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--optimizer", default=None)
    ap.add_argument("--device", default=None, help="mis. 0, cpu")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--fraction", type=float, default=None)
    ap.add_argument("--fast", action="store_true", help="uji cepat: 1 epoch, 5%% train, imgsz 320")
    ap.add_argument("--resume", action="store_true", help="lanjutkan dari models/yolo/cards/run/weights/last.pt")
    ap.add_argument("--no-tune", action="store_true", help="lewati pemilihan conf threshold pada validation set")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    tr = dict(cfg["train"])
    aug = dict(cfg.get("augment", {}))
    for k in ("imgsz", "epochs", "batch", "optimizer", "device", "workers", "fraction"):
        v = getattr(args, k)
        if v is not None:
            tr[k] = v
    if args.fast:
        tr.update(epochs=1, fraction=0.05, imgsz=320, patience=1)
        aug["close_mosaic"] = 0
    model_name = args.model or cfg["model"]
    if Path(model_name).name == "best.pt" or "cards" in Path(model_name).name.lower():
        sys.exit("[ERROR] Gunakan bobot pretrained UMUM (mis. yolo11n.pt), bukan model yang sudah dilatih pada kartu remi.")

    data_dir = resolve(args.data_dir or cfg["data_dir"])
    out_dir = resolve(DEFAULT_CARDS_YOLO_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = write_resolved_data_yaml(data_dir, out_dir / "data_resolved.yaml")
    n_tr, n_va = len(list_samples(data_dir, "train")), len(list_samples(data_dir, "valid"))
    print(f"[data] {data_yaml}\n       train={n_tr} valid={n_va} (split resmi, tidak diubah) | test tidak dipakai saat training")

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("[ERROR] ultralytics belum terpasang. Jalankan: uv sync")

    run_dir = out_dir / "run"
    t0 = time.time()
    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"[ERROR] Tidak ada checkpoint untuk resume: {last}")
        YOLO(str(last)).train(resume=True)
    else:
        print(f"[train] model={model_name} imgsz={tr['imgsz']} epochs={tr['epochs']} batch={tr['batch']} "
              f"optimizer={tr['optimizer']} device={tr.get('device') or 'auto'}")
        model = YOLO(model_name)  # pretrained umum (COCO); diunduh otomatis bila belum ada
        model.train(
            data=str(data_yaml), project=str(out_dir), name="run", exist_ok=True,
            pretrained=True, plots=True, val=True, single_cls=False,
            **tr, **aug,
        )
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        sys.exit(f"[ERROR] best.pt tidak ditemukan di {best}; training gagal / belum selesai.")

    # Kumpulkan artefak untuk GUI / evaluasi
    shutil.copy2(best, out_dir / "best.pt")
    shutil.copy2(run_dir / "results.csv", out_dir / "results.csv") if (run_dir / "results.csv").exists() else None
    shutil.copy2(run_dir / "args.yaml", out_dir / "train_args.yaml") if (run_dir / "args.yaml").exists() else None
    (out_dir / "train_config.yaml").write_text(yaml.safe_dump({"model": model_name, "train": tr,
                                                                "augment": aug}, sort_keys=False))
    rep = resolve(DEFAULT_YOLO_CARDS_RESULTS) / "train"
    rep.mkdir(parents=True, exist_ok=True)
    for f in run_dir.glob("*.png"):
        shutil.copy2(f, rep / f.name)
    if (run_dir / "results.csv").exists():
        shutil.copy2(run_dir / "results.csv", rep / "results.csv")

    import ultralytics

    meta = {"pretrained": model_name, "ultralytics": ultralytics.__version__, "python": platform.python_version(),
            "train_images": n_tr, "valid_images": n_va, "train": tr, "augment": aug,
            "train_seconds": round(time.time() - t0, 1), "checkpoint_selection": "best fitness pada validation set"}
    infer = dict(cfg.get("inference", {}))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "inference.json").write_text(json.dumps(infer, indent=2), encoding="utf-8")
    print(f"[ok] artefak tersimpan di {out_dir}")

    if not args.no_tune:
        print("[tune] memilih confidence threshold dengan validation set...")
        from scripts.tune_cards_yolo import tune

        tune(data_dir, out_dir / "best.pt", out_dir / "inference.json", tr.get("device"))
    print("\nLangkah berikutnya:\n"
          "  uv run python -m scripts.evaluate_cards_yolo   # evaluasi test set (accuracy, F1, mAP) \n"
          "  uv run python -m objrec.gui                     # GUI -> Kartu Remi + YOLO")


if __name__ == "__main__":
    main()
