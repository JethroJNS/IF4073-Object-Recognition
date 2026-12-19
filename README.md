# Pengenalan Objek: Klasik vs YOLO (IF4073 Tugas 4)

Aplikasi pengenalan objek untuk **gestur Batu-Gunting-Kertas (RPS)** dan **Kartu Remi (52 kelas)** menggunakan **metode klasik** dan **YOLO**, lengkap dengan **demo real-time webcam (YOLO)**.

## Arsitektur (Clean Architecture)

Proyek ini memisahkan lapisan domain, adapter model, layanan aplikasi, dan presentasi (GUI):

```text
src/
├── object_recognition/
│   ├── domain/          # Entity (Problem, Method, Box, Result) & Port (Recognizer)
│   ├── adapters/        # Adapter model konkret (RpsClassic, CardsClassic, Yolo)
│   ├── application/     # RecognizerRegistry (lazy cache) & RecognitionService
│   ├── gui/             # GUI utama PySide6 (Gambar + Webcam real-time YOLO)
│   ├── classic/rps/     # Pipeline klasik RPS (segmentasi kulit + HOG + SVM)
│   ├── yolo/            # Wrapper & training YOLO
│   └── common/          # Utilitas path, gambar, visualisasi
└── objrec/
    ├── classic/cards/   # Pipeline klasik Kartu Remi (kontur, warp perspektif, fitur pojok)
    ├── yolo/            # Pipeline & tuning YOLO Kartu Remi
    ├── gui/             # GUI alternatif Tkinter (terhubung ke semua 4 model)
    └── common/          # Utilitas dataset, metrik, path Kartu Remi
```

## Model yang Tersedia

| Masalah | Metode Klasik | Metode YOLO |
|---|---|---|
| **Gunting-Batu-Kertas (RPS)** | Segmentasi kulit + HOG + SVM (`models/classic/rps/svm.joblib`) | Fine-tuned YOLO11n (`models/yolo/rps/best.pt`) |
| **Kartu Remi (52 kelas)** | Segmentasi kontur + warp perspektif + fitur pojok (`models/classic/cards_classic.joblib`) | Fine-tuned YOLO11n (`models/yolo/cards/best.pt`) |

## Instalasi

Pastikan menggunakan Python 3.10–3.13 dan `uv`:

```bash
uv sync
```

## Menjalankan GUI

### GUI Utama (PySide6 — Gambar + Webcam Real-time YOLO)
```bash
uv run object-recognition
```
- **Tab Gambar**: pilih masalah (Gunting-Batu-Kertas / Kartu Remi) dan metode (Klasik / YOLO), buka citra, lalu tekan **Kenali**. Menampilkan bounding box, tahap pemrosesan antara (hingga 4 panel), label, confidence/detail, dan waktu proses.
- **Tab Webcam (YOLO)**: deteksi real-time dengan bounding box, label, jumlah objek, waktu inferensi, dan FPS untuk RPS maupun Kartu Remi.

### GUI Alternatif (Tkinter — Gambar)
```bash
uv run objrec-gui
```

## Melatih & Evaluasi Ulang (Opsional)

Bobot model sudah tersedia di `models/`. Untuk melatih atau mengevaluasi ulang:

```bash
# RPS (Klasik & YOLO)
uv run python -m object_recognition.classic.rps.train
uv run python -m object_recognition.classic.rps.evaluate
uv run python -m object_recognition.yolo.train rps --epochs 30
uv run python -m scripts.tune_rps_yolo        # conf & iou dipilih dari valid
uv run python -m scripts.evaluate_rps_yolo    # test: accuracy, macro-F1, confusion, waktu, mAP
uv run python -m scripts.rps_realtime_log --source 0 --name <kondisi> --show   # uji real-time webcam

# Kartu Remi (Klasik & YOLO)
uv run python -m scripts.train_cards_classic
uv run python -m scripts.evaluate_cards_classic
uv run python -m scripts.train_cards_yolo
uv run python -m scripts.evaluate_cards_yolo
```

## Pengujian

```bash
uv run pytest
```
