# Pengenalan Objek: Klasik vs YOLO (IF4073 Tugas 4)

Aplikasi GUI (PySide6) untuk pengenalan gestur batu-gunting-kertas dan kartu remi 52 kelas dengan metode klasik dan YOLO, termasuk demo real-time webcam dengan YOLO.

## Dependensi

- Python 3.11 hingga 3.13 (diuji dengan 3.13)
- uv sebagai package manager
- Library (versi lengkap di `uv.lock`): joblib, matplotlib, numpy, opencv-python (4.x), pyside6, scikit-learn, ultralytics, pytest (dev)
- Model:
  - Klasik RPS: HOG + SVM (scikit-learn), `models/classic/rps/svm.joblib`
  - YOLO: `yolo11n.pt` pretrained COCO, di-fine-tune pada train set. Bobot hasil: `models/yolo/rps/best.pt` dan `models/yolo/cards/best.pt`

Dataset resmi ada di `IF4073-Tugas4-Dataset/` dan tidak dibagi ulang.

## Instalasi

```bash
uv sync
```

## Menjalankan

```bash
uv run object-recognition
```

GUI memiliki dua tab:
- **Gambar**: pilih masalah (Gunting-Batu-Kertas atau Kartu Remi), pilih metode (Klasik atau YOLO), buka citra, lalu tekan Kenali. Hasil menampilkan bounding box, tahap pemrosesan antara, label, confidence, dan waktu proses.
- **Webcam (YOLO)**: deteksi real-time dengan bounding box, label, jumlah objek, waktu inferensi, dan FPS.

Metode klasik kartu remi belum termasuk di bagian ini.

## Melatih ulang (opsional, bobot sudah tersedia)

```bash
uv run python -m object_recognition.classic.rps.train
uv run python -m object_recognition.classic.rps.evaluate
uv run python -m object_recognition.yolo.train rps --epochs 30
```

Hasil evaluasi tersimpan di `results/classic/rps/`.

## Tes

```bash
uv run pytest
```
