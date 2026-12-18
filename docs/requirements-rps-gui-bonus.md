# Requirements: RPS Klasik, GUI, dan Bonus Real-Time

Cakupan bagian ini: (1) pengenalan gestur batu-gunting-kertas dengan metode klasik (PDF bagian B), (2) GUI terpadu (PDF A.6, A.7), (3) bonus real-time YOLO untuk kedua masalah (PDF bagian F). Bagian YOLO fine-tuning (D) dan kartu klasik (C) dikerjakan anggota lain dan hanya disentuh di sini sebagai antarmuka.

Sumber: `Tugas 4 IF4073 Pemrosesan Citra Digital.pdf`. Nomor pasal dalam kurung merujuk ke PDF.

---

## 1. Batasan umum (berlaku untuk semua bagian)

- R-G1. Python saja; dependensi dikelola `uv` (`pyproject.toml` + `uv.lock`). (A.1)
- R-G2. Metode klasik tidak boleh memakai model deep learning. Klasifier klasik (SVM, KNN) boleh. (A.4)
- R-G3. Data eksternal tidak boleh dipakai untuk training atau pemilihan parameter. (E.3)
- R-G4. Pembagian split tidak boleh diubah. Train untuk melatih/membangun model dan fitur. Valid hanya untuk memilih metode dan parameter. Test hanya untuk evaluasi akhir. (E.2)
- R-G5. Augmentasi hanya pada train. (E.2)
- R-G6. Saat inferensi, program hanya menerima citra. Nama berkas, urutan, label, dan bbox test tidak boleh memengaruhi prediksi. (E.3)
- R-G7. Program harus jalan tanpa training ulang: artefak (SVM, scaler, parameter, bobot YOLO) disimpan di `models/` atau tautan unduhan. (Repo 1)

## 2. Pengenalan RPS dengan metode klasik (bagian B)

### 2.1 Input dan output
- R-B1. Input: satu citra berisi satu gestur tangan yang jelas. Harus bisa memproses latar seperti pada dataset (ruangan, orang di latar, dll.). (B.1)
- R-B2. Output: label dari {rock, scissors, paper} (B.2). Untuk GUI, output juga berupa skor/confidence dan waktu proses (A.6).
- R-B3. Output visual: citra masukan, hasil pemrosesan antara yang relevan (mask segmentasi, kontur/bbox tangan, visualisasi fitur), dan label (B.4).

### 2.2 Pipeline yang diusulkan (keputusan awal, bisa diubah setelah eksperimen valid)
1. Preprocessing: resize ke ukuran tetap, konversi warna, denoising ringan.
2. Segmentasi tangan dari latar: threshold warna kulit (mis. YCrCb atau HSV) dan/atau morfologi. Ambil kontour terbesar sebagai tangan.
3. Crop tangan dari mask, resize ke ukuran tetap (mis. 128x128).
4. Ekstraksi fitur: HOG (utama). Opsional: fitur jumlah jari dari convexity defects sebagai pembanding.
5. Klasifikasi: SVM linear/RBF (scikit-learn) dilatih di train. Hyperparameter (C, gamma, parameter segmentasi) dipilih di valid.
6. Evaluasi tunggal pada test.

Alasan pemilihan (untuk laporan): gestur RPS berbeda pada bentuk kontur dan jumlah jari, sehingga HOG dan fitur kontur cocok. Metode ini ringan dan bisa berjalan real-time.

### 2.3 Persyaratan fungsional
- R-B4. Segmentasi harus menghasilkan mask yang dapat ditampilkan di GUI.
- R-B5. Parameter segmentasi dan classifier disimpan dalam file konfigurasi (`configs/`) atau artefak (`models/classic/rps/`), bukan hardcoded tersebar.
- R-B6. Fungsi inferensi: `predict(image) -> hasil` (lihat bagian 4).
- R-B7. Skrip training/tuning terpisah dari inferensi, dan hanya membaca train (fit) serta valid (pilih parameter).

### 2.4 Pengujian (bagian B dan E)
- R-B8. Uji pada 69 citra test RPS (23 per kelas).
- R-B9. Hitung accuracy, macro F1 (3 kelas), dan confusion matrix 3x3. Satu prediksi per citra. Jika tidak ada tangan terdeteksi, dihitung salah (E.5).
- R-B10. Ukur waktu proses per citra (preprocessing + inferensi, tanpa load model dan training), dengan prosedur yang sama untuk klasik dan YOLO (E.3 Metrik).
- R-B11. Tampilkan contoh benar dan salah beserta analisis faktor penyebab (B.Pengujian.2). Contoh salah harus dianalisis: segmentasi gagal, latar mirip warna kulit, pencahayaan, gestur ambigu.
- R-B12. Uji tambahan dengan foto sendiri (cahaya, orientasi, jarak, latar, blur) dilaporkan terpisah dari hasil dataset (E.4). Minimal disiapkan folder dan skrip evaluasinya.

## 3. GUI terpadu (A.6, A.7, bagian laporan 5a)

- R-U1. Library: Tkinter atau PySide6 (dipilih satu, dicatat di laporan). Rekomendasi PySide6 agar mudah menampilkan gambar dan membuat tombol/layout rapi.
- R-U2. Fitur utama:
  - Buka citra (file dialog). Tampilkan citra masukan.
  - Pilih masalah: RPS atau kartu.
  - Pilih metode: klasik atau YOLO.
  - Tombol "Kenali". Tampilkan hasil: label, confidence (YOLO), dan waktu proses dalam ms.
  - Tampilkan hasil antara: mask, kontur, visualisasi fitur (untuk klasik). Untuk YOLO, tampilkan bbox dan label di citra.
- R-U3. Tab atau panel untuk bonus real-time (webcam), jika bonus dikerjakan (lihat bagian 5).
- R-U4. Error handling: file tidak bisa dibuka, model belum ada, atau tidak ada tangan terdeteksi harus menampilkan pesan yang jelas, bukan crash.
- R-U5. GUI tidak memuat logika pemrosesan citra. Logika ada di modul (`src/object_recognition/classic/rps`, `yolo`, `common`). GUI hanya memanggil antarmuka (bagian 4).
- R-U6. Ada satu entry point, misalnya `uv run object-recognition` atau `uv run python -m object_recognition.gui`. Dicantumkan di README.
- R-U7. Screenshot GUI dan alur penggunaan dimasukkan ke laporan (5a).

## 4. Antarmuka yang disepakati dengan anggota lain

Supaya GUI bisa memanggil kedua metode dan kedua masalah dengan cara yang sama:

```python
@dataclass
class Result:
    label: str                 # rock / paper / scissors / kode kartu, mis. "AH"
    confidence: float | None   # None untuk klasik jika tidak ada skor
    time_ms: float             # preprocessing + inferensi
    boxes: list[Box]           # kosong untuk RPS klasik; bbox untuk YOLO/kartu
    intermediates: dict[str, np.ndarray]  # mask, kontur, visualisasi untuk GUI

def predict(image: np.ndarray) -> Result: ...
```

- R-I1. Setiap metode/masalah menyediakan `predict(image) -> Result` dengan bentuk di atas. Usulkan ini ke anggota lain sebelum coding.
- R-I2. Untuk YOLO, `predict` memakai threshold confidence dan IoU dari konfigurasi. Satu prediksi per citra untuk accuracy diambil dari confidence tertinggi (E.5), tetapi GUI boleh menampilkan semua bbox.

## 5. Bonus real-time (bagian F)

Penting: bonus dihitung hanya jika seluruh bonus diimplementasikan untuk kedua masalah (F.6). Bonus ini memakai YOLO (F: "berbasis YOLO"), jadi harus disepakati dengan anggota yang mengerjakan YOLO.

- R-R1. Input: webcam (OpenCV `VideoCapture`). Hasil ditampilkan di jendela GUI.
- R-R2. Untuk RPS: bounding box, label gestur, dan confidence per frame (F.1, F.3).
- R-R3. Untuk kartu: bounding box pada seluruh kartu di frame, label kelas kartu, dan confidence (F.2, F.3).
- R-R4. Tampilkan FPS. Perlu untuk analisis real-time dan bukti bahwa program berjalan real-time.
- R-R5. Pengujian pada berbagai kondisi: cahaya, orientasi, jarak, latar, gerakan (F.4). Dokumentasi berupa video/screenshot.
- R-R6. Analisis kapan model gagal deteksi atau salah klasifikasi untuk masing-masing masalah (F.5).
- R-R7. Jika waktu tidak cukup, prioritas: RPS real-time dulu (lebih sederhana), baru kartu. Tetapi bonus baru dihitung jika keduanya selesai. Perlu dikonfirmasi ke tim apakah bonus dikejar.

## 6. Kriteria selesai (Definition of Done)

- [ ] `uv sync` dan `uv run ...` menjalankan GUI tanpa error di mesin lain.
- [ ] Klasik RPS: accuracy, macro F1, confusion matrix, dan waktu pada 69 citra test tercatat di `results/`.
- [ ] Contoh benar dan salah (minimal beberapa) beserta analisisnya tersedia untuk laporan.
- [ ] GUI memilih masalah dan metode, menampilkan hasil antara, label, dan waktu.
- [ ] Artefak inferensi RPS ada di repo atau tautan yang bisa diakses asisten.
- [ ] Bagian laporan yang menjadi tanggung jawab: 5a (GUI), 5b (klasik RPS), 5e (real-time jika ada), 6a, 6b, 6e (real-time jika ada), 6f.
- [ ] Bonus: real-time RPS dan kartu, dengan dokumentasi kondisi uji dan analisis kegagalan (hanya jika seluruhnya selesai).

## 7. Di luar cakupan (bagian ini)

- Fine-tuning YOLO dan evaluasi mAP (bagian D, E.4): anggota lain.
- Metode klasik kartu (bagian C): anggota lain.
- Pembagian dan pembuatan dataset: sudah disediakan asisten, tidak dibagi ulang.

## 8. Keputusan yang perlu dikonfirmasi tim

1. Pakai PySide6 atau Tkinter untuk GUI?
2. Disepakati antarmuka `predict(image) -> Result` (bagian 4)?
3. Siapa yang mengerjakan bonus YOLO real-time: kamu, anggota lain, atau dibagi?
4. Apakah bonus dikejar, mengingat waktu sekitar 2 hari?
