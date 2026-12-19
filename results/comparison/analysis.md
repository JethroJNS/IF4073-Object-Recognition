# Analisis perbandingan klasik vs YOLO (test set)

Tabel lengkap: `results/comparison/comparison.md` (dibuat oleh `scripts/compare_methods.py`).

| Masalah | Metode | N test | Accuracy | Macro F1 | Waktu (ms/citra) | Gagal |
|---|---|---|---|---|---|---|
| Gunting-Batu-Kertas | Klasik | 69 | 0,5797 | 0,6077 | 10,0 | 7 |
| Gunting-Batu-Kertas | YOLO | 69 | 0,9275 | 0,9346 | 43,7 | 1 |
| Kartu Remi (52 kelas) | Klasik | 520 | 0,9577 | 0,9578 | 305,4 | 0 |
| Kartu Remi (52 kelas) | YOLO | 520 | 1,0000 | 1,0000 | 51,8 | 0 |

## Batasan perbandingan
- Waktu hanya dibandingkan di dalam satu masalah. Hasil RPS diukur di Mac pengembang. Hasil kartu diukur di Windows (20 core CPU), dengan YOLO berjalan pada device `auto` yang tidak tercatat jelasnya. Kedua metode kartu berasal dari perangkat yang sama, tetapi waktu antar-masalah tidak sebanding.
- Waktu mencakup preprocessing dan inferensi/pengenalan, tanpa membaca berkas dan tanpa memuat model.
- Kegagalan dihitung sebagai prediksi salah (E.5). Untuk RPS klasik, 7 kegagalan berupa tidak ada kontur tangan yang lolos filter. Untuk RPS YOLO, 1 kegagalan berupa tidak ada deteksi.
- Setiap metode dievaluasi sekali pada test set. Parameter dipilih di valid: ambang area dan warna kulit untuk RPS klasik, conf dan IoU untuk RPS YOLO.

## Kartu remi: 52 kelas
- YOLO benar pada seluruh 520 citra. Klasik salah pada 22 citra. Dari 22 itu, 14 terjadi karena deteksi kartu yang buruk dan 8 karena deteksi kartu baik tetapi klasifikasi salah (data dari `results/classic_cards/metrics.json`).
- Pada klasik, kesalahan dominan ada di rank dan suit yang mirip, misalnya QS->KS dan 3H->3D.
- Waktu YOLO sekitar 6 kali lebih cepat, tetapi perbedaan perangkat membuat angka ini belum tentu mencerminkan keunggulan algoritma.

## Gunting-batu-kertas: 3 kelas
- YOLO jauh lebih akurat (92,8% vs 58,0%).
- Klasik gagal terutama karena segmentasi warna kulit. Pada citra dataset, wajah sudah dihapus dengan Haar cascade, tetapi baju, lengan, dan latar bernuansa warna kulit masih ikut tersegmentasi. Akibatnya HOG pada siluet tangan sering salah.
- Klasik tercepat (10 ms), karena hanya menjalankan segmentasi, HOG, dan SVM kecil.
- YOLO unggul di test set dataset dengan latar yang bervariasi, dengan biaya waktu sekitar 44 ms. Ketahanan per kondisi (cahaya, jarak, orientasi) belum diuji terpisah.

## Kesimpulan
- YOLO unggul pada kedua masalah, terutama untuk RPS yang latarnya sangat beragam.
- Klasik masih berguna untuk kartu remi, yang latarnya homogen dan bentuk kartu jelas. Di sana klasik mencapai 95,8% dan kesalahannya bisa dijelaskan secara langsung.
- Klasik untuk RPS tidak cukup andal dengan pipeline yang dipakai saat ini. Kalau mau diperbaiki, prioritasnya adalah segmentasi tangan, bukan pemilihan classifier.
