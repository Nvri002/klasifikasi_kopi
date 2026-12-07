# Klasifikasi Tingkat Roasting Biji Kopi (RGB, HSV, KNN)

Proyek Pengenalan Pola: mengklasifikasikan biji kopi menjadi **light**, **medium**, atau **dark**
dari foto, memakai fitur warna RGB dan HSV dan algoritma K-Nearest Neighbor (KNN).

Mahasiswa: Novri Ferdiansyah (NIM 12450111832), kelas 5E, UIN SUSKA RIAU.

## Isi paket

| Berkas / folder | Keterangan |
|---|---|
| `kopi_knn_lengkap.py` | **Satu berkas berisi seluruh kode**: ekstraksi fitur, analisis lengkap, dan aplikasi GUI |
| `dataset_fitur_kopi_masking.csv` | Hasil ekstraksi fitur (93 foto: R, G, B, H, S, V, Fraksi_Biji, H_sirkular) |
| `hasil/` | Bukti eksekusi: `log_eksekusi.txt`, tabel metrik (`metrik_holdout.csv`, `metrik_cv.csv`), dan 5 gambar grafik |
| `dataset/` | Tempat foto (tidak disertakan, lihat `dataset/BACA_SAYA.txt`) |
| `requirements.txt` | Daftar library |

## Instalasi

```
pip install -r requirements.txt
```

`tkinter` (untuk GUI) sudah ada di Python standar Windows dan macOS. Di Linux: `sudo apt install python3-tk`.

## Cara menjalankan

```
python kopi_knn_lengkap.py                       # membuka aplikasi GUI
python kopi_knn_lengkap.py --analisis            # analisis lengkap (memakai CSV yang sudah ada)
python kopi_knn_lengkap.py --analisis --ulang    # analisis lengkap + ekstrak ulang fitur dari semua foto
python kopi_knn_lengkap.py --ekstrak             # hanya ekstraksi fitur dari foto ke CSV
```

Mode `--analisis` menulis semua keluaran ke folder `hasil/` (log, gambar, tabel metrik).
Mode `--ekstrak` dan `--analisis --ulang` membutuhkan foto di folder `dataset/`.

## Alur kode

1. **Ekstraksi fitur:** foto dibaca (BGR lalu RGB), dihitung HSV, latar putih dibuang dengan mask
   (S < 40 dan V > 170), lalu dirata-ratakan menjadi 6 fitur: R, G, B, H (sirkular), S, V.
2. **Pembagian data:** 80 : 20, stratified, `random_state = 42` (74 latih, 19 uji).
3. **Standarisasi:** z-score dengan parameter dari data latih saja.
4. **KNN:** jarak Euclidean; nilai k dipilih dengan cross validation 5-fold pada data latih.
5. **Evaluasi:** hold-out, cross validation berulang (5-fold x 10, nested), confusion matrix,
   TP/FP/TN/FN, akurasi, presisi, recall, spesifisitas, dan F1-score.

## Hasil utama

| Ukuran | Nilai |
|---|---|
| Akurasi hold-out (19 foto uji) | 100% |
| Akurasi cross validation berulang | 96,0% dengan simpangan baku 3,6 |
| F1-score makro (cross validation) | 0,961 |

Catatan: data uji hanya 19 foto, sehingga akurasi cross validation lebih layak dipercaya.
Keterbatasan (foto belum seragam, kelas difoto pada blok waktu berbeda, label belum divalidasi alat ukur)
dibahas di laporan.
