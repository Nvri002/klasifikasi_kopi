"""
KLASIFIKASI TINGKAT ROASTING BIJI KOPI (light / medium / dark)
Fitur warna RGB dan HSV + algoritma K-Nearest Neighbor (KNN)

SATU BERKAS BERISI SELURUH KODE PROYEK:
  - Ekstraksi fitur : foto -> RGB, HSV -> masking latar putih -> rata-rata (6 fitur per foto) -> CSV
  - Analisis lengkap: ringkasan data, hold-out 80:20, cross validation berulang (nested),
                      TP/FP/TN/FN dan lima metrik, perbandingan set fitur, gambar, dan log
  - Aplikasi GUI    : prediksi satu foto (foto asli, hasil masking, fitur, tebakan KNN dan tetangga terdekat)
                      serta evaluasi model

Cara menjalankan (letakkan berkas ini sejajar dengan folder 'dataset'):
    python kopi_knn_lengkap.py                       -> membuka aplikasi GUI
    python kopi_knn_lengkap.py --analisis            -> analisis lengkap (memakai CSV yang ada)
    python kopi_knn_lengkap.py --analisis --ulang    -> analisis lengkap, ekstrak ulang fitur dari semua foto
    python kopi_knn_lengkap.py --ekstrak             -> hanya ekstraksi fitur dari foto ke CSV

Struktur folder dataset:
    dataset/light/...jpg   dataset/medium/...jpg   dataset/dark/...jpg
    (sub-folder di dalamnya, mis. dataset/dark/Dark/, otomatis ikut dibaca)

Library: pip install opencv-python numpy pandas scikit-learn matplotlib
(tkinter sudah termasuk di Python standar Windows dan macOS; di Linux: sudo apt install python3-tk)
"""
import os
import sys
import base64
import queue
import threading
import tkinter as tk
from collections import Counter
from tkinter import ttk, filedialog, messagebox
import warnings
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, GridSearchCV, StratifiedKFold,
                                     RepeatedStratifiedKFold)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

warnings.filterwarnings('ignore')

# ============================================================
# PENGATURAN
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_DATASET = os.path.join(BASE_DIR, 'dataset')
FILE_CSV = os.path.join(BASE_DIR, 'dataset_fitur_kopi_masking.csv')
FOLDER_HASIL = os.path.join(BASE_DIR, 'hasil')

EKSTENSI_GAMBAR = ('.png', '.jpg', '.jpeg')
KELAS = ['light', 'medium', 'dark']

# Masking: piksel LATAR PUTIH = Saturation rendah DAN Value tinggi (skala OpenCV 0-255)
BATAS_S_MAKS = 40
BATAS_V_MIN = 170

# Fitur yang dipakai untuk model utama (rata-rata R, G, B, H sirkular, S, V)
FITUR_UTAMA = ['R', 'G', 'B', 'H_sirkular', 'S', 'V']
FITUR = FITUR_UTAMA

# Pembagian data dan evaluasi
TEST_SIZE = 0.2              # 80 : 20
RANDOM_STATE = 42            # seed tetap agar hasil bisa diulang
KANDIDAT_K = [1, 3, 5, 7, 9, 11, 13, 15]
N_LIPATAN = 5                # K-fold
N_ULANG = 10                 # jumlah ulangan cross validation



UKURAN_PRATINJAU = 420  # sisi terpanjang gambar pratinjau pada GUI (piksel)
WARNA_KELAS = {'light': ('#E0A15E', '#2B1D14'), 'medium': ('#8F4A12', '#FFFFFF'), 'dark': ('#2B1D14', '#FFFFFF')}


class Catat:
    """Menulis keluaran ke layar dan ke berkas log sekaligus (untuk lampiran laporan)."""
    def __init__(self, path):
        self.layar = sys.stdout
        self.berkas = open(path, 'w', encoding='utf-8')

    def write(self, teks):
        self.layar.write(teks)
        self.berkas.write(teks)

    def flush(self):
        self.layar.flush()
        self.berkas.flush()



def judul(teks):
    print('\n' + '=' * 70)
    print(teks)
    print('=' * 70)



def hitung_metrik_per_kelas(cm, nama_kelas):
    """
    Dari confusion matrix (baris = kelas asli, kolom = prediksi) hitung, untuk SETIAP kelas
    dengan cara satu-lawan-semua (one-vs-rest):
        TP = prediksi kelas itu dan memang kelas itu
        FP = diprediksi kelas itu, padahal kelas lain
        TN = bukan kelas itu dan diprediksi bukan kelas itu
        FN = kelas itu, tetapi diprediksi kelas lain
    lalu lima metrik:
        Akurasi      = (TP + TN) / (TP + FP + TN + FN)
        Presisi      = TP / (TP + FP)
        Recall       = TP / (TP + FN)
        Spesifisitas = TN / (TN + FP)
        F1-score     = 2 x Presisi x Recall / (Presisi + Recall)
    """
    total = cm.sum()
    baris = []
    for i, k in enumerate(nama_kelas):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        presisi = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        spesifisitas = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * presisi * recall / (presisi + recall) if (presisi + recall) else 0.0
        baris.append({'Kelas': k, 'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
                      'Akurasi': (tp + tn) / total, 'Presisi': presisi, 'Recall': recall,
                      'Spesifisitas': spesifisitas, 'F1': f1})
    tabel = pd.DataFrame(baris).set_index('Kelas')
    rata = tabel[['Akurasi', 'Presisi', 'Recall', 'Spesifisitas', 'F1']].mean()
    akurasi_total = np.trace(cm) / total       # akurasi keseluruhan = jumlah diagonal / total
    return tabel, rata, akurasi_total


def cetak_metrik(cm, judul_tabel):
    tabel, rata, akurasi_total = hitung_metrik_per_kelas(cm, KELAS)
    print(f'\n--- {judul_tabel} ---')
    print('TP, FP, TN, FN per kelas (satu-lawan-semua):')
    print(tabel[['TP', 'FP', 'TN', 'FN']].to_string())
    print('\nLima metrik per kelas:')
    print(tabel[['Akurasi', 'Presisi', 'Recall', 'Spesifisitas', 'F1']].round(3).to_string())
    print('\nRata-rata makro:', {k: round(v, 3) for k, v in rata.items()})
    print(f'Akurasi keseluruhan (jumlah diagonal / total): {akurasi_total:.3f}')
    nama = 'metrik_' + judul_tabel.split()[0].lower() + '.csv'
    tabel.round(4).to_csv(os.path.join(FOLDER_HASIL, nama))

# ============================================================
# EKSTRAKSI FITUR
# ============================================================
def cari_gambar(folder):
    """Cari semua gambar di folder, termasuk sub-folder."""
    hasil = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(EKSTENSI_GAMBAR):
                hasil.append(os.path.join(root, f))
    return hasil


def buat_mask_biji(image_hsv):
    """Mask biji kopi: True = piksel biji, False = piksel latar putih."""
    S = image_hsv[:, :, 1]
    V = image_hsv[:, :, 2]
    latar = (S < BATAS_S_MAKS) & (V > BATAS_V_MIN)
    return ~latar


def rata_rata_hue_sirkular(h_opencv):
    """
    Rata-rata Hue untuk sudut melingkar.
    Hue OpenCV 0-179 mewakili 0-358 derajat, jadi dikali 2 dulu, dirata-rata
    lewat sin dan cos, lalu dikembalikan ke skala OpenCV (dibagi 2).
    """
    sudut = np.deg2rad(h_opencv.astype(np.float64) * 2)
    rata = np.arctan2(np.sin(sudut).mean(), np.cos(sudut).mean())
    return (np.rad2deg(rata) % 360) / 2



def ekstrak_satu_foto(path_gambar):
    """Foto -> dictionary fitur. Mengembalikan None jika foto gagal dibaca."""
    image_bgr = cv2.imread(path_gambar)               # OpenCV membaca urutan B, G, R
    if image_bgr is None:
        return None
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)   # H 0-179, S 0-255, V 0-255

    mask = buat_mask_biji(image_hsv)
    jumlah_biji = int(mask.sum())
    if jumlah_biji == 0:
        return None

    h_biji = image_hsv[:, :, 0][mask]
    return {
        'R': np.mean(image_rgb[:, :, 0][mask]),
        'G': np.mean(image_rgb[:, :, 1][mask]),
        'B': np.mean(image_rgb[:, :, 2][mask]),
        'H': np.mean(h_biji),                              # rata-rata biasa (bisa menyesatkan)
        'S': np.mean(image_hsv[:, :, 1][mask]),
        'V': np.mean(image_hsv[:, :, 2][mask]),
        'Fraksi_Biji': jumlah_biji / mask.size,            # pemeriksa masking, bukan fitur
        'H_sirkular': rata_rata_hue_sirkular(h_biji),      # rata-rata Hue yang benar
    }


def ekstrak_dataset():
    baris = []
    for kelas in KELAS:
        path_kelas = os.path.join(FOLDER_DATASET, kelas)
        if not os.path.exists(path_kelas):
            print(f"Folder '{kelas}' tidak ditemukan! Lewati...")
            continue
        daftar = cari_gambar(path_kelas)
        print(f"--- Mengekstrak kelas: {kelas.upper()} ({len(daftar)} gambar) ---")
        for path in daftar:
            fitur = ekstrak_satu_foto(path)
            if fitur is None:
                print(f"  [Peringatan] Foto dilewati: {os.path.basename(path)}")
                continue
            baris.append({'Nama_File': os.path.basename(path), 'Label': kelas, **fitur})
    df = pd.DataFrame(baris)
    df.to_csv(FILE_CSV, index=False)
    print(f"\nSELESAI! {len(df)} foto berhasil diproses. Disimpan: {FILE_CSV}")
    return df




# ============================================================
# ANALISIS LENGKAP (tanpa GUI): ekstraksi -> hold-out -> cross validation -> perbandingan fitur -> gambar
# ============================================================
def jalankan_analisis(ulang_ekstraksi=False):
    os.makedirs(FOLDER_HASIL, exist_ok=True)
    layar_awal = sys.stdout
    sys.stdout = Catat(os.path.join(FOLDER_HASIL, 'log_eksekusi.txt'))
    try:
        judul('BAGIAN 1. EKSTRAKSI FITUR')
        if ulang_ekstraksi or not os.path.exists(FILE_CSV):
            df = ekstrak_dataset()
        else:
            df = pd.read_csv(FILE_CSV)
            print(f"Memakai CSV yang sudah ada: {FILE_CSV} ({len(df)} foto). "
                  "Jalankan dengan --ulang untuk mengekstrak ulang dari foto.")

        # ============================================================
        # BAGIAN 2. RINGKASAN DATA PER KELAS
        # ============================================================
        judul('BAGIAN 2. RINGKASAN DATA')
        print('Jumlah foto per kelas:', df['Label'].value_counts().reindex(KELAS).to_dict())
        kolom_ringkas = ['R', 'G', 'B', 'H', 'H_sirkular', 'S', 'V', 'Fraksi_Biji']
        print('\nRata-rata per kelas:')
        print(df.groupby('Label')[kolom_ringkas].mean().round(2).loc[KELAS].to_string())
        print('\nSimpangan baku per kelas:')
        print(df.groupby('Label')[kolom_ringkas].std().round(2).loc[KELAS].to_string())

        X = df[FITUR_UTAMA]
        y = df['Label']
        pipeline = make_pipeline(StandardScaler(), KNeighborsClassifier())
        grid_k = {'kneighborsclassifier__n_neighbors': KANDIDAT_K}
        cv_dalam = StratifiedKFold(n_splits=N_LIPATAN, shuffle=True, random_state=RANDOM_STATE)

        # ============================================================
        # BAGIAN 3. HOLD-OUT 80:20
        # ============================================================
        judul('BAGIAN 3. HOLD-OUT 80:20 (DATA LATIH DAN DATA UJI)')
        X_latih, X_uji, y_latih, y_uji = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
        print(f"Data latih: {len(X_latih)} foto | {y_latih.value_counts().reindex(KELAS).to_dict()}")
        print(f"Data uji  : {len(X_uji)} foto | {y_uji.value_counts().reindex(KELAS).to_dict()}")

        # Pemilihan k hanya dari data latih (scaler ada di dalam pipeline -> tidak ada kebocoran)
        pencarian = GridSearchCV(pipeline, grid_k, cv=cv_dalam, scoring='accuracy').fit(X_latih, y_latih)
        k_terbaik = pencarian.best_params_['kneighborsclassifier__n_neighbors']
        akurasi_per_k = pencarian.cv_results_['mean_test_score'] * 100
        print(f"\nAkurasi CV {N_LIPATAN}-fold pada data latih untuk tiap k:")
        for k, a in zip(KANDIDAT_K, akurasi_per_k):
            print(f"  k = {k:2d} -> {a:5.1f}%" + ("   <-- dipilih" if k == k_terbaik else ""))

        model = pencarian.best_estimator_
        y_prediksi = model.predict(X_uji)
        print(f"\n--- Hasil pada data uji (k = {k_terbaik}) ---")
        print(f"Akurasi: {accuracy_score(y_uji, y_prediksi) * 100:.1f}%  "
              f"({int((y_prediksi == y_uji).sum())} benar dari {len(y_uji)} foto)\n")
        print(classification_report(y_uji, y_prediksi, labels=KELAS, digits=3))
        cm_holdout = confusion_matrix(y_uji, y_prediksi, labels=KELAS)
        print('Confusion matrix hold-out (baris = kelas asli, kolom = prediksi):')
        print(pd.DataFrame(cm_holdout, index=KELAS, columns=KELAS).to_string())
        cetak_metrik(cm_holdout, 'holdout (data uji, 19 foto)')

        # ============================================================
        # BAGIAN 4. CROSS VALIDATION BERULANG (NESTED) PADA SELURUH DATA
        # ============================================================
        judul(f'BAGIAN 4. CROSS VALIDATION BERULANG ({N_LIPATAN}-fold x {N_ULANG} ulangan)')
        print('Pemilihan k dilakukan di dalam setiap lipatan latih (nested), jadi lipatan uji\n'
              'tidak ikut menentukan hyperparameter.\n')
        cv_luar = RepeatedStratifiedKFold(n_splits=N_LIPATAN, n_repeats=N_ULANG, random_state=RANDOM_STATE)

        n = len(df)
        kali_salah = np.zeros(n)
        kali_uji = np.zeros(n)
        semua_asli, semua_prediksi, akurasi_lipatan, k_dipilih = [], [], [], []
        X_np, y_np = X.values, y.values
        for idx_latih, idx_uji in cv_luar.split(X_np, y_np):
            gs = GridSearchCV(pipeline, grid_k, cv=cv_dalam).fit(X_np[idx_latih], y_np[idx_latih])
            p = gs.predict(X_np[idx_uji])
            k_dipilih.append(gs.best_params_['kneighborsclassifier__n_neighbors'])
            akurasi_lipatan.append(accuracy_score(y_np[idx_uji], p))
            kali_salah[idx_uji] += (p != y_np[idx_uji])
            kali_uji[idx_uji] += 1
            semua_asli += list(y_np[idx_uji])
            semua_prediksi += list(p)

        print(f"Akurasi rata-rata: {np.mean(akurasi_lipatan) * 100:.1f}% "
              f"(simpangan baku {np.std(akurasi_lipatan) * 100:.1f})")
        print('Nilai k yang terpilih (jumlah lipatan):',
              pd.Series(k_dipilih).value_counts().sort_index().to_dict())
        print('\nLaporan klasifikasi gabungan semua prediksi CV:')
        print(classification_report(semua_asli, semua_prediksi, labels=KELAS, digits=3))
        cm_cv = confusion_matrix(semua_asli, semua_prediksi, labels=KELAS)
        print(f'Confusion matrix CV (jumlah dari {N_ULANG} ulangan):')
        print(pd.DataFrame(cm_cv, index=KELAS, columns=KELAS).to_string())
        cetak_metrik(cm_cv, 'cv (cross validation berulang, gabungan semua prediksi)')

        df['Laju_Salah'] = kali_salah / kali_uji
        pernah_salah = df[df['Laju_Salah'] > 0].sort_values('Laju_Salah', ascending=False)
        print(f"\nFoto yang pernah salah: {len(pernah_salah)} dari {n} "
              f"(selalu salah: {int((df['Laju_Salah'] >= 1.0).sum())})")
        print(pernah_salah[['Nama_File', 'Label', 'R', 'S', 'V', 'Laju_Salah']].round(2).to_string(index=False))

        # ============================================================
        # BAGIAN 5. PERBANDINGAN SET FITUR (NESTED CROSS VALIDATION)
        # ============================================================
        judul('BAGIAN 5. PERBANDINGAN SET FITUR')
        set_fitur = {
            'S dan V': ['S', 'V'],
            'HSV (H sirkular, S, V)': ['H_sirkular', 'S', 'V'],
            'Tanpa H (R, G, B, S, V)': ['R', 'G', 'B', 'S', 'V'],
            '6 fitur (H biasa)': ['R', 'G', 'B', 'H', 'S', 'V'],
            '6 fitur (H sirkular)': ['R', 'G', 'B', 'H_sirkular', 'S', 'V'],
            'RGB saja': ['R', 'G', 'B'],
        }
        hasil_set = []
        for nama, kolom in set_fitur.items():
            Xs = df[kolom].values
            akurasi = []
            for idx_latih, idx_uji in cv_luar.split(Xs, y_np):
                gs = GridSearchCV(pipeline, grid_k, cv=cv_dalam).fit(Xs[idx_latih], y_np[idx_latih])
                akurasi.append(accuracy_score(y_np[idx_uji], gs.predict(Xs[idx_uji])))
            hasil_set.append((nama, np.mean(akurasi) * 100, np.std(akurasi) * 100))
            print(f"  {nama:26s} akurasi {np.mean(akurasi) * 100:5.1f}% (simpangan baku {np.std(akurasi) * 100:.1f})")
        hasil_set.sort(key=lambda t: -t[1])

        # ============================================================
        # BAGIAN 6. GAMBAR
        # ============================================================
        judul('BAGIAN 6. GAMBAR')
        warna = {'light': '#E0A15E', 'medium': '#8F4A12', 'dark': '#2B1D14'}


        def simpan(nama):
            plt.tight_layout()
            plt.savefig(os.path.join(FOLDER_HASIL, nama), dpi=160)
            plt.close()
            print('Disimpan:', os.path.join('hasil', nama))


        # 6.1 Sebaran S dan V
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        for k in KELAS:
            d = df[df['Label'] == k]
            ax.scatter(d['S'], d['V'], c=warna[k], label=k, s=42, edgecolor='white', linewidth=.6)
        salah = df[df['Laju_Salah'] >= 1.0]
        ax.scatter(salah['S'], salah['V'], facecolors='none', edgecolors='red', s=150,
                   linewidths=1.6, label='selalu salah (CV)')
        ax.set_xlabel('Rata-rata S (Saturation)')
        ax.set_ylabel('Rata-rata V (Value)')
        ax.set_title('Sebaran foto pada fitur S dan V')
        ax.legend()
        ax.grid(alpha=.3)
        simpan('gambar_sebaran_SV.png')

        # 6.2 Akurasi per k pada data latih
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(KANDIDAT_K, akurasi_per_k, marker='o', color='#8F4A12')
        ax.set_xticks(KANDIDAT_K)
        ax.set_xlabel('Nilai k')
        ax.set_ylabel(f'Akurasi CV {N_LIPATAN}-fold pada data latih (%)')
        ax.set_title('Pemilihan k pada data latih')
        ax.grid(alpha=.3)
        simpan('gambar_akurasi_k.png')

        # 6.3 Akurasi per set fitur
        fig, ax = plt.subplots(figsize=(8, 4.8))
        nama_set = [t[0].replace(' (', '\n(') for t in hasil_set]
        ax.bar(nama_set, [t[1] for t in hasil_set], yerr=[t[2] for t in hasil_set],
               capsize=5, color='#8F4A12')
        ax.set_ylim(85, 102)
        ax.set_ylabel('Akurasi CV (%)')
        ax.set_title(f'Akurasi KNN per set fitur ({N_LIPATAN}-fold x {N_ULANG} ulangan)')
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(axis='y', alpha=.3)
        simpan('gambar_akurasi_fitur.png')


        # 6.4 Confusion matrix
        def gambar_cm(cm, judul_gambar, nama_berkas):
            fig, ax = plt.subplots(figsize=(5.2, 4.6))
            ax.imshow(cm, cmap='YlOrBr')
            ax.set_xticks(range(3)); ax.set_xticklabels(KELAS)
            ax.set_yticks(range(3)); ax.set_yticklabels(KELAS)
            ax.set_xlabel('Prediksi'); ax.set_ylabel('Kelas asli')
            ax.set_title(judul_gambar)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=13,
                            color='white' if cm[i, j] > cm.max() / 2 else 'black')
            simpan(nama_berkas)


        gambar_cm(cm_cv, f'Confusion Matrix (CV, total {N_ULANG} ulangan)', 'gambar_confusion_matrix_cv.png')
        gambar_cm(cm_holdout, f'Confusion Matrix hold-out (k={k_terbaik})', 'gambar_confusion_matrix_holdout.png')

        judul('SELESAI')
        print('Log lengkap tersimpan di: hasil/log_eksekusi.txt')
    finally:
        sys.stdout.berkas.close()
        sys.stdout = layar_awal


def ke_data_png(image_bgr):
    """Gambar BGR -> teks base64 PNG agar bisa ditampilkan tkinter tanpa library tambahan."""
    ok, buf = cv2.imencode('.png', image_bgr)
    return base64.b64encode(buf).decode('ascii')


def ekstrak_dari_foto(path):
    """Foto -> (fitur, fraksi biji, pratinjau asli, pratinjau masking). Dijalankan di thread latar."""
    image_bgr = cv2.imread(path)
    if image_bgr is None:
        raise ValueError('Foto tidak bisa dibaca. Pastikan berkas berformat JPG atau PNG.')
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    mask = buat_mask_biji(image_hsv)
    jumlah_biji = int(mask.sum())
    if jumlah_biji == 0:
        raise ValueError('Tidak ada piksel biji yang terdeteksi. Pastikan biji difoto di atas latar putih.')
    fitur = {
        'R': float(np.mean(image_rgb[:, :, 0][mask])),
        'G': float(np.mean(image_rgb[:, :, 1][mask])),
        'B': float(np.mean(image_rgb[:, :, 2][mask])),
        'H_sirkular': float(rata_rata_hue_sirkular(image_hsv[:, :, 0][mask])),
        'S': float(np.mean(image_hsv[:, :, 1][mask])),
        'V': float(np.mean(image_hsv[:, :, 2][mask])),
    }
    # pratinjau kecil
    tinggi, lebar = image_bgr.shape[:2]
    skala = UKURAN_PRATINJAU / max(tinggi, lebar)
    ukuran = (int(lebar * skala), int(tinggi * skala))
    kecil = cv2.resize(image_bgr, ukuran, interpolation=cv2.INTER_AREA)
    mask_kecil = cv2.resize(mask.astype(np.uint8), ukuran, interpolation=cv2.INTER_NEAREST).astype(bool)
    hasil_mask = kecil.copy()
    hasil_mask[~mask_kecil] = (0, 255, 0)      # latar yang dibuang diwarnai hijau
    return fitur, jumlah_biji / mask.size, ke_data_png(kecil), ke_data_png(hasil_mask), (tinggi, lebar)


# ============================================================
# MODEL KNN (pembagian data sama dengan klasifikasi_kopi_lengkap.py)
# ============================================================
class ModelKNN:
    def __init__(self, file_csv):
        if not os.path.exists(file_csv):
            raise FileNotFoundError(
                f'Berkas {os.path.basename(file_csv)} tidak ditemukan di folder aplikasi.\n'
                'Jalankan dulu klasifikasi_kopi_lengkap.py (atau ekstraksi_masking.py) untuk membuatnya.')
        self.df = pd.read_csv(file_csv)
        X, y = self.df[FITUR], self.df['Label']
        self.X_latih, self.X_uji, self.y_latih, self.y_uji = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
        self.nama_latih = self.df.loc[self.X_latih.index, 'Nama_File'].tolist()
        self.nama_uji = set(self.df.loc[self.X_uji.index, 'Nama_File'])
        self.label_latih = self.y_latih.values
        self.scaler = StandardScaler().fit(self.X_latih)      # parameter hanya dari data latih
        self.Z_latih = self.scaler.transform(self.X_latih)

    def knn(self, k):
        return KNeighborsClassifier(n_neighbors=k).fit(self.Z_latih, self.label_latih)

    def z_score(self, fitur):
        return self.scaler.transform(pd.DataFrame([[fitur[f] for f in FITUR]], columns=FITUR))[0]

    def prediksi(self, fitur, k):
        z = self.z_score(fitur).reshape(1, -1)
        knn = self.knn(k)
        n_tampil = min(max(k, 5), len(self.Z_latih))
        jarak, idx = knn.kneighbors(z, n_neighbors=n_tampil)
        tetangga = [(self.nama_latih[i], self.label_latih[i], float(j)) for i, j in zip(idx[0], jarak[0])]
        suara = Counter(self.label_latih[idx[0][:k]])
        return knn.predict(z)[0], suara, tetangga

    def evaluasi_holdout(self, k):
        pred = self.knn(k).predict(self.scaler.transform(self.X_uji))
        return confusion_matrix(self.y_uji, pred, labels=KELAS)

    def evaluasi_cv(self):
        X, y = self.df[FITUR].values, self.df['Label'].values
        pipa = make_pipeline(StandardScaler(), KNeighborsClassifier())
        grid = {'kneighborsclassifier__n_neighbors': KANDIDAT_K}
        dalam = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
        luar = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
        asli, prediksi, akurasi = [], [], []
        for tr, te in luar.split(X, y):
            gs = GridSearchCV(pipa, grid, cv=dalam).fit(X[tr], y[tr])
            p = gs.predict(X[te])
            akurasi.append(accuracy_score(y[te], p)); asli += list(y[te]); prediksi += list(p)
        return confusion_matrix(asli, prediksi, labels=KELAS), np.mean(akurasi) * 100, np.std(akurasi) * 100


def metrik_per_kelas(cm):
    """TP, FP, TN, FN dan lima metrik per kelas (memakai hitung_metrik_per_kelas)."""
    tabel, _, akurasi_total = hitung_metrik_per_kelas(cm, KELAS)
    return tabel, akurasi_total


def teks_evaluasi(cm, judul):
    tabel, akurasi = metrik_per_kelas(cm)
    cm_df = pd.DataFrame(cm, index=KELAS, columns=KELAS)
    makro = tabel[['Akurasi', 'Presisi', 'Recall', 'Spesifisitas', 'F1']].mean()
    return (f'{judul}\n{"=" * 74}\n\nConfusion matrix (baris = kelas asli, kolom = prediksi):\n{cm_df.to_string()}\n\n'
            f'TP, FP, TN, FN per kelas (satu-lawan-semua):\n{tabel[["TP", "FP", "TN", "FN"]].to_string()}\n\n'
            f'Lima metrik per kelas:\n{tabel[["Akurasi", "Presisi", "Recall", "Spesifisitas", "F1"]].round(3).to_string()}\n\n'
            f'Rata-rata makro: Akurasi {makro["Akurasi"]:.3f} | Presisi {makro["Presisi"]:.3f} | Recall {makro["Recall"]:.3f} | '
            f'Spesifisitas {makro["Spesifisitas"]:.3f} | F1 {makro["F1"]:.3f}\n'
            f'Akurasi keseluruhan (jumlah diagonal / total): {akurasi:.3f}\n')


# ============================================================
# TAMPILAN (GUI)
# ============================================================
class Aplikasi:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.fitur = None
        self.nama_foto = ''
        self.gambar = {}          # simpan referensi PhotoImage agar tidak dihapus
        root.title('Klasifikasi Tingkat Roasting Kopi (KNN, fitur warna RGB dan HSV)')
        root.geometry('1220x840')
        root.minsize(1100, 760)
        self.var_k = tk.StringVar(value='1')
        self.var_status = tk.StringVar(value='Pilih foto biji kopi (di atas latar putih) untuk memulai.')

        notebook = ttk.Notebook(root)
        self.notebook = notebook
        notebook.pack(fill='both', expand=True, padx=8, pady=8)
        self.tab_prediksi = ttk.Frame(notebook)
        self.tab_evaluasi = ttk.Frame(notebook)
        notebook.add(self.tab_prediksi, text='  Prediksi Foto  ')
        notebook.add(self.tab_evaluasi, text='  Evaluasi Model  ')
        self._bangun_tab_prediksi()
        self._bangun_tab_evaluasi()
        ttk.Label(root, textvariable=self.var_status, anchor='w', relief='sunken').pack(fill='x', side='bottom')

    # ---------- Tab 1 ----------
    def _bangun_tab_prediksi(self):
        atas = ttk.Frame(self.tab_prediksi); atas.pack(fill='x', padx=8, pady=8)
        ttk.Button(atas, text='Pilih foto biji kopi...', command=self.pilih_foto).pack(side='left')
        ttk.Label(atas, text='    Nilai k:').pack(side='left')
        ttk.Spinbox(atas, values=KANDIDAT_K, textvariable=self.var_k, width=4, state='readonly',
                    command=self.hitung_ulang).pack(side='left')
        self.lbl_nama = ttk.Label(atas, text='    (belum ada foto)', font=('Arial', 10, 'bold'))
        self.lbl_nama.pack(side='left')

        gambar = ttk.Frame(self.tab_prediksi); gambar.pack(fill='x', padx=8)
        kiri = ttk.LabelFrame(gambar, text='Foto asli'); kiri.pack(side='left', expand=True, padx=6)
        kanan = ttk.LabelFrame(gambar, text='Hasil masking (hijau = latar putih yang dibuang)'); kanan.pack(side='left', expand=True, padx=6)
        self.lbl_asli = ttk.Label(kiri, text='Belum ada foto', width=52, anchor='center'); self.lbl_asli.pack(padx=4, pady=4, ipady=70)
        self.lbl_mask = ttk.Label(kanan, text='Belum ada foto', width=52, anchor='center'); self.lbl_mask.pack(padx=4, pady=4, ipady=70)

        bawah = ttk.Frame(self.tab_prediksi); bawah.pack(fill='both', expand=True, padx=8, pady=8)
        kolom_fitur = ttk.LabelFrame(bawah, text='Fitur hasil ekstraksi (rata-rata dari piksel biji)'); kolom_fitur.pack(side='left', fill='both', padx=6)
        self.tabel_fitur = ttk.Treeview(kolom_fitur, columns=('nilai', 'z'), height=8)
        self.tabel_fitur.heading('#0', text='Fitur'); self.tabel_fitur.heading('nilai', text='Nilai'); self.tabel_fitur.heading('z', text='z-score')
        self.tabel_fitur.column('#0', width=190); self.tabel_fitur.column('nilai', width=90, anchor='e'); self.tabel_fitur.column('z', width=90, anchor='e')
        self.tabel_fitur.pack(padx=6, pady=6)

        kolom_hasil = ttk.LabelFrame(bawah, text='Hasil KNN'); kolom_hasil.pack(side='left', fill='both', expand=True, padx=6)
        self.lbl_prediksi = tk.Label(kolom_hasil, text='-', font=('Arial', 28, 'bold'), width=12, pady=6, bg='#EEEEEE')
        self.lbl_prediksi.pack(pady=(8, 2))
        self.lbl_suara = ttk.Label(kolom_hasil, text='', font=('Arial', 10)); self.lbl_suara.pack()
        self.lbl_info = ttk.Label(kolom_hasil, text='', font=('Arial', 9), foreground='#555555', wraplength=560, justify='center'); self.lbl_info.pack(pady=2)
        self.tabel_tetangga = ttk.Treeview(kolom_hasil, columns=('foto', 'kelas', 'jarak', 'vote'), height=6)
        for kol, teks, lebar in (('#0', 'No', 40), ('foto', 'Foto latih terdekat', 250), ('kelas', 'Kelas', 80), ('jarak', 'Jarak', 80), ('vote', 'Ikut voting', 90)):
            self.tabel_tetangga.heading(kol, text=teks); self.tabel_tetangga.column(kol, width=lebar, anchor='w' if kol in ('foto', '#0') else 'center')
        self.tabel_tetangga.pack(fill='x', padx=6, pady=6)

    # ---------- Tab 2 ----------
    def _bangun_tab_evaluasi(self):
        atas = ttk.Frame(self.tab_evaluasi); atas.pack(fill='x', padx=8, pady=8)
        ttk.Button(atas, text='Evaluasi hold-out (data uji)', command=self.evaluasi_holdout).pack(side='left')
        ttk.Button(atas, text='Cross validation berulang (sekitar 20 detik)', command=self.evaluasi_cv).pack(side='left', padx=8)
        ttk.Label(atas, text='Memakai nilai k pada Tab 1.').pack(side='left', padx=8)
        isi = ttk.Frame(self.tab_evaluasi); isi.pack(fill='both', expand=True, padx=8, pady=(0, 8))
        self.teks_hasil = tk.Text(isi, font=('Courier New', 10), wrap='none')
        gulung = ttk.Scrollbar(isi, command=self.teks_hasil.yview); self.teks_hasil.configure(yscrollcommand=gulung.set)
        gulung.pack(side='right', fill='y'); self.teks_hasil.pack(fill='both', expand=True)
        m = self.model
        self.teks_hasil.insert('1.0', f'Data: {len(m.df)} foto  |  data latih: {len(m.X_latih)}  |  data uji: {len(m.X_uji)}\n'
                                      f'Fitur: {", ".join(FITUR)}\n\nTekan salah satu tombol di atas untuk menghitung evaluasi.\n')

    # ---------- Utilitas ----------
    def k(self):
        return int(self.var_k.get())

    def set_status(self, teks):
        self.var_status.set(teks); self.root.update_idletasks()

    def jalankan_di_latar(self, kerja, selesai):
        antrean = queue.Queue()

        def target():
            try:
                antrean.put(('ok', kerja()))
            except Exception as e:      # tampilkan pesan kesalahan di jendela utama
                antrean.put(('gagal', e))
        threading.Thread(target=target, daemon=True).start()

        def periksa():
            try:
                status, hasil = antrean.get_nowait()
            except queue.Empty:
                self.root.after(100, periksa); return
            if status == 'ok':
                selesai(hasil)
            else:
                self.set_status('Gagal.'); messagebox.showerror('Kesalahan', str(hasil))
        self.root.after(100, periksa)

    # ---------- Aksi: prediksi ----------
    def pilih_foto(self):
        awal = FOLDER_DATASET if os.path.isdir(FOLDER_DATASET) else BASE_DIR
        path = filedialog.askopenfilename(title='Pilih foto biji kopi', initialdir=awal,
                                          filetypes=[('Gambar', '*.jpg *.jpeg *.png'), ('Semua berkas', '*.*')])
        if path:
            self.muat_foto(path)

    def muat_foto(self, path):
        self.nama_foto = os.path.basename(path)
        self.lbl_nama.configure(text=f'    {self.nama_foto}')
        self.set_status('Memproses foto (membaca, menghitung HSV, masking, rata-rata)...')
        self.jalankan_di_latar(lambda: ekstrak_dari_foto(path), self._foto_selesai)

    def _foto_selesai(self, hasil):
        fitur, fraksi, asli, mask, (tinggi, lebar) = hasil
        self.fitur, self.fraksi = fitur, fraksi
        self.gambar['asli'] = tk.PhotoImage(data=asli); self.gambar['mask'] = tk.PhotoImage(data=mask)
        self.lbl_asli.configure(image=self.gambar['asli'], text='', width=0)
        self.lbl_mask.configure(image=self.gambar['mask'], text='', width=0)
        self.lbl_asli.pack_configure(ipady=0); self.lbl_mask.pack_configure(ipady=0)
        self.ukuran_foto = (tinggi, lebar)
        self.hitung_ulang()
        self.set_status(f'Selesai. Ukuran foto {lebar} x {tinggi} piksel; {fraksi * 100:.1f}% piksel adalah biji.')

    def hitung_ulang(self):
        if self.fitur is None:
            return
        pred, suara, tetangga = self.model.prediksi(self.fitur, self.k())
        z = self.model.z_score(self.fitur)
        self.tabel_fitur.delete(*self.tabel_fitur.get_children())
        for nama, nilai, zz in zip(FITUR, [self.fitur[f] for f in FITUR], z):
            self.tabel_fitur.insert('', 'end', text=nama.replace('_sirkular', ' (sirkular)'), values=(f'{nilai:.2f}', f'{zz:.3f}'))
        self.tabel_fitur.insert('', 'end', text='Fraksi biji (bukan fitur)', values=(f'{self.fraksi * 100:.1f}%', '-'))
        bg, fg = WARNA_KELAS[pred]
        self.lbl_prediksi.configure(text=pred.upper(), bg=bg, fg=fg)
        self.lbl_suara.configure(text='Suara dari k = %d tetangga:  ' % self.k() + ',  '.join(f'{kls} {suara.get(kls, 0)}' for kls in KELAS))
        self.tabel_tetangga.delete(*self.tabel_tetangga.get_children())
        for n, (foto, kelas, jarak) in enumerate(tetangga, 1):
            self.tabel_tetangga.insert('', 'end', text=str(n), values=(foto, kelas, f'{jarak:.3f}', 'Ya' if n <= self.k() else 'Tidak'))
        # keterangan tambahan jika foto berasal dari dataset
        info = ''
        df = self.model.df
        baris = df[df['Nama_File'] == self.nama_foto]
        if len(baris):
            asli = baris['Label'].iloc[0]
            if self.nama_foto in self.model.nama_uji:
                posisi = 'data uji (belum pernah dilihat model)'
            else:
                posisi = 'data latih (dirinya sendiri menjadi tetangga terdekat dengan jarak 0)'
            info = f'Foto ini ada di dataset sebagai {posisi}. Kelas asli: {asli}. Tebakan {"BENAR" if asli == pred else "SALAH"}.'
        else:
            info = 'Foto baru (tidak ada di dataset), jadi tidak ada kelas asli untuk dibandingkan.'
        self.lbl_info.configure(text=info)

    # ---------- Aksi: evaluasi ----------
    def _tampilkan(self, teks):
        self.teks_hasil.delete('1.0', 'end'); self.teks_hasil.insert('1.0', teks)

    def evaluasi_holdout(self):
        k = self.k()
        cm = self.model.evaluasi_holdout(k)
        self._tampilkan(teks_evaluasi(cm, f'EVALUASI HOLD-OUT: {len(self.model.X_uji)} foto uji, k = {k}'))
        self.set_status(f'Evaluasi hold-out selesai (k = {k}).')

    def evaluasi_cv(self):
        self.set_status('Menjalankan cross validation berulang (5-fold x 10 ulangan)...')
        self._tampilkan('Sedang menghitung cross validation berulang. Mohon tunggu sekitar 20 detik...\n')
        self.jalankan_di_latar(self.model.evaluasi_cv, self._cv_selesai)

    def _cv_selesai(self, hasil):
        cm, rata, sd = hasil
        judul = f'CROSS VALIDATION BERULANG (5-fold x 10 ulangan, k dipilih di dalam tiap lipatan)\nAkurasi rata-rata per lipatan: {rata:.1f}% (simpangan baku {sd:.1f})'
        self._tampilkan(teks_evaluasi(cm, judul))
        self.set_status(f'Cross validation selesai: akurasi {rata:.1f}% (simpangan baku {sd:.1f}).')



# ============================================================
# TITIK MASUK
# ============================================================
def main():
    argumen = sys.argv[1:]
    if '--ekstrak' in argumen:
        ekstrak_dataset()
        return
    if '--analisis' in argumen:
        jalankan_analisis(ulang_ekstraksi='--ulang' in argumen)
        return
    root = tk.Tk()
    try:
        model = ModelKNN(FILE_CSV)
    except Exception as e:
        messagebox.showerror('Data tidak ditemukan', str(e))
        root.destroy()
        sys.exit(1)
    Aplikasi(root, model)
    root.mainloop()


if __name__ == '__main__':
    main()
