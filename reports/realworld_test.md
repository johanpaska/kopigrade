# Laporan Uji Citra Dunia Nyata & Ketahanan Domain (*Real-World Test* — T5.4 / TC-10)

> **Proyek:** KopiGrade — Klasifikasi Mutu Biji Kopi Arabika Menggunakan CNN Kustom (`kopigrade_cnn_S2`)
> **Tanggal:** 6 November 2026
> **Sumber Data Uji:**
> 1. **80 Citra Uji Terpisah (20 citra × 4 kelas)** dari *held-out test set* yang diprediksi langsung melalui pipeline produksi `Predictor` (`coffee_cnn.tflite`).
> 2. **50 Citra Eksternal Lintas-Domain** yang diambil secara acak (`seed=42`) dari folder `Dataset/` (dataset eksternal berisi 17 jenis cacat fisik biji kopi hijau yang **sama sekali tidak pernah digunakan saat training maupun validasi**).

---

## 1. Pengujian 80 Citra Uji (20 Biji per Kelas)

Sebanyak 20 citra per kelas (`premium`, `longberry`, `peaberry`, `defect`) diuji melewati `app.predictor.Predictor` (backend TFLite):

- **Total Sampel:** 80 citra
- **Prediksi Benar:** **75 / 80**
- **Akurasi:** **93,75%**

### Confusion Matrix (80 Citra Uji)

| Kelas Aktual \ Kelas Prediksi | Premium | Longberry | Peaberry | Defect | Recall Kelas |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Premium** (n=20) | **18** | 0 | 1 | 1 | 90,0% |
| **Longberry** (n=20) | 0 | **20** | 0 | 0 | 100,0% |
| **Peaberry** (n=20) | 2 | 0 | **18** | 0 | 90,0% |
| **Defect** (n=20) | 0 | 1 | 0 | **19** | 95,0% |

---

## 2. Pengujian 50 Citra Eksternal dari Folder `Dataset/` (17 Kelas Cacat)

Folder `Dataset/` berisi citra biji kopi cacat dari sumber akuisisi yang berbeda (17 sub-kategori cacat sesuai nama folder asli: `Broken`, `Cut`, `Dry Cherry`, `Fade`, `Floater`, `Full Black`, `Full Sour`, `Fungus Damange`, `Husk`, `Immature`, `Parchment`, `Partial Black`, `Partial Sour`, `Severe Insect Damange`, `Shell`, `Slight Insect Damage`, dan `Withered`). Karena seluruh citra pada folder tersebut merupakan biji cacat, ekspektasi idealnya adalah model memprediksi kelas **`defect`**.

### Ringkasan Hasil Prediksi (50 Citra Acak `Dataset/`)

| Kelas Prediksi Model | Jumlah Citra | Persentase |
| :--- | :---: | :---: |
| **Defect (Mutu 4 — Tepat)** | **41** | **82,00%** |
| Longberry (Mutu 2) | 6 | 12,00% |
| Premium (Mutu 1) | 3 | 6,00% |
| Peaberry (Mutu 3) | 0 | 0,00% |
| **Total** | **50** | **100,00%** |

### Contoh Rincian Prediksi per Sub-Kategori Cacat Eksternal

| Kategori Asli (`Dataset/`) | Nama File | Prediksi Model | Keyakinan (*Confidence*) | Status |
| :--- | :--- | :--- | :---: | :---: |
| Partial Black | `Partial Black_14.jpg` | `defect` | 99,7% | Benar |
| Cut | `Cut_53.jpg` | `defect` | 100,0% | Benar |
| Severe Insect Damage | `Severe Insect Damange_04.jpg` | `defect` | 100,0% | Benar |
| Full Black | `Full Black_17.jpg` | `defect` | 100,0% | Benar |
| Floater | `Floater_12.jpg` | `defect` | 100,0% | Benar |
| Dry Cherry | `Dry Cherry_15.jpg` | `defect` | 100,0% | Benar |
| Partial Sour | `Partial Sour_49.jpg` | `defect` | 57,6% *(low conf)* | Benar |
| Slight Insect Damage | `Slight Insect Damage_44.jpg` | `defect` | 98,2% | Benar |
| Broken | `Broken_26.jpg` | `longberry` | 99,0% | Salah (*Domain Shift*) |
| Immature | `Immature_50.jpg` | `premium` | 88,5% | Salah (*Visual Overlap*) |

---

## 3. Analisis Penyebab Kesalahan Prediksi (*Domain Shift* & Ciri Morfologi)

1. **Kemiripan Morfologi Biji Patah Memanjang (*Broken* → *Longberry*):**
   Sebanyak 6 dari 50 sampel eksternal (terutama dari sub-kelas *Broken* atau *Shell* yang terbelah memanjang) diprediksi sebagai `longberry`. Hal ini terjadi karena ketika biji kopi patah secara membujur, rasio panjang-terhadap-lebar (*aspect ratio*) fragmen biji menjadi sangat lonjong dan menyerupai siluet morfologi *Longberry*, sementara warna permukaan dalamnya masih hijau bersih.
2. **Kemiripan Biji Muda (*Immature* → *Premium*):**
   Sebanyak 3 sampel dari kategori *Immature* (biji muda) atau *Floater* diprediksi sebagai `premium`. Biji *Immature* memiliki bentuk pipih (*flat bean*) yang utuh tanpa lubang atau bercak hitam, dan perbedaan utamanya hanya terletak pada rona warna hijau pucat/kekuningan yang pada kondisi pencahayaan tertentu sangat mirip dengan biji *Premium* utuh.
3. **Perbedaan Kondisi Akuisisi (*Domain Shift*):**
   Dataset pelatihan utama (USK-Coffee) diambil dengan pencahayaan studio seragam, rasio jarak kamera tetap, dan bayangan minimal. Citra eksternal pada folder `Dataset/` memiliki suhu warna (*white balance*), kontras latar, serta skala objek yang sedikit berbeda. Meskipun demikian, model CNN kustom `S2` tetap mampu mengenali **82,00%** citra cacat lintas-domain secara tepat tanpa pernah melihat dataset tersebut selama pelatihan.
4. **Peran Peringatan *Low Confidence* (< 60%):**
   Pada kasus cacat samar seperti `Partial Sour_49.jpg` (`57,6%`), fitur peringatan *confidence* rendah (< 60%) pada aplikasi web KopiGrade berhasil aktif dan meminta pengguna memastikan pencahayaan atau memeriksa ulang biji secara visual.
