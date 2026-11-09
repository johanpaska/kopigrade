# KopiGrade — Klasifikasi Mutu Biji Kopi Arabika Menggunakan CNN Kustom Berbasis Web

> **Tugas Besar Aplikasi Berbasis AI (CNN) — Mata Kuliah AIT**
> Klasifikasi otomatis mutu biji kopi hijau Arabika (*green bean*) ke dalam 4 kelas (**Premium / Mutu 1**, **Longberry / Mutu 2**, **Peaberry / Mutu 3**, dan **Defect / Mutu 4**) menggunakan arsitektur **Convolutional Neural Network (CNN) Kustom** yang dibangun dan dilatih sepenuhnya dari nol (*from scratch*, tanpa bobot *pre-trained* maupun *transfer learning*).

---

## Pernyataan Keaslian Model (Syarat Dosen #7)

> **PERNYATAAN RESMI:**
> Seluruh arsitektur model CNN pada proyek ini (`kopigrade_cnn_S1`, `kopigrade_cnn_S2`, `kopigrade_cnn_S3`) dirancang sendiri menggunakan Keras Functional API di [`src/model.py`](src/model.py) dan dilatih dari nol dengan inisialisasi bobot acak (`kernel_initializer="he_normal"`, `"pretrained": false`). Proyek ini **sama sekali tidak mengimpor atau menggunakan** `keras.applications`, `torchvision.models`, `timm`, `transformers`, `ultralytics`, ataupun bobot `weights="imagenet"`. Kepatuhan ini diverifikasi secara otomatis oleh unit test [`tests/test_model.py`](tests/test_model.py).

---

## 1. Tampilan Aplikasi (Sesuai Desain Figma & Fitur Tambahan v1.1)

Aplikasi mengimplementasikan desain *mobile-first* (390×844 px, terpusat otomatis pada layar desktop) sesuai spesifikasi Figma beserta pengembangan fitur v1.1:

| Layar 1: Scan (`/`) | Layar 2: Hasil (`/hasil/<id>`) | Layar 3: Riwayat (`/riwayat`) | Layar 4: Panduan (`/panduan`) |
| :---: | :---: | :---: | :---: |
| ![Layar Scan](reports/visual_qa/app-1-scan.png) | ![Layar Hasil](reports/visual_qa/app-2-hasil.png) | ![Layar Riwayat](reports/visual_qa/app-3-riwayat.png) | ![Layar Panduan](reports/visual_qa/app-4-panduan.png) |

| Area Fokus AI Grad-CAM (`F-12`) & Morfologi (`F-16`) | Mode Lot Batch Grading (`F-13`) | Panduan Interaktif & Sampel Uji (`F-15`) | Laporan Cetak A4 (`F-14`) |
| :---: | :---: | :---: | :---: |
| ![Area Fokus AI](reports/visual_qa/v1_1/v1_1-hasil-fokus-mobile.png) | ![Hasil Lot](reports/visual_qa/v1_1/v1_1-lot-hasil-warn-mobile.png) | ![Panduan Interaktif](reports/visual_qa/v1_1/v1_1-panduan-mobile.png) | ![Laporan Cetak A4](reports/visual_qa/v1_1/v1_1-laporan-lot-a4.png) |

---

## 2. Fitur Utama

1. **Kamera Langsung (WebRTC) & Unggah Galeri:** Mengambil foto langsung dari kamera belakang smartphone dengan *center-square crop* otomatis atau mengunggah file `JPG`/`PNG`/`WEBP` (maks. 5 MB).
2. **Klasifikasi Mutu 4 Kelas Real-Time:** Menampilkan kelas mutu utama, persentase keyakinan (`Yakin 92,4%`), dan grafik batang probabilitas keempat kelas yang diurutkan menurun.
3. **Deskripsi & Rekomendasi Penanganan Pasca-Panen (F-04):** Setiap kelas dilengkapi penjelasan ciri fisik dan rekomendasi sortasi/penyimpanan.
4. **Deteksi Keyakinan Rendah / *Low Confidence* (< 60%, F-05):** Menampilkan peringatan otomatis apabila foto kurang fokus, pencahayaan buruk, atau objek bukan biji kopi tunggal.
5. **Manajemen Riwayat Eksplisit & Filter per Kelas:** Simpan hasil ke SQLite, filter riwayat berdasarkan `Semua` / `Premium` / `Longberry` / `Peaberry` / `Defect` / `Lot`, hapus riwayat, serta pembersihan otomatis untuk hasil yang tidak disimpan setelah 24 jam (`flask purge-unsaved`).
6. **Transparansi Model & Panduan Interaktif (`F-15`):** Menyajikan panduan pengambilan foto, spesifikasi arsitektur CNN, tabel metrik per kelas, toggle *Confusion Matrix* (`Jumlah` / `Persentase`), tabel perbandingan eksperimen `S1`–`S3`, serta toggle kurva pelatihan (`Perbandingan` / `Kurva S2`).
7. **Area Fokus AI / Grad-CAM Analitik (`F-12`):** Visualisasi *heatmap* area citra yang paling memengaruhi keputusan model CNN kustom (`b4_pool` `8×8×256` + aturan rantai NumPy murni tanpa library XAI eksternal) dengan toggle `Foto` / `Area fokus AI`.
8. **Mode Lot / Batch Grading (`F-13`):** Pemeriksaan 2–20 foto biji kopi secara berurutan dengan bilah progres hidup, ringkasan komposisi mutu lot, status indikatif (`Lot baik` ≤ 5% defect, `Perlu sortasi ringan` ≤ 15% defect, `Cacat tinggi` > 15% defect), serta penafian (*disclaimer*) SNI 01-2907-2008.
9. **Ekspor CSV & Laporan Cetak/PDF A4 (`F-14`):** Unduhan CSV berformat Excel Indonesia (UTF-8 BOM, pemisah `;`, desimal koma, proteksi injeksi formula) untuk Riwayat dan Lot, serta halaman laporan pemeriksaan siap cetak A4 (`/hasil/<id>/laporan` & `/lot/<id>/laporan`).
10. **Coba Sampel Cepat dari Test Set (`F-15`):** 8 citra sampel deterministik (`seed=42`) dari *held-out test set* yang dapat diuji 1-klik dari Sheet Tips maupun halaman Panduan, lengkap dengan banner pembanding kelas asli (*ground truth*).
11. **Analisis Bentuk & Warna Pendukung (`F-16`):** Ekstraksi fitur morfologi & warna klasik (rasio panjang:lebar *eigenvalue* momen pusat, kebulatan, luas objek, warna rata-rata RGB/HEX, kecerahan, proporsi area gelap) menggunakan NumPy murni sebagai informasi pendukung keputusan CNN.

---

## 3. Tech Stack

| Komponen | Teknologi |
| :--- | :--- |
| **Deep Learning & Training** | Python 3.12, Keras 3.15 / TensorFlow 2.21, NumPy, scikit-learn, Matplotlib, Seaborn |
| **Inferensi Produksi & XAI** | TensorFlow Lite multi-output (`coffee_cnn_xai.tflite`, **2,36 MB** + `head_weights.npz` **134 KB**, float32 XNNPACK CPU delegate / `ai-edge-litert`) |
| **Backend Web** | Flask 3.1, SQLite3 (`app/schema.sql` + migrasi idempoten), Pillow (validasi & EXIF transpose) |
| **Frontend** | HTML5 Semantik (Jinja2), Vanilla CSS Custom Properties (`tokens.css`, `print.css`), Vanilla JS (WebRTC Camera, Sequential Lot Queue & Fetch API) |
| **Pengujian (QA)** | `pytest` & `pytest-cov` (**42 unit/integration tests**, coverage `app/` **91,42%**), 42 skenario Black-Box Testing, Playwright Visual QA |
| **Deployment** | PythonAnywhere (WSGI + Virtualenv) |

---

## 4. Arsitektur CNN Kustom (`kopigrade_cnn_S2`)

```mermaid
flowchart LR
    IN["Input Citra RGB<br/>128×128×3, float32 [0,1]"] --> B1["Blok 1<br/>2×(Conv32 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout 0,25"]
    B1 --> B2["Blok 2<br/>2×(Conv64 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout 0,25"]
    B2 --> B3["Blok 3<br/>2×(Conv128 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout 0,30"]
    B3 --> B4["Blok 4<br/>1×(Conv256 3×3 + BN + ReLU)<br/>MaxPool 2×2"]
    B4 --> GAP["GlobalAveragePooling2D<br/>(256 fitur)"]
    GAP --> FC["Dense 128 ReLU<br/>+ Dropout 0,50"]
    FC --> OUT["Dense 4 Softmax<br/>(Premium, Longberry, Peaberry, Defect)"]
```

| Blok / Layer | Output Shape | Konfigurasi |
| :--- | :--- | :--- |
| **Input** | `(None, 128, 128, 3)` | Citra RGB ternormalisasi `[0, 1]` |
| **Blok Konvolusi 1** | `(None, 64, 64, 32)` | `2 × [Conv2D(32, 3×3, same, he_normal) + BN + ReLU] → MaxPool(2×2) → Dropout(0.25)` |
| **Blok Konvolusi 2** | `(None, 32, 32, 64)` | `2 × [Conv2D(64, 3×3, same, he_normal) + BN + ReLU] → MaxPool(2×2) → Dropout(0.25)` |
| **Blok Konvolusi 3** | `(None, 16, 16, 128)` | `2 × [Conv2D(128, 3×3, same, he_normal) + BN + ReLU] → MaxPool(2×2) → Dropout(0.30)` |
| **Blok Konvolusi 4** | `(None, 8, 8, 256)` | `1 × [Conv2D(256, 3×3, same, he_normal) + BN + ReLU] → MaxPool(2×2)` |
| **Kepala Klasifikasi** | `(None, 4)` | `GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.50) → Dense(4, Softmax)` |
| **Total Parameter** | **617.700** | Trainable: `616.292` · Non-trainable (BN): `1.408` · Ukuran TFLite: **2,36 MB** |

---

## 5. Hasil Eksperimen & Evaluasi pada Test Set (n = 1.200)

### 5.1 Perbandingan 3 Skenario Eksperimen (Validation Set)
| Skenario | Arsitektur | Parameter | Epoch Terbaik | Best Val Accuracy | Best Val Loss | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **S1** | Baseline 3 blok Conv + Flatten (tanpa BN/Dropout/Aug) | 4.288.196 | 16 | 84,92% | 0,4336 | Baseline |
| **S2** | **4 blok Conv + BN + Dropout + GAP (tanpa Aug)** | **617.700** | **44** | **95,08%** | **0,1345** | **Model Terpilih (Terbaik)** |
| **S3** | 4 blok Conv + BN + Dropout + GAP + Augmentasi | 617.700 | 33 | 86,75% | 0,3756 | Pembanding |

### 5.2 Metrik Final Model Terpilih (`S2`) pada Held-Out Test Set (1.200 Citra)
- **Test Accuracy:** **95,83%** (Target PRD ≥ 85% — **PASS**)
- **Macro F1-Score:** **0,9581** (Target PRD ≥ 0,85 — **PASS**)
- **Paritas Export Keras vs. TFLite:** **100,00%** kesepakatan argmax (`1.200/1.200`), selisih probabilitas maks `4,05 × 10⁻⁶`

| Kelas Mutu | Precision | Recall | F1-Score | Support | Target F1 ≥ 0,80 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Premium (Mutu 1)** | 0,9500 | 0,9500 | **0,9500** | 300 | PASS |
| **Longberry (Mutu 2)** | 0,9582 | 0,9933 | **0,9755** | 300 | PASS |
| **Peaberry (Mutu 3)** | 0,9482 | 0,9767 | **0,9622** | 300 | PASS |
| **Defect (Mutu 4)** | 0,9786 | 0,9133 | **0,9448** | 300 | PASS |
| **Macro Average** | **0,9587** | **0,9583** | **0,9581** | **1.200** | **PASS** |

![Confusion Matrix](reports/confusion_matrix.png)

---

## 6. Cara Menjalankan Aplikasi Secara Lokal

```powershell
# 1. Buat dan aktifkan virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instal dependensi aplikasi dan dev/testing
pip install -r requirements-dev.txt

# 3. Inisialisasi database SQLite
flask --app wsgi init-db

# 4. Jalankan server lokal (http://127.0.0.1:5000)
flask --app wsgi run

# 5. Jalankan seluruh pengujian otomatis (pytest + coverage)
pytest --cov=app --cov=src -v
```

---

## 7. Cara Melatih Ulang Model dari Awal (Reproduksi Fase 1 & 2)

```powershell
# 1. Instal dependensi pelatihan
pip install -r requirements-train.txt

# 2. Audit kualitas dataset mentah, proses ke 128x128 PNG, dan buat split stratified 70/15/15
python -m src.prepare_data all

# 3. Buat visualisasi EDA & cek pipeline tf.data
python -m src.eda
python -m src.data --check

# 4. Latih ketiga skenario eksperimen (S1, S2, S3)
python -m src.train --variant S1 --epochs 30 --batch 32 --lr 0.0003
python -m src.train --variant S2 --epochs 50 --batch 32 --lr 0.001
python -m src.train --variant S3 --epochs 50 --batch 32 --lr 0.001 --augment

# 5. Buat kurva training dan evaluasi model terbaik (S2) pada test set
python -m src.evaluate --curves-only
python -m src.evaluate --variant S2

# 6. Export ke TFLite produksi & verifikasi paritas 100%
python -m src.export --variant S2 --verify

# 7. Export model multi-output XAI (coffee_cnn_xai.tflite + head_weights.npz) & verifikasi paritas 1.200 citra uji
python -m src.export_xai --verify

# 8. Hitung statistik referensi morfologi pada train split (morph_reference.json) & audit kualitas segmentasi
python -m src.morph_reference

# 9. Ekspor 8 sampel deterministik test set & aset laporan interaktif ke app/static/
python -m src.export_app_assets --samples --reports
```

---

## 8. Struktur Folder Proyek

```text
AIT/
├── app/                        # Aplikasi web Flask (factory, routes, API, lot, xai, morphology, export, SQLite, templates, static)
├── design/                     # Referensi screenshot & aset SVG asli dari Figma
├── docs/                       # Dokumentasi proyek (PRD, PRD_v1.1, TASKS, PROGRESS, TESTING, DEPLOY, CONTRIBUTION, trello/)
├── experiments/                # Log history.csv & config.json eksperimen S1, S2, S3
├── model/                      # Model produksi (coffee_cnn.tflite, coffee_cnn_xai.tflite, head_weights.npz, morph_reference.json, experiments.json, labels.json, model_card.json)
├── notebooks/                  # Notebook dokumentasi pelatihan (training_cnn.ipynb)
├── reports/                    # Grafik EDA, kurva training, confusion matrix, xai_parity.json, morph_audit.png, visual QA
├── src/                        # Modul ML (config, preprocess, prepare_data, data, model, train, evaluate, export, export_xai, morph_reference, export_app_assets, eda)
├── tests/                      # 42 unit & integration tests (pytest) + fixtures
├── wsgi.py                     # Entrypoint WSGI (lokal & PythonAnywhere)
├── requirements.txt            # Dependensi produksi ringan
├── requirements-train.txt      # Dependensi pelatihan CNN
└── requirements-dev.txt        # Dependensi pengujian (pytest, pytest-cov)
```

---

## 9. Tim Pengembang & Kontribusi

| Kode | Nama Anggota | Peran Utama | Modul & Tanggung Jawab |
| :---: | :--- | :--- | :--- |
| **A1** | **Johan Paska Situngkir** | Product Owner & ML Engineer | Akuisisi & audit dataset USK-Coffee, preprocessing `128×128`, desain & pelatihan CNN kustom (`S1`–`S3`), evaluasi test set, export TFLite & XAI multi-output, referensi morfologi, ekspor sampel test set (`src/`, `notebooks/`) |
| **A2** | **Rafiq (Anggota 2)** | Scrum Master & Backend Engineer | App factory Flask, skema & migrasi SQLite, REST API `/api/predict`, Mode Lot (`app/lot.py`), ekspor CSV (`app/export.py`), singleton `Predictor` + XAI (`app/xai.py`), CLI pembersihan, deploy PythonAnywhere (`app/`, `wsgi.py`, `docs/DEPLOY.md`) |
| **A3** | **Anggota 3** | UI/UX, Frontend Engineer & QA | Implementasi antarmuka sesuai Figma, kamera WebRTC, UI Mode Lot, toggle Area Fokus AI, kartu morfologi (`app/morphology.py`), laporan cetak A4 (`print.css`), Panduan interaktif, unit/integration testing `pytest` (42 tests), black-box testing TC-01..TC-42 & visual QA (`app/templates/`, `app/static/`, `tests/`, `docs/TESTING.md`) |

*(Rincian kontribusi per task dan commit tersedia di [`docs/CONTRIBUTION.md`](docs/CONTRIBUTION.md)).*

---

## 10. Sumber Dataset & Sitasi Literatur

1. **Dataset Utama:** **USK-Coffee Dataset** (*Multi-class Green Arabica Coffee Bean Dataset* — 8.000 citra: *Premium, Longberry, Peaberry, Defect* @ 2.000 citra/kelas). ComVis Lab Universitas Syiah Kuala. Dokumentasi sumber: [`data/raw/SOURCE.md`](data/raw/SOURCE.md).
2. **Literatur Acuan:**
   - Arboleda, E. R., Fajardo, A. C., & Medina, R. P. (2021–2023). *Classification of coffee bean species and defects using image processing and deep learning*.
   - Huang, N.-F., Chou, D.-L., Lee, C.-A., & Wu, F.-P. (2020/2022). *Smart agriculture: real-time classification of green coffee beans by using a convolutional neural network*. IET Smart Cities.
   - Janandi, R., & Cenggoro, T. W. (2020/2022). *An implementation of Convolutional Neural Network for coffee beans quality classification in a mobile information system*.
   - Febriana, A., Muchtar, K., Dawood, R., & Lin, C.-Y. (2022). *USK-CoffeeDataset: A Multi-Class Green Arabica Coffee Bean Dataset for Deep Learning*. IEEE International Conference on Cybernetics and Computational Intelligence (CyberneticsCom) / ComVis Lab Universitas Syiah Kuala.
