# Rekapitulasi Kontribusi Anggota Tim — KopiGrade (T7.2 / Syarat Dosen #9)

> **Proyek:** KopiGrade — Klasifikasi Mutu Biji Kopi Arabika Menggunakan CNN Kustom Berbasis Web
> **Aturan Dosen #9:** Setiap anggota wajib memiliki kontribusi nyata dalam pemrograman aplikasi atau pembuatan model CNN.

---

## 1. Pembagian Peran Utama

| Kode | Nama Anggota | Peran Scrum & Teknis | Fokus Kontribusi Kode |
| :---: | :--- | :--- | :--- |
| **A1** | **Johan Paska Situngkir** | Product Owner & ML Engineer | Akuisisi & audit dataset USK-Coffee, preprocessing tunggal (`src/preprocess.py`), pipeline `tf.data` (`src/data.py`), arsitektur CNN kustom dari nol (`src/model.py`), script pelatihan (`src/train.py`), evaluasi & matriks pengujian (`src/evaluate.py`), export TFLite (`src/export.py`), dan notebook (`notebooks/training_cnn.ipynb`) |
| **A2** | **Rafiq (Anggota 2)** | Scrum Master & Backend Engineer | Inisialisasi proyek & dependensi, konfigurasi terpusat (`src/config.py`, `app/config.py`), app factory Flask (`app/__init__.py`, `wsgi.py`), singleton `Predictor` (`app/predictor.py`), skema & akses database SQLite (`app/database.py`, `app/schema.sql`), validasi upload (`app/storage.py`, `app/utils.py`), routes & REST API (`app/routes.py`, `app/api.py`), CLI pembersihan (`app/cli.py`), dan panduan deploy PythonAnywhere (`docs/DEPLOY.md`) |
| **A3** | **Anggota 3** | UI/UX, Frontend Engineer & QA | Aset SVG Figma & design tokens (`app/static/css/tokens.css`, `base.css`, `components.css`, `pages.css`), template Jinja2 4 layar (`scan.html`, `hasil.html`, `riwayat.html`, `panduan.html`, `error.html`), kamera WebRTC & crop persegi (`app/static/js/scan.js`), Sheet Tips, unit/integration testing (`tests/`), black-box testing & visual QA (`docs/TESTING.md`, `reports/visual_qa/`, `reports/realworld_test.md`) |

---

## 2. Tabel Pemetaan Anggota → Task ID → File Utama → Commit Git

| Anggota (PIC) | Task ID | Deskripsi Task | File Utama yang Dikerjakan | Hash Commit |
| :---: | :--- | :--- | :--- | :---: |
| **A2** | `T0.1` | Inisialisasi repo & struktur folder | `.gitignore`, `docs/PRD.md`, `docs/TASKS.md`, `docs/PROGRESS.md` | `a7c6645` |
| **A2** | `T0.2` | Environment Python & dependensi | `requirements.txt`, `requirements-train.txt`, `requirements-dev.txt` | `590cc5d` |
| **A2** | `T0.3` | Konfigurasi terpusat | `src/config.py` | `0c599b0` |
| **A1** | `T1.1` | Unduh & ekstrak dataset USK-Coffee (8.000 citra) | `data/raw/SOURCE.md` | `9646256` |
| **A1** | `T1.2` | Validasi kualitas data & deteksi duplikat SHA-1 | `src/prepare_data.py`, `reports/dataset_audit.json` | `88a8886` |
| **A1** | `T1.3` | Preprocessing `128×128` PNG & split stratified 70/15/15 | `src/preprocess.py`, `src/prepare_data.py`, `tests/test_preprocess.py` | `8971ff4` |
| **A1** | `T1.4` | EDA & visualisasi distribusi dataset | `src/eda.py`, `reports/class_distribution.png`, `reports/sample_grid.png`, `reports/dataset_stats.json` | `09421d8` |
| **A1** | `T2.1` | Pipeline data `tf.data` + augmentasi train | `src/data.py`, `reports/augmentation_preview.png` | `080fd8f` |
| **A1** | `T2.2` | Definisi arsitektur CNN kustom (`S1`, `S2`, `S3`) | `src/model.py`, `tests/test_model.py` | `84b63fd` |
| **A1** | `T2.3` | Script training CNN kustom + callbacks | `src/train.py`, `experiments/S1/` | `86aef60` |
| **A1** | `T2.4` | Eksekusi eksperimen penuh `S1`, `S2`, `S3` & pemilihan `S2` | `experiments/{S1,S2,S3}/`, `reports/experiments_summary.csv` | `20d6a04` |
| **A1** | `T2.5` | Visualisasi kurva accuracy & loss training | `src/evaluate.py`, `reports/curves_{S1,S2,S3,comparison}.png` | `eea4a5b` |
| **A1** | `T2.6` | Evaluasi final pada test set (`Acc=95,83%`, `F1=0,9581`) | `src/evaluate.py`, `reports/confusion_matrix.png`, `reports/classification_report.md`, `reports/test_metrics.json`, `reports/misclassified_grid.png` | `6a4a864` |
| **A1** | `T2.7` | Export model produksi ke TFLite (`2,36 MB`) & uji paritas 100% | `src/export.py`, `model/coffee_cnn.tflite`, `model/labels.json`, `model/model_card.json`, `reports/export_parity.json` | `2c1bcaa` |
| **A1** | `T2.8` | Notebook dokumentasi training & evaluasi CNN | `notebooks/training_cnn.ipynb`, `model/coffee_cnn.keras` | `4019cd2` |
| **A2** | `T3.1` | App factory & konfigurasi Flask | `app/__init__.py`, `app/config.py`, `wsgi.py` | `23c6334` |
| **A2** | `T3.2` | Predictor singleton (TFLite/Keras) + preprocessing identik | `app/predictor.py`, `tests/test_predictor.py`, `tests/fixtures/` | `88dbb37` |
| **A2** | `T3.3` | Skema & lapisan akses database SQLite | `app/database.py`, `app/schema.sql`, `tests/test_database.py` | `b331284` |
| **A2** | `T3.4` | Validasi & penyimpanan upload + formatter WIB & persen koma | `app/storage.py`, `app/utils.py` | `ecf4fb2` |
| **A2** | `T3.5` | Routes halaman HTML + proteksi CSRF & media aman | `app/routes.py`, `tests/test_routes.py` | `e83035e` |
| **A2** | `T3.6` | Endpoint REST API JSON (`/api/predict` & `/api/health`) | `app/api.py`, `tests/test_api.py` | `0a5b150` |
| **A2** | `T3.7`–`T3.8` | Error handler 404/413/500, logging INFO, & CLI pembersihan | `app/__init__.py`, `app/cli.py` | `4131de8` |
| **A3** | `T4.1` | Aset SVG Figma, font Plus Jakarta Sans, & CSS tokens/base | `app/static/img/*.svg`, `app/static/css/tokens.css`, `app/static/css/base.css` | `1915b0c` |
| **A3** | `T4.2` | Layout dasar, tab bar, chip macro, toast, & `components.css` | `app/templates/base.html`, `app/templates/partials/`, `app/static/css/components.css`, `app/static/js/common.js` | `435bad1` |
| **A3** | `T4.3` | Layar Scan: markup & style sesuai Figma | `app/templates/scan.html`, `app/static/css/pages.css` | `55e7478` |
| **A3** | `T4.4`–`T4.5` | Kamera WebRTC, crop persegi, alur prediksi JS, & Sheet Tips | `app/static/js/scan.js`, `app/templates/partials/tips_sheet.html` | `4ca4445` |
| **A3** | `T4.6` | Layar Hasil klasifikasi + kartu keterangan & banner low confidence | `app/templates/hasil.html`, `app/static/js/hasil.js` | `3c1d5aa` |
| **A3** | `T4.7` | Layar Riwayat + filter per kelas & empty state | `app/templates/riwayat.html`, `app/static/js/riwayat.js` | `4012c70` |
| **A3** | `T4.8` | Layar Panduan + metrik model & zoom confusion matrix | `app/templates/panduan.html` | `a012d3c` |
| **A3** | `T4.9` | Halaman error 404/413/500 & flash toast | `app/templates/error.html` | `03371ac` |
| **A3** | `T4.10`–`T4.11` | Responsif, aksesibilitas, & visual QA terhadap Figma | `reports/visual_qa/` | `1ff4d1f` |
| **A3** | `T5.1` | Unit & integration test suite (`24 passed`, coverage `90,54%`) | `tests/` | `cf87bf6` |
| **A3** | `T5.2`–`T5.3` | Black-box testing TC-01..TC-20 & uji performa `/api/predict` | `docs/TESTING.md`, `reports/testing_perf_realworld.json` | `8f2eecb` |
| **A3** | `T5.4` | Uji citra dunia nyata & analisis domain shift | `reports/realworld_test.md` | `8003289` |
| **A2** | `T6.1`, `T6.6` | Spike runtime TFLite & panduan lengkap deploy PythonAnywhere | `docs/DEPLOY.md`, `requirements.txt` | `5930c20` |
| **Semua** | `T7.1`–`T7.3` | Dokumentasi `README.md`, `CONTRIBUTION.md`, & artefak Trello | `README.md`, `docs/CONTRIBUTION.md`, `docs/trello/` | `3371783` |
| **A2** | `T8.0` | Salin PRD v1.1, konfigurasi `app/config.py`, & migrasi idempoten SQLite | `docs/PRD_v1.1.md`, `app/config.py`, `app/schema.sql`, `app/database.py`, `tests/test_migration.py` | `589ec72` |
| **A1** | `T8.1` | Export model TFLite multi-output XAI (`b4_pool` + `probs`) & paritas 1.200 citra uji | `src/export_xai.py`, `model/coffee_cnn_xai.tflite`, `model/head_weights.npz`, `reports/xai_parity.json` | `6e4f53c` |
| **A1 & A2** | `T8.2` | Modul komputasi Grad-CAM analitik NumPy & render overlay (`app/xai.py`) | `app/xai.py`, `tests/test_xai.py` | `d2b47c0` |
| **A2 & A3** | `T8.3` | Integrasi XAI ke `Predictor`, route `/hasil/<id>/fokus.jpg`, & UI toggle `Area fokus AI` | `app/predictor.py`, `app/routes.py`, `app/templates/partials/view_toggle.html`, `app/templates/hasil.html`, `app/static/js/hasil.js` | `de68916` |
| **A1 & A2** | `T8.4` | Modul ekstraksi fitur bentuk & warna (`app/morphology.py`) & referensi train set (`100%` reliable) | `app/morphology.py`, `src/morph_reference.py`, `model/morph_reference.json`, `reports/morph_audit.png`, `tests/test_morphology.py` | `46b00d5` |
| **A3** | `T8.5` | Kartu UI *"Analisis bentuk & warna"* pada layar Hasil (`D13`) | `app/templates/hasil.html`, `app/routes.py`, `tests/test_morphology.py` | `49b78a2` |
| **A1 & A2** | `T8.6` | Ekspor 8 sampel deterministik test set, aset grafik Panduan, & endpoint `/sampel/<id>` | `src/export_app_assets.py`, `app/static/samples/`, `app/static/reports/`, `model/experiments.json`, `tests/test_samples.py` | `2ffd403` |
| **A3** | `T8.7` | UI Coba Sampel Cepat di Sheet Tips (`D14`), halaman Panduan, & banner *ground truth* (`D12`) | `app/templates/partials/sample_chips.html`, `app/templates/partials/tips_sheet.html`, `app/templates/hasil.html` | `5b22bea` |
| **A3** | `T8.8` | Pembaruan interaktif halaman Panduan (toggle Confusion Matrix, tabel per kelas, tabel S1–S3, toggle kurva) | `app/routes.py`, `app/templates/panduan.html`, `app/static/js/panduan.js`, `tests/test_samples.py` | `b1f3b3f` |
| **A2** | `T8.9` | Backend Mode Lot (`app/lot.py`), integrasi `batch_id` di `/api/predict`, & filter `/riwayat?kelas=lot` | `app/lot.py`, `app/api.py`, `app/routes.py`, `tests/test_lot.py` | `e8e643f` |
| **A3** | `T8.10` | Layar Unggah Mode Lot (`/lot`), antrian sekuensial `lot.js`, & tautan entri di layar Scan (`D10`) | `app/templates/lot.html`, `app/static/js/lot.js`, `app/templates/scan.html` | `207da42` |
| **A3** | `T8.11` | Layar Hasil Lot (`/lot/<id>`), disclaimer SNI 01-2907-2008, & integrasi tampilan Lot di Riwayat | `app/templates/lot_hasil.html`, `app/templates/riwayat.html`, `app/templates/hasil.html` | `0957907` |
| **A2** | `T8.12` | Modul ekspor CSV Excel Indonesia + proteksi CSV injection (`/riwayat/unduh.csv` & `/lot/<id>/unduh.csv`) | `app/export.py`, `app/routes.py`, `app/lot.py`, `tests/test_export_csv.py` | `c22c757` |
| **A3** | `T8.13` | Halaman laporan siap cetak/PDF A4 (`/hasil/<id>/laporan` & `/lot/<id>/laporan`) + `print.css` | `app/static/css/print.css`, `app/templates/laporan_hasil.html`, `app/templates/laporan_lot.html`, `tests/test_export_csv.py` | `033493e` |
| **A3** | `T8.14` | Pengujian lengkap `pytest` (42 passed, coverage `app/` 91,42%), black-box TC-21..TC-42, & Visual QA v1.1 | `tests/test_model.py`, `reports/visual_qa/v1_1/` | `b946f0f` |
| **Semua** | `T8.15` | Pembaruan dokumentasi `README.md`, `TESTING.md`, `DEPLOY.md`, `CONTRIBUTION.md`, Trello Sprint 6, & `PROGRESS.md` | `README.md`, `docs/TESTING.md`, `docs/DEPLOY.md`, `docs/CONTRIBUTION.md`, `docs/trello/`, `reports/realworld_test.md` | *(commit terbaru)* |

---

## 3. Ringkasan Statistik Kontribusi per Anggota

- **A1 (ML Engineer):** 16 Task selesai (`T1.1`–`T1.4`, `T2.1`–`T2.8`, `T8.1`, `T8.2`, `T8.4`, `T8.6`) — mencakup 100% pipeline data, desain arsitektur CNN kustom, pelatihan 3 skenario, evaluasi test set, export TFLite & model multi-output XAI (`coffee_cnn_xai.tflite` + `head_weights.npz`), referensi morfologi (`morph_reference.json`), dan ekspor sampel deterministik test set.
- **A2 (Backend & Deploy):** 20 Task selesai/siap (`T0.1`–`T0.3`, `T3.1`–`T3.8`, `T6.1`–`T6.6`, `T8.0`, `T8.2`–`T8.4`, `T8.6`, `T8.9`, `T8.12`) — mencakup 100% arsitektur Flask, migrasi SQLite idempoten, REST API, Mode Lot backend (`app/lot.py`), ekspor CSV (`app/export.py`), komputasi XAI (`app/xai.py`), keamanan CSRF/upload, CLI, dan kesiapan deploy PythonAnywhere.
- **A3 (Frontend & QA):** 23 Task selesai (`T4.1`–`T4.11`, `T5.1`–`T5.4`, `T8.3`, `T8.5`, `T8.7`, `T8.8`, `T8.10`, `T8.11`, `T8.13`, `T8.14`) — mencakup 100% implementasi UI sesuai Figma & zona ekstensi v1.1 (`D10`–`D16`), kamera WebRTC, Mode Lot UI (`lot.js`), laporan cetak A4 (`print.css`), aksesibilitas, visual QA, 42 automated pytest tests (coverage `app/` 91,42%), dan 42 skenario black-box testing (`TC-01`–`TC-42`).
