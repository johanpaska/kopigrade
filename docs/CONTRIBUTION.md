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
| **Semua** | `T7.1`–`T7.3` | Dokumentasi `README.md`, `CONTRIBUTION.md`, & artefak Trello | `README.md`, `docs/CONTRIBUTION.md`, `docs/trello/` | *(commit terbaru)* |

---

## 3. Ringkasan Statistik Kontribusi per Anggota

- **A1 (ML Engineer):** 12 Task utama selesai (`T1.1`–`T1.4`, `T2.1`–`T2.8`) — mencakup 100% pipeline data, desain arsitektur CNN kustom, pelatihan 3 skenario, evaluasi test set, export TFLite, dan notebook pelatihan.
- **A2 (Backend & Deploy):** 13 Task utama selesai/siap (`T0.1`–`T0.3`, `T3.1`–`T3.8`, `T6.1`–`T6.6`) — mencakup 100% arsitektur Flask, SQLite, REST API, keamanan CSRF/upload, CLI, dan kesiapan deploy PythonAnywhere.
- **A3 (Frontend & QA):** 15 Task utama selesai (`T4.1`–`T4.11`, `T5.1`–`T5.4`) — mencakup 100% implementasi UI sesuai Figma, kamera WebRTC, aksesibilitas, visual QA, 24 automated pytest tests (coverage 90,54%), dan 20 skenario black-box testing.
