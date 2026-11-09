# Dokumentasi Scrum & Kartu Trello — Proyek KopiGrade (T7.3)

> **Proyek:** KopiGrade — Klasifikasi Mutu Biji Kopi Arabika Menggunakan CNN Kustom Berbasis Web
> **Metodologi:** Scrum (6 Sprint sesuai PRD §13, TASKS §T7.3, & PRD v1.1 §12)

---

## 1. Struktur Kolom & Label Board Trello (PRD §13.1)

### Kolom Board (Lists):
1. **Product Backlog** — Seluruh *user story* dan *task* teknis yang belum masuk sprint aktif.
2. **Sprint Backlog** — Kartu *task* yang dipilih untuk dikerjakan pada sprint berjalan.
3. **In Progress** — Kartu *task* yang sedang dikerjakan oleh PIC (A1 / A2 / A3).
4. **Testing / Review** — Kartu *task* yang sedang diverifikasi dengan `pytest`, Visual QA, atau evaluasi metrik.
5. **Done** — Kartu *task* yang seluruh *Acceptance Criteria*-nya sudah lulus dan di-commit ke Git.

### Label Warna Trello:
- **Hijau (`Dataset`):** `T1.1`–`T1.4`
- **Biru (`Model CNN`):** `T2.1`–`T2.8`, `T8.1`
- **Oranye (`Web Backend`):** `T0.1`–`T0.3`, `T3.1`–`T3.8`, `T8.0`, `T8.2`, `T8.4`, `T8.6`, `T8.9`, `T8.12`
- **Ungu (`Frontend & UI`):** `T4.1`–`T4.11`, `T8.3`, `T8.5`, `T8.7`, `T8.8`, `T8.10`, `T8.11`, `T8.13`
- **Kuning (`Testing & QA`):** `T5.1`–`T5.4`, `T8.14`
- **Merah (`Deploy & Docs`):** `T6.1`–`T6.6`, `T7.1`–`T7.3`, `T8.15`

---

## 2. Rekapitulasi Kartu Trello per Sprint (PRD §13.2)

### Sprint 1: Setup Proyek, Akuisisi & Preprocessing Dataset, Arsitektur Awal CNN, & Spike Deploy
| Judul Kartu Trello | Label | PIC | Checklist Acceptance Criteria | Lampiran Bukti (Attachments) | Status |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **T0.1: Inisialisasi repo & struktur folder** | `Web Backend` | A2 | `[x]` Struktur §3 lengkap<br/>`[x]` `.gitignore` memblokir `data/` & `Dataset/`<br/>`[x]` `docs/PRD.md`, `TASKS.md`, `PROGRESS.md` tersedia | Commit `a7c6645` | **DONE** |
| **T0.2: Environment Python & dependensi** | `Web Backend` | A2 | `[x]` `.venv` siap<br/>`[x]` Versi ter-pin di `requirements*.txt` | Commit `590cc5d` | **DONE** |
| **T0.3: Konfigurasi terpusat (`src/config.py`)** | `Web Backend` | A2 | `[x]` `SEED=42`, `IMG_SIZE=128`, `CLASSES` 4 kelas<br/>`[x]` Path absolut dari root proyek | Commit `0c599b0` | **DONE** |
| **T1.1: Unduh & ekstrak dataset USK-Coffee** | `Dataset` | A1 | `[x]` 4 folder kelas (`defect`, `longberry`, `peaberry`, `premium`) @ 2.000 citra = 8.000 citra<br/>`[x]` `data/raw/SOURCE.md` tercatat | `data/raw/SOURCE.md` | **DONE** |
| **T1.2: Validasi kualitas data (`audit`)** | `Dataset` | A1 | `[x]` 8.000 citra 256×256 RGB valid, korup = 0<br/>`[x]` Duplikat lintas kelas = 0 | `reports/dataset_audit.json` | **DONE** |
| **T1.3: Preprocessing 128×128 & split stratified** | `Dataset` | A1 | `[x]` `src/preprocess.py` tunggal<br/>`[x]` 7.999 unik 128×128 PNG (train=5.599, val=1.200, test=1.200)<br/>`[x]` Kebocoran SHA-1 = 0, `pytest tests/test_preprocess.py` lulus | `data/splits/split.csv` | **DONE** |
| **T1.4: EDA & visualisasi dataset** | `Dataset` | A1 | `[x]` `class_distribution.png` & `sample_grid.png` (≥150 dpi)<br/>`[x]` `dataset_stats.json` | `reports/class_distribution.png`, `reports/sample_grid.png` | **DONE** |
| **T2.1: Pipeline `tf.data` + augmentasi train** | `Model CNN` | A1 | `[x]` Batch `(32,128,128,3)` float32 `[0,1]`<br/>`[x]` Augmentasi hanya di train | `reports/augmentation_preview.png` | **DONE** |
| **T2.2: Definisi arsitektur CNN kustom (S1, S2, S3)** | `Model CNN` | A1 | `[x]` S2/S3 = 617.700 parameter, output `(None,4)`<br/>`[x]` Bebas `keras.applications` / `imagenet` (`pytest tests/test_model.py` lulus) | `src/model.py` | **DONE** |
| **T2.3: Script training CNN (`src/train.py`)** | `Model CNN` | A1 | `[x]` Adam, Categorical Crossentropy, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint<br/>`[x]` Verifikasi 1 epoch S1 sukses | `experiments/S1/config.json` | **DONE** |
| **T6.1: Spike runtime inferensi TFLite PythonAnywhere** | `Deploy & Docs` | A2 | `[x]` Evaluasi `ai-edge-litert` & `tf.lite.Interpreter`<br/>`[x]` Keputusan `MODEL_BACKEND=tflite` (2,36 MB) | `docs/DEPLOY.md` §1 | **DONE** |

---

### Sprint 2: Eksperimen Pelatihan S1–S3, Evaluasi Test Set, Export TFLite, & Notebook
| Judul Kartu Trello | Label | PIC | Checklist Acceptance Criteria | Lampiran Bukti (Attachments) | Status |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **T2.4: Jalankan eksperimen penuh S1, S2, S3** | `Model CNN` | A1 | `[x]` S1 `val_acc=84,92%`, S2 `val_acc=95,08%`, S3 `val_acc=86,75%`<br/>`[x]` Pemilihan model berdasarkan val: **S2 terpilih** | `reports/experiments_summary.csv` | **DONE** |
| **T2.5: Kurva accuracy & loss training** | `Model CNN` | A1 | `[x]` `curves_S1.png`, `curves_S2.png`, `curves_S3.png`<br/>`[x]` `curves_comparison.png` | `reports/curves_S2.png`, `reports/curves_comparison.png` | **DONE** |
| **T2.6: Evaluasi final pada test set (n=1.200)** | `Model CNN` | A1 | `[x]` **Test Accuracy = 95,83%** (≥85%)<br/>`[x]` **Macro F1 = 0,9581** (≥0,85)<br/>`[x]` F1 tiap kelas ≥ 0,9448 (≥0,80) -> **PASS** | `reports/confusion_matrix.png`, `reports/classification_report.md`, `reports/misclassified_grid.png` | **DONE** |
| **T2.7: Export model produksi (`.tflite` & `.keras`)** | `Model CNN` | A1 | `[x]` `coffee_cnn.tflite` = **2,36 MB** (≤10 MB)<br/>`[x]` Paritas argmax Keras vs TFLite = **100,00%** (1.200/1.200) | `model/model_card.json`, `reports/export_parity.json` | **DONE** |
| **T2.8: Notebook dokumentasi training** | `Model CNN` | A1 | `[x]` `notebooks/training_cnn.ipynb` berbahasa Indonesia dengan seluruh output & grafik | `notebooks/training_cnn.ipynb` | **DONE** |

---

### Sprint 3: Implementasi Backend Flask & Antarmuka Frontend Sesuai Figma
| Judul Kartu Trello | Label | PIC | Checklist Acceptance Criteria | Lampiran Bukti (Attachments) | Status |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **T3.1: App factory & konfigurasi Flask** | `Web Backend` | A2 | `[x]` `create_app`, `app/config.py`, `wsgi.py`<br/>`[x]` `GET /` 200 OK | Commit `23c6334` | **DONE** |
| **T3.2: Predictor singleton + preprocessing identik** | `Web Backend` | A2 | `[x]` Lazy singleton + warm-up<br/>`[x]` Memakai `src.preprocess.preprocess`<br/>`[x]` 10 citra test identik 100% | Commit `88dbb37` | **DONE** |
| **T3.3: Skema & lapisan akses database SQLite** | `Web Backend` | A2 | `[x]` `app/schema.sql` & `app/database.py`<br/>`[x]` Parameter binding `?` di semua query | Commit `b331284` | **DONE** |
| **T3.4: Validasi & penyimpanan upload + formatter WIB** | `Web Backend` | A2 | `[x]` 5 kode error Bahasa Indonesia<br/>`[x]` Nama file `uuid4().hex`<br/>`[x]` `format_percent` (`92,4%`) & `format_datetime_wib` | Commit `ecf4fb2` | **DONE** |
| **T3.5: Routes halaman HTML + CSRF & media** | `Web Backend` | A2 | `[x]` Semua route (`/`, `/predict`, `/hasil/<id>`, `/simpan`, `/hapus`, `/riwayat`, `/panduan`, `/media`)<br/>`[x]` Anti path-traversal 404 | Commit `e83035e` | **DONE** |
| **T3.6: Endpoint REST API JSON** | `Web Backend` | A2 | `[x]` `POST /api/predict` (200/400/413/500 JSON)<br/>`[x]` `GET /api/health` | Commit `0a5b150` | **DONE** |
| **T3.7 & T3.8: Error handler, logging, & CLI purge** | `Web Backend` | A2 | `[x]` Handler 404/413/500 HTML & JSON<br/>`[x]` `flask purge-unsaved` & `flask purge-orphans` | Commit `4131de8` | **DONE** |
| **T4.1: Aset SVG Figma, font, & CSS tokens** | `Frontend & UI` | A3 | `[x]` SHA-256 hash 12 SVG identik sumber<br/>`[x]` `tokens.css` & `base.css` | Commit `1915b0c` | **DONE** |
| **T4.2: Layout dasar, tab bar, chip, toast** | `Frontend & UI` | A3 | `[x]` `base.html`, `tab_bar.html`, `chip.html`, `toast.html`, `components.css`, `common.js` | Commit `435bad1` | **DONE** |
| **T4.3: Layar Scan markup & style** | `Frontend & UI` | A3 | `[x]` `scan.html` & `.page-scan` identik `screen-1-scan.png` | `reports/visual_qa/compare-1-scan.png` | **DONE** |
| **T4.4 & T4.5: Kamera WebRTC, crop persegi, & Sheet Tips** | `Frontend & UI` | A3 | `[x]` `scan.js` WebRTC + fallback Galeri + center-square crop<br/>`[x]` `tips_sheet.html` `<dialog>` | `reports/visual_qa/app-5-tips-sheet.png` | **DONE** |
| **T4.6: Layar Hasil klasifikasi** | `Frontend & UI` | A3 | `[x]` `hasil.html` sesuai `screen-2-hasil.png` + kartu keterangan (F-04) + banner low-conf (F-05) | `reports/visual_qa/compare-2-hasil.png`, `app-2-hasil-lowconf.png` | **DONE** |
| **T4.7: Layar Riwayat & filter kelas** | `Frontend & UI` | A3 | `[x]` `riwayat.html` sesuai `screen-3-riwayat.png` + filter pill + empty state | `reports/visual_qa/compare-3-riwayat.png` | **DONE** |
| **T4.8 & T4.9: Layar Panduan & halaman Error** | `Frontend & UI` | A3 | `[x]` `panduan.html` dinamis + zoom confusion matrix<br/>`[x]` `error.html` 404/413/500 | `reports/visual_qa/app-4-panduan.png` | **DONE** |
| **T4.10 & T4.11: Responsif, aksesibilitas, & Visual QA** | `Frontend & UI` | A3 | `[x]` Bebas overflow 320–1280px, touch target ≥44px<br/>`[x]` Side-by-side Visual QA 390×844 | `reports/visual_qa/visual_qa_report.json` | **DONE** |

---

### Sprint 4: Pengujian Komprehensif (Pytest, Black-Box, Performa, Real-World) & Deploy PythonAnywhere
| Judul Kartu Trello | Label | PIC | Checklist Acceptance Criteria | Lampiran Bukti (Attachments) | Status |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **T5.1: Unit & integration test (`pytest`)** | `Testing & QA` | A3 | `[x]` **24 passed**, coverage `app/` = **90,54%** (≥80%) | Commit `cf87bf6` | **DONE** |
| **T5.2: Black-box testing TC-01 s.d. TC-20** | `Testing & QA` | A3 | `[x]` Seluruh 20 skenario berstatus **Valid** | `docs/TESTING.md` §2 | **DONE** |
| **T5.3: Uji performa `/api/predict`** | `Testing & QA` | A3 | `[x]` 10× gambar 3,11 MB: rata-rata inferensi **148,8 ms**, E2E warm **484,4 ms** (≤3 dtk) | `docs/TESTING.md` §3 | **DONE** |
| **T5.4: Uji citra dunia nyata (TC-10)** | `Testing & QA` | A3 | `[x]` 80 sampel uji akurasi **93,75%**<br/>`[x]` 50 citra cacat eksternal `Dataset/` terdeteksi `defect` **82,00%** | `reports/realworld_test.md` | **DONE** |
| **T6.2–T6.6: Panduan & kesiapan deploy PythonAnywhere** | `Deploy & Docs` | A2 | `[x]` `docs/DEPLOY.md` lengkap (WSGI, static mapping, Force HTTPS, scheduled task purge, troubleshooting) | `docs/DEPLOY.md` | **DONE / READY** |

---

### Sprint 5: Dokumentasi Akhir Aplikasi, Rekap Kontribusi, & Export Trello
| Judul Kartu Trello | Label | PIC | Checklist Acceptance Criteria | Lampiran Bukti (Attachments) | Status |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **T7.1: Dokumentasi `README.md`** | `Deploy & Docs` | Semua | `[x]` Arsitektur, screenshot 4 layar, metrik test set, cara jalan lokal & training ulang, sitasi, pernyataan tanpa pretrained | `README.md` | **DONE** |
| **T7.2: Rekap kontribusi anggota (`CONTRIBUTION.md`)** | `Deploy & Docs` | Semua | `[x]` Tabel anggota → task ID → file utama → hash commit Git | `docs/CONTRIBUTION.md` | **DONE** |
| **T7.3: Bahan & kartu Trello (`docs/trello/`)** | `Deploy & Docs` | Semua | `[x]` Pemetaan Sprint 1–6, kartu Trello + checklist + lampiran, serta file CSV impor Trello | `docs/trello/TRELLO_BOARD.md`, `docs/trello/trello_cards_import.csv` | **DONE** |

---

### Sprint 6: Pengembangan 5 Fitur Tambahan Bernilai Tinggi (`F-12` s.d. `F-16` / PRD v1.1)
| Judul Kartu Trello | Label | PIC | Checklist Acceptance Criteria | Lampiran Bukti (Attachments) | Status |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **T8.0: PRD v1.1, config, & migrasi idempoten SQLite** | `Web Backend` | A2 | `[x]` `docs/PRD_v1.1.md` tersimpan<br/>`[x]` Migrasi kolom `batch_id`, `cam_json`, `morph_json`, `is_sample`, `sample_id` + tabel `batches` idempoten<br/>`[x]` `pytest tests/test_migration.py` 4 passed | Commit `589ec72` | **DONE** |
| **T8.1: Export model TFLite multi-output XAI & bobot kepala** | `Model CNN` | A1 | `[x]` `model/coffee_cnn_xai.tflite` (2,36 MB) & `model/head_weights.npz` (134 KB)<br/>`[x]` Paritas 1.200 citra uji `100%` argmax, `max_cam_diff = 2,12e-6 < 1e-4` | `reports/xai_parity.json` (`6e4f53c`) | **DONE** |
| **T8.2: Modul Grad-CAM analitik NumPy (`app/xai.py`)** | `Web Backend` | A1 & A2 | `[x]` `compute_gradcam` aturan rantai NumPy murni (tanpa library XAI eksternal)<br/>`[x]` `render_overlay` aspect-ratio aman | `app/xai.py`, `tests/test_xai.py` (`d2b47c0`) | **DONE** |
| **T8.3: Route `/hasil/<id>/fokus.jpg` & UI toggle Area fokus AI** | `Frontend & UI` | A2 & A3 | `[x]` Single-interpreter di `Predictor`<br/>`[x]` Toggle `Foto` / `Area fokus AI` + `heat-legend` (`D11`) | `reports/visual_qa/v1_1/v1_1-hasil-fokus-mobile.png` (`de68916`) | **DONE** |
| **T8.4: Ekstraksi fitur bentuk & warna (`app/morphology.py`)** | `Web Backend` | A1 & A2 | `[x]` Segmentasi Otsu 2D + LCC union-find (<5 ms)<br/>`[x]` `min_reliable_rate = 100,0%` (≥90%) pada 5.599 citra train | `model/morph_reference.json`, `reports/morph_audit.png` (`46b00d5`) | **DONE** |
| **T8.5: Kartu UI Analisis bentuk & warna (`D13`)** | `Frontend & UI` | A3 | `[x]` 6 metrik `kv-list` + `.color-swatch` + median referensi latih<br/>`[x]` Fallback jujur saat `reliable = false` | `reports/visual_qa/v1_1/v1_1-hasil-foto-mobile.png` (`49b78a2`) | **DONE** |
| **T8.6: Ekspor 8 sampel deterministik test set & endpoint `/sampel/<id>`** | `Web Backend` | A1 & A2 | `[x]` 8 sampel `Random(42)` dari `split == "test"` di `app/static/samples/`<br/>`[x]` `POST /sampel/<id>` & `POST /api/sample/<id>` | `app/static/samples/samples.json` (`2ffd403`) | **DONE** |
| **T8.7: UI Coba Sampel Cepat di Sheet Tips & Panduan** | `Frontend & UI` | A3 | `[x]` 4 chip sampel di Sheet Tips (`D14`) & 8 kartu sampel di Panduan<br/>`[x]` Banner *ground truth* di Hasil (`D12`) | `reports/visual_qa/v1_1/v1_1-tips-samples-mobile.png` (`5b22bea`) | **DONE** |
| **T8.8: Kartu interaktif halaman Panduan (`D16`)** | `Frontend & UI` | A3 | `[x]` Toggle Confusion Matrix `Jumlah`/`Persentase` + tabel metrik per kelas<br/>`[x]` Tabel eksperimen `S1`–`S3` + toggle kurva `Perbandingan`/`Kurva S2` | `reports/visual_qa/v1_1/v1_1-panduan-mobile.png` (`b1f3b3f`) | **DONE** |
| **T8.9: Backend Mode Lot (`app/lot.py`) & filter Riwayat** | `Web Backend` | A2 | `[x]` `POST /api/lot`, `POST /api/predict` (`batch_id`), `POST /api/lot/<id>/selesai`, fallback `POST /lot`<br/>`[x]` Filter `/riwayat?kelas=lot` | `app/lot.py`, `tests/test_lot.py` (`e8e643f`) | **DONE** |
| **T8.10: Layar Unggah Mode Lot (`/lot`) & antrian sekuensial JS** | `Frontend & UI` | A3 | `[x]` Dropzone 2–20 foto, grid thumbnail, bilah progres sekuensial `lot.js`<br/>`[x]` Tautan entri di layar Scan (`D10`) | `reports/visual_qa/v1_1/v1_1-lot-upload-mobile.png` (`207da42`) | **DONE** |
| **T8.11: Layar Hasil Lot (`/lot/<id>`) & integrasi Riwayat** | `Frontend & UI` | A3 | `[x]` Komposisi lot, status `good`/`warn`/`bad`, disclaimer SNI 01-2907-2008<br/>`[x]` Navigasi balik `from=lot` | `reports/visual_qa/v1_1/v1_1-lot-hasil-warn-mobile.png` (`0957907`) | **DONE** |
| **T8.12: Ekspor CSV Riwayat & Lot (`app/export.py`)** | `Web Backend` | A2 | `[x]` Format Excel Indonesia (UTF-8 BOM, `;`, CRLF, desimal koma)<br/>`[x]` Sanitasi injeksi formula CSV (`'`) | `app/export.py`, `tests/test_export_csv.py` (`c22c757`) | **DONE** |
| **T8.13: Laporan siap cetak/PDF A4 (`print.css`)** | `Frontend & UI` | A3 | `[x]` `/hasil/<id>/laporan` & `/lot/<id>/laporan`<br/>`[x]` Stylesheet `@media print` A4 (`print.css`) | `reports/visual_qa/v1_1/v1_1-laporan-lot-a4.png` (`033493e`) | **DONE** |
| **T8.14: Pengujian lengkap pytest, TC-21..TC-42, & Visual QA v1.1** | `Testing & QA` | A3 | `[x]` **42 passed**, coverage `app/` = **91,42%** (≥80%)<br/>`[x]` Black-box TC-21..TC-42 Valid & 14 screenshot Visual QA v1.1 (0 overflow) | Commit `b946f0f` | **DONE** |
| **T8.15: Pembaruan dokumentasi akhir & Trello Sprint 6** | `Deploy & Docs` | Semua | `[x]` `README.md`, `TESTING.md`, `DEPLOY.md`, `CONTRIBUTION.md`, `TRELLO_BOARD.md`, `PROGRESS.md` diperbarui | `docs/` | **DONE** |
