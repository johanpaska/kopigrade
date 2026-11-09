# Log Progres Pengerjaan KopiGrade

| Task | Status | Tanggal | PIC | Bukti Verifikasi |
| :--- | :--- | :--- | :--- | :--- |
| T0.1 | DONE | 2026-11-06 | A2 | Struktur §3 lengkap, `git ls-files \| Select-String "Dataset/\|data/"` kosong |
| T0.2 | DONE | 2026-11-06 | A2 | `.venv` Python 3.12 siap; `TF: 2.21.0 Flask: 3.1.3 PIL: 12.2.0 sklearn: 1.9.0` |
| T0.3 | DONE | 2026-11-06 | A2 | `from src.config import CLASSES` -> `['premium', 'longberry', 'peaberry', 'defect']` |
| T1.1 | DONE | 2026-11-06 | A1 | USK-Coffee diekstrak ke `data/raw/usk-coffee/`: defect=2000, longberry=2000, peaberry=2000, premium=2000 (total 8000); split bawaan digabung per kelas |
| T1.2 | DONE | 2026-11-06 | A1 | `python -m src.prepare_data audit`: 8000 valid (256x256 RGB), korup=0, duplikat=0 (`reports/dataset_audit.json`) |
| T1.3 | DONE | 2026-11-06 | A1 | `process` & `split`: 7999 unik 128x128 PNG (train=5599 [70%], val=1200 [15%], test=1200 [15%]), kebocoran SHA-1=0; `pytest tests/test_preprocess.py` 5 passed |
| T1.4 | DONE | 2026-11-06 | A1 | `python -m src.eda`: menghasilkan `reports/class_distribution.png`, `reports/sample_grid.png`, dan `reports/dataset_stats.json` (160 dpi, label terbaca jelas) |
| T2.1 | DONE | 2026-11-06 | A1 | `python -m src.data --check`: batch `(32, 128, 128, 3)` float32 `[0, 1]`, one-hot `(32, 4)`, val deterministik OK, `reports/augmentation_preview.png` tersimpan |
| T2.2 | DONE | 2026-11-06 | A1 | `pytest tests/test_model.py` 6 passed; S1=4.288.196 params, S2/S3=617.700 params (2,36 MB), output `(None, 4)`, bebas `applications`/`imagenet` |
| T2.3 | DONE | 2026-11-06 | A1 | `python -m src.train --variant S1 --epochs 1` sukses (42,3s); `experiments/S1/{best.keras,config.json,history.csv}` terbentuk |
| T2.4 | DONE | 2026-11-06 | A1 | Eksperimen S1, S2, S3 selesai (`reports/experiments_summary.csv`): S1 val_acc=84,92% (loss=0,4336), S2 val_acc=95,08% (loss=0,1345), S3 val_acc=86,75% (loss=0,3756). Model terpilih: **S2** (val_acc tertinggi & val_loss terendah) |
| T2.5 | DONE | 2026-11-06 | A1 | `python -m src.evaluate --curves-only` menghasilkan `reports/curves_S1.png`, `reports/curves_S2.png`, `reports/curves_S3.png`, dan `reports/curves_comparison.png` |
| T2.6 | DONE | 2026-11-06 | A1 | Evaluasi test set (n=1200, S2): **Accuracy = 95,83%**, **Macro F1 = 0,9581** (Premium F1=0,9500, Longberry F1=0,9755, Peaberry F1=0,9622, Defect F1=0,9448) -> **PASS** (`reports/confusion_matrix.png`, `classification_report.md`, `test_metrics.json`, `misclassified_grid.png`) |
| T2.7 | DONE | 2026-11-06 | A1 | `python -m src.export --verify`: `coffee_cnn.tflite` (2,36 MB), argmax agreement **100,00%** (1200/1200), max diff `4,05e-6`, `labels.json`, `model_card.json`, `export_parity.json` -> **PASS** |
| T2.8 | DONE | 2026-11-06 | A1 | `notebooks/training_cnn.ipynb` tersimpan lengkap beserta output eksekusi dan grafik EDA/kurva/confusion matrix |
| T3.1 | DONE | 2026-11-06 | A2 | `pytest tests/test_routes.py::test_app_starts` PASSED; `create_app`, `app/config.py`, dan `wsgi.py` berjalan (`GET /` 200 OK) |
| T3.2 | DONE | 2026-11-06 | A2 | `pytest tests/test_predictor.py` 4 passed; singleton TFLite/Keras, argmax 10 citra test identik 100%, RGBA/EXIF aman, waktu < 10 ms |
| T3.3 | DONE | 2026-11-06 | A2 | `pytest tests/test_database.py` 3 passed; CRUD, filter, pagination, purge_unsaved, dan semua query memakai parameter binding (`?`) |
| T3.4 | DONE | 2026-11-06 | A2 | `pytest tests/test_routes.py -k "utils or validate_upload"` 2 passed; semua 5 kode error validasi, nama file `uuid4`, `format_percent` (`92,4%`), `format_datetime_wib` (`5 Nov 2026, 09.14`) |
| T3.5 | DONE | 2026-11-06 | A2 | `pytest tests/test_routes.py` 4 passed; semua route (`/`, `/predict`, `/hasil/<id>`, `/simpan`, `/hapus`, `/riwayat`, `/panduan`, `/media`) + CSRF + anti path traversal OK |
| T3.6 | DONE | 2026-11-06 | A2 | `pytest tests/test_api.py` 2 passed; `/api/health` 200 & `/api/predict` (200 JSON, 400 bad_type/corrupt/csrf, 413 >5 MB JSON) |
| T3.7 | DONE | 2026-11-06 | A2 | Error handler 404/413/500 merender `error.html` untuk halaman & JSON untuk `/api/*`; logging INFO per prediksi tanpa data gambar |
| T3.8 | DONE | 2026-11-06 | A2 | `flask purge-unsaved` & `flask purge-orphans` teruji di `tests/test_database.py::test_purge_unsaved_and_orphan_files_and_cli` |
| T4.1 | DONE | 2026-11-06 | A3 | `Get-FileHash`: 12 SVG sumber = tujuan (`Match=True`), `tab-panduan-active.svg` (`stroke="#1f4d3a"`), `tokens.css` & `base.css` siap |
| T4.2 | DONE | 2026-11-06 | A3 | `base.html`, `partials/{tab_bar,toast,chip}.html`, `components.css`, `common.js` sesuai §2.3 |
| T4.3 | DONE | 2026-11-06 | A3 | `scan.html` & `.page-scan` di `pages.css` sesuai `design/screen-1-scan.png`, fallback form `/predict` berfungsi |
| T4.4 | DONE | 2026-11-06 | A3 | `scan.js`: WebRTC `getUserMedia`, fallback Galeri, center-square crop canvas, `POST /api/predict`, cleanup stream & anti double-submit |
| T4.5 | DONE | 2026-11-06 | A3 | `partials/tips_sheet.html` (`<dialog>` bottom sheet, animasi slide-up 200ms, tutup via tombol/backdrop/Esc, fokus kembali) |
| T4.6 | DONE | 2026-11-06 | A3 | `hasil.html` & `.page-hasil` sesuai `design/screen-2-hasil.png` + kartu keterangan kelas (F-04) + banner low confidence <60% (F-05) + simpan/hapus |
| T4.7 | DONE | 2026-11-06 | A3 | `riwayat.html` & `.page-riwayat` sesuai `design/screen-3-riwayat.png` + filter kelas (`?kelas=`) + empty state + pagination |
| T4.8 | DONE | 2026-11-06 | A3 | `panduan.html` & `.page-panduan` memuat data dinamis `labels.json`, `model_card.json` (Akurasi 95,83%, F1 0,9581), modal zoom `confusion_matrix.png`, & tim |
| T4.9 | DONE | 2026-11-06 | A3 | `error.html` (404/413/500) dengan layout aplikasi & tombol kembali ke Scan; flash messages dirender sebagai toast |
| T4.10 | DONE | 2026-11-06 | A3 | Responsif 320/360/390/430/1280px `no_overflow=true`, touch target ≥44×44px, kontras `#5a615c` di atas `#f4f5f2` = `5,82:1` (≥4,5:1), pemeriksaan a11y (`imgs_missing_alt=0`, `small_touch_targets=[]`) di `reports/visual_qa/visual_qa_report.json` |
| T4.11 | DONE | 2026-11-06 | A3 | Visual QA 390×844 selesai (`reports/visual_qa/compare-{1-scan,2-hasil,3-riwayat}.png`); posisi/ukuran identik Figma (penyimpangan terencana D1, D5, F-04/F-05 tercatat) |
| T5.1 | DONE | 2026-11-06 | A3 | `pytest --cov=app --cov=src`: **24 passed**, coverage `app/` = **90,54%** (565/624 statements, melampaui target ≥80%) |
| T5.2 | DONE | 2026-11-06 | A3 | Black-box testing TC-01 s.d. TC-20 semuanya **Valid** dan terdokumentasi di `docs/TESTING.md` |
| T5.3 | DONE | 2026-11-06 | A3 | Uji performa 10× `/api/predict` (payload 3,11 MB): inferensi rata-rata **148,8 ms** (0,15 dtk), E2E warm rata-rata **484,4 ms** (0,48 dtk) ≤ 3 detik -> **PASS** (`docs/TESTING.md`) |
| T5.4 | DONE | 2026-11-06 | A3 | Uji citra dunia nyata (`reports/realworld_test.md`): 80 sampel uji akurasi **93,75%** (75/80), 50 sampel cacat lintas-domain `Dataset/` terdeteksi `defect` **82,00%** (41/50) beserta analisis domain shift |
| T6.1 | DONE | 2026-11-06 | A2 | Spike runtime TFLite (`ai-edge-litert` di Linux PA / `tf.lite.Interpreter` system-site-packages) terdokumentasi di `docs/DEPLOY.md` & `requirements.txt` (`MODEL_BACKEND=tflite`, model 2,36 MB) |
| T6.2 | READY (Menunggu Akun GitHub User) | 2026-11-06 | A2 | Seluruh artefak produksi (`model/*.tflite`, `model/*.json`, `app/static/reports/*.png`) sudah ter-commit dan `data/`, `Dataset/`, `uploads/`, `instance/` bebas dari git index; siap `git push` |
| T6.3 | READY (Menunggu Akun PA User) | 2026-11-06 | A2 | Konfigurasi WSGI, virtualenv `--system-site-packages`, static mapping `/static/`, dan Force HTTPS siap di `docs/DEPLOY.md` §3 |
| T6.4 | READY (Menunggu Akun PA User) | 2026-11-06 | A2 | Checklist smoke test online & kesehatan `/api/health` siap di `docs/DEPLOY.md` §4 |
| T6.5 | READY (Menunggu Akun PA User) | 2026-11-06 | A2 | Perintah daily scheduled task `flask --app wsgi purge-unsaved && ... purge-orphans` siap di `docs/DEPLOY.md` §5 |
| T6.6 | DONE | 2026-11-06 | A2 | Prosedur update (`git pull` -> `reload`), ganti model, perpanjangan 3 bulanan PA, & troubleshooting lengkap di `docs/DEPLOY.md` §6 |
| T7.1 | DONE | 2026-11-06 | Semua | `README.md` lengkap (deskripsi, screenshot 4 layar, fitur, tech stack, arsitektur CNN, metrik 95,83%, cara jalan lokal & training ulang, tim, sitasi, pernyataan tanpa pretrained) |
| T7.2 | DONE | 2026-11-06 | Semua | `docs/CONTRIBUTION.md` berisi pemetaan lengkap anggota (A1, A2, A3) → task ID → file utama → hash commit Git |
| T7.3 | DONE | 2026-11-06 | Semua | `docs/trello/TRELLO_BOARD.md` & `docs/trello/trello_cards_import.csv` berisi pemetaan Sprint 1–5, kartu Trello, checklist acceptance criteria, & referensi lampiran |
| T8.0 | DONE | 2026-11-09 | A2 | `pytest tests/test_migration.py tests/test_database.py` 4 passed; migrasi skema v1.0 → v1.1 (`batches`, `batch_id`, `cam`, `morph`, `source`, `true_label`) idempoten & konfigurasi baru aktif |
| T8.1 | DONE | 2026-11-09 | A1 | `python -m src.export_xai --verify` PASS: `coffee_cnn_xai.tflite` (2,36 MB), `head_weights.npz` (134 KB), argmax agreement 100%, max diff probs `0.0`, max diff NumPy head `3.58e-7`, max diff CAM vs GradientTape `2.12e-6` |
| T8.2 | DONE | 2026-11-09 | A1 | `pytest tests/test_xai.py` 4 passed; modul `app/xai.py` menghitung Grad-CAM analitik & overlay bicubic sesuai colormap token §3.1 |
| T8.3 | DONE | 2026-11-09 | A2/A3 | `pytest tests/test_xai.py` 5 passed; integrasi Predictor satu interpreter XAI, route `GET /hasil/<id>/fokus.jpg`, serta `view-toggle` & `heat-legend` di Hasil |
| T8.4 | DONE | 2026-11-09 | A1 | `pytest tests/test_morphology.py` 5 passed; `morph_reference.json` & `morph_audit.png` terbentuk dari split train (5.599 citra, `reliable_rate` 100% semua kelas, gerbang kualitas FR-16.5 PASS) |
| T8.5 | DONE | 2026-11-09 | A3 | `pytest tests/test_morphology.py` 6 passed (TC-40 & TC-41); kartu "Analisis bentuk & warna" (`kv-list`, `color-swatch`, pembanding median train, fallback `reliable=False`) tampil di Hasil |
| T8.6 | DONE | 2026-11-09 | A2 | `pytest tests/test_samples.py` 2 passed; 8 sampel test set (`samples.json`, SHA-1 terverifikasi), aset grafik laporan & `model/experiments.json`, route `/sampel/<id>` & `/api/sample/<id>`, serta banner ground-truth |
| T8.7 | DONE | 2026-11-09 | A3 | `pytest tests/test_samples.py` 2 passed (TC-36 & TC-37); chip sampel cepat di Sheet Tips (`tips_sheet.html` + `scan.js`) dan kartu "5. Coba dengan sampel" (grid 8 sampel + kredit USK-Coffee) di Panduan |
| T8.8 | DONE | 2026-11-09 | A3 | `pytest tests/test_samples.py` 2 passed (TC-38 & TC-39); Panduan interaktif: toggle Confusion Matrix (`Jumlah`/`Persentase`), tabel metrik per kelas (`model_card.json`), tabel eksperimen (`S1`/`S2`/`S3` dari `experiments.json`), dan toggle kurva (`Perbandingan`/`Kurva S2`) |
| T8.9 | DONE | 2026-11-09 | A2 | `pytest tests/test_lot.py` 2 passed; blueprint `app/lot.py`, integrasi `batch_id` di `/api/predict`, batas ambang status lot 5,0%/15,0%, fallback form tanpa JS, dan purge lot |
| T8.10 | DONE | 2026-11-09 | A3 | `pytest tests/test_lot.py` 2 passed (TC-24–TC-28); UI unggah lot (`lot.html`), pengiriman berurutan & validasi di `lot.js`, serta link entri di layar Scan (D10) |
| T8.11 | DONE | 2026-11-09 | A3 | `pytest tests/test_lot.py` 2 passed (TC-29–TC-31); UI Hasil lot (`lot_hasil.html`), filter Riwayat "Lot" (D15), serta tampilan item lot di Hasil (`from=lot`) |
| T8.12 | DONE | 2026-11-09 | A2 | `pytest tests/test_export_csv.py` 2 passed (TC-32 & TC-33); ekspor CSV Riwayat & Lot dengan UTF-8 BOM, pemisah `;`, desimal koma, CRLF, dan proteksi CSV injection |
| T8.13 | DONE | 2026-11-09 | A3 | `pytest tests/test_export_csv.py` 2 passed (TC-34 & TC-35); halaman laporan siap cetak `/hasil/<id>/laporan` & `/lot/<id>/laporan` beserta stylesheet A4 `@media print` (`print.css`) |
| T8.14 | DONE | 2026-11-09 | A3 | `pytest --cov=app --cov=src` 42 passed (coverage `app/` 91,42% ≥ 80%), perluasan uji larangan library XAI/segmentasi, verifikasi black-box TC-21..TC-42, & 14 tangkapan layar Visual QA v1.1 di `reports/visual_qa/v1_1/` (0 overflow 320–1280px) |
| T8.15 | DONE | 2026-11-09 | Semua | Pembaruan `README.md` (fitur v1.1, parameter trainable 616.292, sitasi USK-Coffee), `docs/TESTING.md` (42 tests, TC-21..TC-42), `docs/DEPLOY.md`, `docs/CONTRIBUTION.md`, `docs/trello/` Sprint 6, `reports/realworld_test.md` (17 folder Dataset/), & `docs/PROGRESS.md` |
