# TASKS: Aplikasi KopiGrade (Klasifikasi Mutu Biji Kopi Arabika, CNN Kustom, Web)

> Turunan dari PRD (§4 s.d. §10, §16, §17) dan desain Figma `3CRVn4oC55KPRpiu4bJ9o7` (frame **1. Scan**, **2. Hasil**, **3. Riwayat**).
> **Lingkup:** aplikasi saja (dataset, model, web, uji, deploy). **Jurnal, laporan, dan PPT tidak termasuk.**
> Workspace: `c:\Users\Lenovo\Documents\AIT`

---

## 0. Aturan Wajib untuk Agent

1. **Kerjakan task berurutan sesuai ID** dan cek kolom *Depends* sebelum mulai. Task tidak boleh dimulai kalau dependensinya belum `DONE`.
2. **Setiap task selesai jika SEMUA acceptance criteria terpenuhi dan perintah verifikasi lulus.** Tempel output verifikasi ke log progres (`docs/PROGRESS.md`).
3. **Larangan mutlak (syarat dosen #7):**
   - Tidak boleh `import` dari `tensorflow.keras.applications`, `keras_cv`, `torchvision.models`, `timm`, `transformers`, `ultralytics`, atau API AI pihak ketiga.
   - Tidak boleh `weights='imagenet'` atau memuat bobot pretrained apa pun. Semua bobot **random init**.
4. **Test set hanya dipakai di T2.6** (evaluasi final). Test set dilarang dipakai untuk tuning, early stopping, atau pemilihan skenario (gunakan val).
5. **Preprocessing training dan inferensi wajib memakai fungsi yang sama** (`src/preprocess.py`). Jangan menulis ulang logika resize atau normalisasi di tempat lain.
6. **Desain:** implementasi UI wajib mengikuti §2 (Design Spec) dan screenshot di `design/`. Aset SVG wajib diambil dari `design/assets/` (sudah diunduh, URL Figma akan kedaluwarsa). Jangan menggambar ulang atau mengganti aset.
7. **Bahasa UI:** Bahasa Indonesia, format angka desimal pakai koma (`92,4%`), waktu dalam **WIB (Asia/Jakarta)**.
8. **Commit Git per task** dengan format `T<id>: <ringkasan>`, misalnya `T3.2: predictor singleton + preprocessing`.
9. **Kontribusi anggota (syarat dosen #9):** kolom **PIC** di setiap fase menunjukkan anggota penanggung jawab. Commit sebaiknya dilakukan oleh akun Git anggota tersebut.
10. Kalau ada ambiguitas yang tidak terjawab dokumen ini, **berhenti dan tanya ke user**, jangan menebak.

### PIC (sesuai PRD §12)
| Kode | Peran |
| :--- | :--- |
| **A1** | ML Engineer: dataset, model, evaluasi |
| **A2** | Backend & Deploy: Flask, DB, PythonAnywhere |
| **A3** | Frontend & QA: UI, JS kamera, testing |

---

## 1. Keputusan Desain & Asumsi (Sudah Ditetapkan)

| # | Keputusan | Alasan |
| :--- | :--- | :--- |
| D1 | Label "Mutu 1–4" di Figma dipetakan ke: **Mutu 1 = Premium, Mutu 2 = Longberry, Mutu 3 = Peaberry, Mutu 4 = Defect**. UI menampilkan **nama kelas asli**, sedangkan warna chip mengikuti urutan Mutu 1–4. | Figma memakai placeholder, sedangkan topik memakai nama kelas. Warna Figma (hijau → olive → amber → merah) cocok dengan urutan mutu. |
| D2 | Dataset utama **USK-Coffee** (4 kelas). Folder `Dataset/` (17 kelas cacat) **tidak dipakai untuk training**, hanya opsional untuk uji tambahan kelas Defect (T5.4). | Sesuai topik, dan menghindari bias domain. |
| D3 | Simpan riwayat bersifat **eksplisit** (tombol "Simpan ke riwayat" di Hasil). Prediksi yang belum disimpan dihapus otomatis setelah 24 jam. | Sesuai desain Figma. |
| D4 | Urutan baris probabilitas di Hasil: **descending** berdasarkan probabilitas. Baris teratas diberi warna `#1f4d3a`, baris lain `#8e968f`. | Sesuai screenshot Hasil. |
| D5 | Layar **Panduan** dan sheet **Tips** belum ada di Figma, jadi dibuat dengan design system yang sama (§2.5). Halaman "Tentang Model" dan "Tim" dari PRD digabung sebagai **section di Panduan**. | Tab bar Figma hanya 3 tab. |
| D6 | Layout **mobile-first** dengan lebar konten 390 px. Di desktop, konten ditaruh di tengah dengan `max-width: 430px`, dan latar luar memakai warna `#e9ebe6`. | Desain adalah frame mobile 390×844. |
| D7 | Input citra 128×128 RGB, dinormalisasi /255. Resize dilakukan **sekali** dengan Pillow (`BILINEAR`) saat membuat `data/processed`, dan fungsi yang sama dipakai saat inferensi. | Hasil training dan inferensi dijamin identik. |
| D8 | Backend inferensi di server: **TFLite** (prioritas) atau Keras (fallback), ditentukan di T6.1. Model dimuat sekali per proses. | Disk free PythonAnywhere hanya 512 MB, sementara TensorFlow penuh ±500 MB. |
| D9 | Ambang **confidence rendah = 60%**. Di bawah ambang ini muncul banner peringatan di Hasil. | PRD F-05. |

---

## 2. Design Spec (Sumber: Figma)

Referensi visual: `design/screen-1-scan.png`, `design/screen-2-hasil.png`, `design/screen-3-riwayat.png`.
Referensi kode mentah (React+Tailwind, **bukan untuk dipakai langsung**): `design/figma-ref-*.jsx.txt`.

### 2.1 Design Tokens (wajib jadi CSS custom properties di `tokens.css`)
| Token | Nilai | Pemakaian |
| :--- | :--- | :--- |
| `--color-bg` | `#f4f5f2` | Latar halaman |
| `--color-surface` | `#ffffff` | Kartu, tab bar, tombol sekunder, chip filter non-aktif |
| `--color-text` | `#1b1f1c` | Teks utama |
| `--color-text-muted` | `#5a615c` | Subjudul, label kecil, tab non-aktif |
| `--color-primary` | `#1f4d3a` | Tombol primer, border tombol sekunder, tab aktif, bar teratas, judul kelas |
| `--color-dark` | `#1b1f1c` | Viewfinder, kotak foto, thumbnail |
| `--color-border` | `#dde1dc` | Border atas tab bar |
| `--color-track` | `#e3e6e1` | Track progress bar |
| `--color-bar-muted` | `#8e968f` | Isi bar selain yang teratas |
| `--color-desktop-bg` | `#e9ebe6` | Latar luar di desktop (D6) |
| `--chip-premium-bg` / `-fg` | `#ddebe3` / `#1f4d3a` | Mutu 1 |
| `--chip-longberry-bg` / `-fg` | `#e8ecd8` / `#4b5a12` | Mutu 2 |
| `--chip-peaberry-bg` / `-fg` | `#f6e8cf` / `#7a4b0b` | Mutu 3 |
| `--chip-defect-bg` / `-fg` | `#f4dad3` / `#8a2c16` | Mutu 4 |
| `--radius-xl` | `24px` | Viewfinder |
| `--radius-lg` | `20px` | Kartu hasil, kotak foto hasil, chip keyakinan |
| `--radius-md` | `16px` | Item riwayat |
| `--radius-btn` | `14px` | Tombol, chip kelas |
| `--radius-sm` | `12px` | Tombol kembali, thumbnail |
| `--radius-pill` | `22px` | Chip filter |
| `--space-page` | `24px` | Padding horizontal halaman |

### 2.2 Tipografi
Font: **Plus Jakarta Sans** (Google Fonts, weight 400/600/700/800), fallback `system-ui, sans-serif`.

| Gaya | Size / Weight / Line-height | Contoh |
| :--- | :--- | :--- |
| Page title | 24 / 800 / normal | "Periksa mutu biji kopi", "Riwayat" |
| Header title (dengan back) | 20 / 700 | "Hasil klasifikasi" |
| Subtitle | 14 / 400 / 1.5, muted | "Foto biji kopi arabika…" |
| Hasil kelas besar | 40 / 800, primary | "Premium" |
| Label kecil | 13 / 400, muted | "Prediksi mutu", "Probabilitas tiap kelas" |
| Body | 14 / 400 | Nama kelas di baris probabilitas |
| Body bold | 14 / 700 | Persentase, chip keyakinan |
| Item title | 15 / 700 | Nama kelas di item riwayat |
| Caption | 12 / 400 / 1.4, muted | Tanggal, "Model CNN kustom · input 128×128" |
| Tab label | 12 / 600 | Scan / Riwayat / Panduan |
| Button | 16 / 700 | "Galeri", "Simpan ke riwayat" |
| Chip | 13 / 700 (kelas), 13 / 600 (filter) | |

### 2.3 Komponen
| Komponen | Spesifikasi |
| :--- | :--- |
| `btn-primary` | h 52, w 100%, bg primary, teks putih 16/700, radius 14. State: hover `filter: brightness(1.1)`, active `scale(.98)`, disabled opacity .5, focus-visible outline 3px `#1f4d3a55` |
| `btn-secondary` | h 52, bg putih, border 1.5px primary, teks primary 16/700, radius 14. Varian `btn-secondary--compact` w 96 |
| `shutter` | 76×76, aset `shutter.svg`, berupa `<button aria-label="Ambil foto">` |
| `tab-bar` | Fixed bottom, bg putih, border-top 1px `--color-border`, padding 8/8/16 + `env(safe-area-inset-bottom)`, berisi 3 item flex-1 h 52 kolom gap 4. Ikon 22×22, label 12/600. Aktif: warna primary + ikon `*-active.svg`; non-aktif: muted + ikon `*-inactive.svg` |
| `back-btn` | 44×44, bg putih, radius 12, ikon `icon-back.svg` 22×22 |
| `card` | bg putih, radius 20, padding 20, gap 12 |
| `chip-confidence` | bg `#ddebe3`, teks primary 14/700, padding 8/12, radius 20 |
| `chip-class` | padding 6/10, radius 14, 13/700, warna per kelas (§2.1) |
| `chip-filter` | h 44, padding 0 14, radius 22, 13/600. Aktif: bg primary, teks putih. Non-aktif: bg putih, teks `--color-text`. Baris filter: `overflow-x: auto`, gap 8, scrollbar disembunyikan |
| `prob-row` | Flex gap 12: label (w 58→**auto, min 80**, 14/400) · track (flex 1, h 10, radius 5, bg track) dengan isi (width = prob%, radius 5) · persen (w 52, kanan, 14/700) |
| `history-item` | bg putih, radius 16, padding 12, gap 14: thumbnail 56×56 (radius 12, bg dark, `object-fit: cover`) · teks (title 15/700 + caption 2 baris) · chip-class |
| `bean-placeholder` | Aset `bean.svg` diputar -30°, dipakai di tengah viewfinder/foto saat belum ada gambar |

> [!NOTE]
> Label kelas "Longberry" lebih panjang dari "Mutu 1". Lebar label di `prob-row` boleh disesuaikan (min 80 px) dan track menjadi `flex:1`. Ini satu-satunya penyimpangan ukuran yang diizinkan.

### 2.4 Layar dari Figma
**Layar 1: Scan (`/`)**, dari atas ke bawah:
1. Header (pt 28, pb 12, px 24, gap 6): title + subtitle.
2. Viewfinder (pt 8, px 24): kotak h 380, bg dark, radius 24, overflow hidden, dengan isi berlapis:
   - `<video>` kamera belakang (object-fit cover) jika tersedia, atau `bean-placeholder` 110×110 di tengah jika tidak.
   - Overlay `viewfinder-frame.svg` (sudut putih) di atas video, `pointer-events:none`.
   - Teks kecil 12px putih opacity .85 di bawah tengah (`top: 316px`): "[Pratinjau kamera]" diganti status dinamis ("Arahkan kamera ke 1 biji kopi" / "Kamera tidak tersedia, gunakan Galeri").
3. Kontrol (pt 28, px 24, justify-between, align center): `Galeri` (secondary compact) · `shutter` · `Tips` (secondary compact).
4. Spacer, lalu Tab bar (Scan aktif).

**Layar 2: Hasil (`/hasil/<id>`)**:
1. Header: back-btn + "Hasil klasifikasi" (gap 12, pt 28, pb 12, px 24).
2. Foto (pt 4, px 24): kotak h 170, bg dark, radius 20, berisi `<img>` foto upload (`object-fit: contain`).
3. Kartu hasil (pt 16, px 24): "Prediksi mutu" → baris (nama kelas 40/800 + chip-confidence "Yakin 92,4%") → "Probabilitas tiap kelas" → 4 `prob-row` (gap 12).
4. **[Tambahan PRD F-04]** Kartu keterangan kelas (pt 12, px 24): chip-class + deskripsi 14/400 + rekomendasi 14/700. Gaya `card`.
5. **[Tambahan PRD F-05]** Banner confidence rendah (jika < 60%): bg `#f6e8cf`, teks `#7a4b0b` 13/600, radius 14, padding 12, di atas kartu hasil.
6. Caption tengah: "Model CNN kustom · input 128×128".
7. Spacer, lalu Aksi (px 24, pb 28, gap 10): `Simpan ke riwayat` (primary) dan `Scan ulang` (secondary).
   - Jika item **sudah disimpan**: tombol primer berubah menjadi "Tersimpan ✓" (disabled), dan tombol sekunder tetap "Scan ulang". Tambahkan tautan teks kecil "Hapus dari riwayat" (warna `#8a2c16`).
8. Layar Hasil **tidak memiliki tab bar** (sesuai Figma).

**Layar 3: Riwayat (`/riwayat`)**:
1. Header: "Riwayat" + "Hasil klasifikasi yang sudah tersimpan."
2. Filter (pt 4, pb 12, px 24): `Semua` · `Premium` · `Longberry` · `Peaberry` · `Defect` (scroll horizontal). Filter memakai query `?kelas=`.
3. Daftar (px 24, gap 10): `history-item`. Caption baris 1: "5 Nov 2026, 09.14", baris 2: "Yakin 92,4%". Klik item membuka `/hasil/<id>`.
4. Empty state (jika kosong): bean-placeholder di lingkaran dark 80px, teks "Belum ada riwayat" 15/700 + "Hasil yang kamu simpan akan muncul di sini." 13/400 muted + `btn-primary` "Mulai scan".
5. Pagination sederhana: 20 item per halaman, tombol "Muat lebih banyak" (secondary).
6. Tab bar (Riwayat aktif). Daftar diberi `padding-bottom` setinggi tab bar.

### 2.5 Layar/Komponen Tambahan (Mengikuti Design System)
**Layar 4: Panduan (`/panduan`)**. Tab Panduan aktif. Header "Panduan" + subtitle "Cara memakai aplikasi dan tentang model." Isinya berupa section dalam `card` (gap 12 antar kartu):
1. **Cara mengambil foto**: daftar bernomor (1 biji per foto, latar polos terang/putih, cahaya merata tanpa bayangan keras, jarak dekat sampai biji memenuhi ±50% bingkai, fokus tajam).
2. **Kelas mutu**: 4 baris, masing-masing chip-class + 1 kalimat ciri (dari `labels.json`).
3. **Tentang model**: arsitektur ringkas (4 blok Conv, ±0,6 jt parameter, input 128×128), dataset (USK-Coffee, jumlah per split), metrik test (accuracy, macro F1, dibaca dari `model/model_card.json`), gambar `confusion_matrix.png` (klik untuk memperbesar).
4. **Tim**: nama, NIM, peran (dari `app/config.py` → `TEAM`).
5. Footer caption: versi model + tanggal training.

**Sheet Tips (dari tombol Tips di Scan)**: bottom sheet (bg putih, radius 24 24 0 0, padding 24, `max-height: 80vh`). Isinya judul "Tips foto" 20/700 + 4 tips (ikon ✓ primary + teks 14/400) + `btn-primary` "Mengerti". Menutup sheet: klik backdrop (`rgba(27,31,28,.5)`), tombol, atau `Esc`. Pakai `<dialog>`.

**Overlay loading (saat prediksi)**: di atas viewfinder, berupa lapisan semi-transparan `rgba(27,31,28,.7)` + spinner putih + teks "Menganalisis…". Semua tombol disabled selama proses berlangsung.

**Toast error**: di atas tab bar, bg `#1b1f1c`, teks putih 14/600, radius 14, auto hilang 4 detik, dengan `role="alert"`.

**Halaman error 404/413/500**: layout base, judul + pesan + `btn-primary` "Kembali ke Scan".

---

## 3. Struktur Proyek Target

```
AIT/
├── Dataset/                      # (existing, 17 kelas) jangan diubah
├── data/                         # gitignored
│   ├── raw/usk-coffee/{defect,longberry,peaberry,premium}/
│   ├── processed/{defect,...}/   # 128x128 PNG
│   └── splits/split.csv          # filepath,label,split,sha1
├── design/                       # SUDAH ADA: screenshot, aset SVG, referensi Figma
├── docs/  PRD.md, TASKS.md, PROGRESS.md, DEPLOY.md, TESTING.md
├── src/   __init__.py, config.py, preprocess.py, prepare_data.py, data.py,
│          model.py, train.py, evaluate.py, export.py, eda.py
├── notebooks/training_cnn.ipynb
├── experiments/<S1|S2|S3>/       # history.csv, best.keras, config.json (gitignored kecuali csv/json)
├── model/  coffee_cnn.tflite, coffee_cnn.keras, labels.json, model_card.json
├── reports/ (png, json, md hasil evaluasi)
├── app/
│   ├── __init__.py (create_app), config.py, routes.py, api.py, predictor.py,
│   ├── database.py, storage.py, utils.py, cli.py
│   ├── templates/ base.html, scan.html, hasil.html, riwayat.html, panduan.html,
│   │              error.html, partials/{tab_bar,tips_sheet,toast,chip}.html
│   └── static/ css/{tokens,base,components,pages}.css, js/{scan,hasil,riwayat,common}.js,
│               img/ (aset dari design/assets), reports/confusion_matrix.png
├── instance/kopigrade.sqlite     # gitignored
├── uploads/                      # gitignored (di luar static, disajikan via route)
├── tests/ test_preprocess.py, test_model.py, test_predictor.py, test_database.py,
│          test_routes.py, test_api.py, fixtures/
├── wsgi.py
├── requirements.txt              # app/prod (ringan)
├── requirements-train.txt        # training (tensorflow, sklearn, matplotlib, seaborn)
├── requirements-dev.txt          # pytest
├── .gitignore  README.md
```

---

## FASE 0: Setup Proyek (PIC: A2)

### T0.1 Inisialisasi repo & struktur folder
- **Depends:** –
- **Langkah:**
  1. `git init` di `AIT/`, lalu buat semua folder di §3 (pakai `.gitkeep` untuk folder kosong).
  2. Buat `.gitignore` berisi: `data/`, `Dataset/`, `experiments/**/*.keras`, `instance/`, `uploads/`, `__pycache__/`, `.venv/`, `*.pyc`, `.ipynb_checkpoints/`, `.env`.
  3. Salin PRD ke `docs/PRD.md` dan dokumen ini ke `docs/TASKS.md`. Buat `docs/PROGRESS.md` (tabel: Task, Status, Tanggal, PIC, Bukti verifikasi).
- **Acceptance:** struktur sesuai §3, `git status` bersih setelah commit pertama, dan folder `Dataset/` & `data/` tidak ter-track.
- **Verifikasi:** `git ls-files | Select-String "Dataset/|data/"` harus kosong.

### T0.2 Environment Python & dependensi
- **Depends:** T0.1
- **Langkah:**
  1. Gunakan Python **3.10 atau 3.11** (kompatibel dengan PythonAnywhere & TF). Buat `.venv`.
  2. `requirements-train.txt`: `tensorflow==2.15.*` (atau versi terbaru yang mendukung Python lokal), `numpy`, `pillow`, `scikit-learn`, `matplotlib`, `seaborn`, `pandas`, `tqdm`.
  3. `requirements.txt` (prod, **tanpa tensorflow**): `flask>=3.0`, `pillow`, `numpy`, `python-dotenv`. Paket runtime TFLite ditambahkan di T6.1 setelah spike.
  4. `requirements-dev.txt`: `-r requirements.txt`, `pytest`, `pytest-cov`.
  5. Pin semua versi (`==`) setelah install berhasil.
- **Acceptance:** `pip install -r requirements-train.txt -r requirements-dev.txt` sukses.
- **Verifikasi:** `python -c "import tensorflow as tf, flask, PIL, sklearn; print(tf.__version__)"`.

### T0.3 Konfigurasi terpusat
- **Depends:** T0.2
- **File:** `src/config.py`
- **Isi wajib:**
  ```python
  SEED = 42
  IMG_SIZE = 128
  CLASSES = ["premium", "longberry", "peaberry", "defect"]   # urutan index model, JANGAN diubah setelah training
  CLASS_DISPLAY = {"premium": "Premium", "longberry": "Longberry", "peaberry": "Peaberry", "defect": "Defect"}
  SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
  RAW_DIR, PROCESSED_DIR, SPLIT_CSV, EXPERIMENTS_DIR, MODEL_DIR, REPORTS_DIR  # pathlib.Path absolut dari root proyek
  ```
- **Acceptance:** semua script `src/` mengimpor path & konstanta hanya dari sini.
- **Verifikasi:** `python -c "from src.config import CLASSES; print(CLASSES)"`.

---

## FASE 1: Dataset (PIC: A1)

### T1.1 Unduh USK-Coffee
- **Depends:** T0.3
- **Langkah:**
  1. **Langkah manual oleh user:** unduh USK-Coffee Dataset dari Kaggle (cari "USK-Coffee") atau comvislab-usk.org. Agent **tidak boleh** memakai kredensial Kaggle kecuali user menyediakannya sendiri.
  2. Ekstrak ke `data/raw/usk-coffee/`. Nama folder kelas dinormalisasi ke huruf kecil: `defect`, `longberry`, `peaberry`, `premium`. Kalau dataset sudah punya split bawaan (train/val/test), **gabungkan dulu** per kelas (split ulang di T1.3 agar terkontrol), dan catat di `docs/PROGRESS.md`.
  3. Catat URL sumber, versi, lisensi, dan tanggal unduh di `data/raw/SOURCE.md` (ikut di-commit dengan `git add -f`).
- **Acceptance:** 4 folder kelas ada, masing-masing ±2.000 file gambar.
- **Verifikasi:** perintah PowerShell untuk menghitung file per folder, lalu tempel hasilnya ke PROGRESS.

### T1.2 Validasi kualitas data
- **Depends:** T1.1
- **File:** `src/prepare_data.py` (fungsi `audit()`), output `reports/dataset_audit.json`
- **Langkah:**
  1. Untuk setiap file: buka dengan Pillow (`Image.open().verify()`, lalu buka ulang), catat format, mode, dan ukuran.
  2. Deteksi file korup/non-gambar dan **pindahkan** ke `data/raw/_rejected/` (jangan hapus).
  3. Hitung SHA-1 isi file untuk mendeteksi **duplikat persis**. Duplikat lintas kelas ditandai dan dikeluarkan (label ambigu), sedangkan duplikat dalam kelas cukup disisakan 1.
  4. Simpan ringkasan: jumlah per kelas sebelum/sesudah, jumlah korup, jumlah duplikat, distribusi resolusi, dan mode warna.
- **Acceptance:** `dataset_audit.json` lengkap, tidak ada file korup tersisa, dan duplikat lintas kelas = 0.
- **Verifikasi:** `python -m src.prepare_data audit` mencetak tabel ringkas.

### T1.3 Preprocessing & split stratified
- **Depends:** T1.2
- **File:** `src/preprocess.py`, `src/prepare_data.py` (fungsi `process()` & `split()`)
- **Langkah:**
  1. `src/preprocess.py` adalah **satu-satunya sumber kebenaran**:
     ```python
     def load_image(src) -> PIL.Image          # path / bytes / file-like; terapkan ImageOps.exif_transpose
     def to_model_image(img) -> PIL.Image      # RGBA/P/L -> RGB (RGBA di-composite ke latar putih), resize (128,128) Image.BILINEAR
     def to_array(img) -> np.ndarray           # float32 (128,128,3) / 255.0
     def preprocess(src) -> np.ndarray         # gabungan, shape (1,128,128,3)
     ```
  2. `process()`: terapkan `load_image` + `to_model_image` ke semua gambar raw, lalu simpan sebagai **PNG** di `data/processed/<kelas>/<nama>.png`.
  3. `split()`: stratified split 70/15/15 dengan `sklearn.model_selection.train_test_split` dua tahap, `random_state=SEED`, `stratify=label`. Tulis `data/splits/split.csv` (kolom `filepath,label,split,sha1`).
  4. **Cek kebocoran:** pastikan tidak ada `sha1` yang muncul di lebih dari satu split.
- **Acceptance:** proporsi tiap kelas di tiap split selisihnya ≤ 1% dari target, kebocoran = 0, dan semua gambar processed berukuran 128×128 RGB.
- **Verifikasi:** `python -m src.prepare_data process && python -m src.prepare_data split` mencetak tabel kelas × split. Lalu jalankan `pytest tests/test_preprocess.py` (lihat T5.1).

### T1.4 EDA & visualisasi dataset
- **Depends:** T1.3
- **File:** `src/eda.py`, output `reports/class_distribution.png`, `reports/sample_grid.png`, `reports/augmentation_preview.png` (dibuat setelah T2.1)
- **Langkah:** bar chart jumlah per kelas per split, grid 4×6 contoh gambar per kelas (dengan judul kelas), serta statistik mean/std RGB per kelas (`reports/dataset_stats.json`).
- **Acceptance:** 2 PNG pertama ada, terbaca jelas, dan dpi ≥ 150 (untuk Trello & laporan).
- **Verifikasi:** buka file dan pastikan label kelas terbaca.

---

## FASE 2: Model CNN Kustom (PIC: A1)

### T2.1 Pipeline data `tf.data` + augmentasi
- **Depends:** T1.3
- **File:** `src/data.py`
- **Langkah:**
  1. `make_dataset(split, batch_size=32, augment=False, shuffle=False)` membaca `split.csv` lalu decode PNG (tanpa resize, karena sudah 128), cast float32 /255, dan label one-hot (urutan `CLASSES`).
  2. Augmentasi **hanya untuk train**, sebagai layer Keras di dalam pipeline (bukan di model agar tidak terbawa saat export): `RandomFlip("horizontal_and_vertical")`, `RandomRotation(20/360)`, `RandomZoom(0.1)`, `RandomBrightness(0.1, value_range=(0,1))`, `RandomContrast(0.1)`, lalu `clip` ke [0,1].
  3. `shuffle(buffer=len, seed=SEED, reshuffle_each_iteration=True)` untuk train, `cache()`, `prefetch(AUTOTUNE)`.
  4. Fungsi `class_weights()` (cadangan kalau data tidak seimbang setelah T1.2).
- **Acceptance:** batch train shape `(32,128,128,3)`, nilai dalam [0,1], dan label one-hot 4. Val/test tidak teraugmentasi dan urutannya deterministik.
- **Verifikasi:** `python -m src.data --check` mencetak shape, min/max, dan distribusi label 1 epoch. Simpan `reports/augmentation_preview.png`.

### T2.2 Definisi arsitektur CNN (3 skenario)
- **Depends:** T0.3
- **File:** `src/model.py`
- **Langkah:** fungsi `build_model(variant: str) -> keras.Model` memakai **Functional API**, `Input((128,128,3))`, dan `name="kopigrade_cnn_<variant>"`.
  | Variant | Arsitektur |
  | :--- | :--- |
  | `S1` | 3 blok: [Conv32]–MP, [Conv64]–MP, [Conv128]–MP, lalu Flatten, Dense128 ReLU, Dense4 softmax (tanpa BN, tanpa dropout) |
  | `S2` / `S3` | Sesuai PRD §5.1: Blok1 Conv32×2+BN+ReLU, MP, Drop .25 · Blok2 Conv64×2, MP, Drop .25 · Blok3 Conv128×2, MP, Drop .3 · Blok4 Conv256, MP · GAP · Dense128 ReLU, Drop .5 · Dense4 softmax |
  - Conv: `kernel_size=3, padding="same", use_bias=False` (jika diikuti BN), `kernel_initializer="he_normal"`.
  - S2 = S3 arsitekturnya, bedanya hanya **augmentasi** (S3 = dengan augmentasi). Variant disimpan di config eksperimen.
- **Acceptance:** `model.summary()` S2/S3 menunjukkan ±0,5–0,7 jt parameter, output `(None,4)`, dan file tidak mengimpor `keras.applications`.
- **Verifikasi:** `pytest tests/test_model.py` mengecek output shape, jumlah parameter dalam rentang, `grep` tidak menemukan `applications|imagenet|pretrained` di `src/`, dan `model.predict(np.zeros((1,128,128,3)))` berjumlah ≈ 1.

### T2.3 Script training
- **Depends:** T2.1, T2.2
- **File:** `src/train.py`
- **CLI:** `python -m src.train --variant S3 --epochs 50 --batch 32 --lr 1e-3 --augment`
- **Langkah:**
  1. Set seed global (`keras.utils.set_random_seed(SEED)`) dan aktifkan `tf.config.experimental.enable_op_determinism()` (jika tersedia).
  2. Compile: Adam(lr), `categorical_crossentropy`, metrics `accuracy`.
  3. Callbacks: `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`, `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6)`, `ModelCheckpoint(experiments/<V>/best.keras, monitor="val_loss", save_best_only=True)`, `CSVLogger(experiments/<V>/history.csv)`.
  4. Simpan `experiments/<V>/config.json` (semua argumen, versi TF, jumlah parameter, waktu training, epoch terbaik, best val_acc/val_loss).
  5. Script bisa jalan di lokal (CPU) maupun Google Colab (GPU) tanpa perubahan, karena path relatif dari root.
- **Acceptance:** training S1 1 epoch berjalan tanpa error, dan semua file eksperimen terbentuk.
- **Verifikasi:** `python -m src.train --variant S1 --epochs 1` lalu cek isi `experiments/S1/`.

### T2.4 Jalankan eksperimen S1, S2, S3
- **Depends:** T2.3
- **Langkah:**
  1. Jalankan ketiga skenario sampai berhenti (maks 50 epoch). Training di CPU lokal bisa memakan waktu lama, jadi **disarankan Google Colab GPU** (upload `src/` + `data/processed` + `split.csv`, lalu unduh kembali `experiments/`).
  2. Pemilihan model **hanya berdasarkan val** (val_acc tertinggi; jika selisih < 0,5% pilih val_loss terendah).
  3. Buat `reports/experiments_summary.csv`: variant, params, epochs, best_val_acc, best_val_loss, train_time.
  4. Jika S3 val_acc < 85%: lakukan **maksimal 2 iterasi tuning** (lr 5e-4, batch 16/64, dropout), catat sebagai `S3b`/`S3c`, dan tetap tanpa pretrained.
- **Acceptance:** 3 skenario lengkap, ringkasan tersedia, dan model terpilih tercatat di PROGRESS beserta alasannya.
- **Verifikasi:** tampilkan `experiments_summary.csv`.

### T2.5 Kurva training
- **Depends:** T2.4
- **File:** `src/evaluate.py` (fungsi `plot_history`)
- **Output:** `reports/curves_<V>.png` (2 subplot: accuracy & loss, train vs val, epoch terbaik ditandai garis vertikal) untuk setiap skenario, plus `reports/curves_comparison.png` (val_acc ketiga skenario).
- **Acceptance:** semua kurva ada dan berlabel (judul, sumbu, legenda).

### T2.6 Evaluasi final pada test set
- **Depends:** T2.4
- **File:** `src/evaluate.py` (fungsi `evaluate_test`)
- **Langkah (hanya untuk model terpilih; skenario lain boleh dievaluasi untuk tabel perbandingan tetapi **tidak** boleh mengubah pilihan):**
  1. Prediksi seluruh test set (urutan deterministik).
  2. `reports/confusion_matrix.png` (heatmap 4×4, nilai absolut + persentase per baris, label nama tampilan) dan `confusion_matrix_normalized.png`.
  3. `reports/classification_report.json` + `.md` (precision, recall, F1, support per kelas, macro & weighted avg, accuracy).
  4. `reports/misclassified_grid.png`: maks 16 contoh salah prediksi, dengan judul "asli → prediksi (conf%)".
  5. `reports/test_metrics.json`: accuracy, macro_f1, per_class, n_test, model_variant, timestamp.
  6. Bandingkan dengan target PRD (acc ≥ 85%, macro F1 ≥ 0,85, F1 per kelas ≥ 0,80) dan tulis status PASS/FAIL.
- **Acceptance:** semua file ada dan angka konsisten antar file. Jika FAIL, **laporkan ke user** sebelum lanjut (jangan tuning ulang memakai test set).
- **Verifikasi:** `python -m src.evaluate --variant <terpilih>` mencetak ringkasan metrik.

### T2.7 Export model untuk produksi
- **Depends:** T2.6
- **File:** `src/export.py`
- **Langkah:**
  1. Salin model terpilih ke `model/coffee_cnn.keras`.
  2. Konversi ke `model/coffee_cnn.tflite` dengan `tf.lite.TFLiteConverter.from_keras_model` (float32, **tanpa** kuantisasi agar akurasi identik; kuantisasi float16 boleh sebagai file terpisah opsional).
  3. `model/labels.json`: daftar urutan index beserta info tiap kelas:
     ```json
     [{"index":0,"key":"premium","name":"Premium","mutu":1,"description":"...","recommendation":"..."}, ...]
     ```
     Deskripsi dan rekomendasi diambil dari PRD §4.2. Contoh Defect: "Biji cacat (pecah, hitam, berjamur, berlubang). Pisahkan dari lot agar grade tidak turun."
  4. `model/model_card.json`: variant, input_size, params, file size, test_metrics, dataset (nama, jumlah per split), tanggal training, versi TF, dan `"pretrained": false`.
  5. **Uji paritas:** jalankan TFLite vs Keras di seluruh test set. Syaratnya kesepakatan argmax ≥ 99,5% dan selisih probabilitas maks < 1e-3. Simpan hasilnya di `reports/export_parity.json`.
  6. Salin `reports/confusion_matrix.png` ke `app/static/reports/`.
- **Acceptance:** `.tflite` ≤ 10 MB dan uji paritas PASS.
- **Verifikasi:** `python -m src.export --verify`.

### T2.8 Notebook dokumentasi training
- **Depends:** T2.7
- **File:** `notebooks/training_cnn.ipynb`
- **Isi:** narasi Bahasa Indonesia yang **memanggil modul `src/`** (bukan menyalin kode): info dataset, EDA (tampilkan gambar reports), arsitektur (`model.summary()` + `keras.utils.plot_model` jika graphviz tersedia), ringkasan eksperimen, kurva, confusion matrix, classification report, dan contoh salah prediksi. Notebook disimpan **dengan output**.
- **Acceptance:** notebook bisa di-*Run All* tanpa error, dengan opsi `TRAIN=False` untuk memuat hasil yang sudah ada.

---

## FASE 3: Backend Flask (PIC: A2)

### T3.1 App factory & konfigurasi
- **Depends:** T0.2
- **File:** `app/__init__.py`, `app/config.py`, `wsgi.py`
- **Langkah:**
  1. `create_app(config_name=None)` memuat config (`Config`, `TestConfig`), register blueprint `main` (routes) dan `api`, register error handler, CLI, dan inisialisasi DB.
  2. `app/config.py`:
     - `SECRET_KEY` dari env (fallback random untuk dev, wajib di prod)
     - `MAX_CONTENT_LENGTH = 5 * 1024 * 1024`
     - `ALLOWED_EXTENSIONS = {"jpg","jpeg","png","webp"}`
     - `UPLOAD_DIR = <root>/uploads`, `DATABASE = <root>/instance/kopigrade.sqlite`
     - `MODEL_PATH`, `LABELS_PATH`, `MODEL_CARD_PATH`, `MODEL_BACKEND = "tflite" | "keras"` (dari env, default `tflite`)
     - `LOW_CONFIDENCE = 0.60`, `UNSAVED_TTL_HOURS = 24`, `HISTORY_PAGE_SIZE = 20`, `TIMEZONE = "Asia/Jakarta"`
     - `TEAM = [{"nama":"...","nim":"...","peran":"..."}] ×3` (placeholder, diisi user)
  3. `wsgi.py`: `from app import create_app; application = create_app()`.
- **Acceptance:** `flask --app wsgi run` menyala, dan `/` mengembalikan 200 (template sementara boleh).
- **Verifikasi:** `pytest tests/test_routes.py::test_app_starts`.

### T3.2 Predictor (singleton, preprocessing identik)
- **Depends:** T2.7, T3.1
- **File:** `app/predictor.py`
- **Langkah:**
  1. Class `Predictor` dengan backend `tflite` (interpreter dari runtime yang dipilih di T6.1: `ai_edge_litert.interpreter` / `tflite_runtime.interpreter` / `tf.lite.Interpreter`, dicoba berurutan) atau `keras`.
  2. Instance dimuat **lazy sekali** per proses (`get_predictor()` dengan lock), lalu dilakukan **warm-up** dengan input nol.
  3. `predict(file_bytes) -> dict` mengembalikan `{label_key, label_name, mutu, confidence, probabilities: [{key,name,mutu,prob}] (urut desc), low_confidence: bool, inference_ms}`.
  4. Preprocessing **wajib** memakai `src.preprocess.preprocess` (impor dari `src`, jangan diduplikasi). Pastikan `src/` ikut ter-deploy.
  5. Validasi: jumlah output harus = jumlah label, dan cek bahwa `labels.json` sesuai dengan model.
- **Acceptance:** prediksi 10 gambar test hasilnya sama dengan `evaluate.py` (argmax identik).
- **Verifikasi:** `pytest tests/test_predictor.py` mengecek output dict valid, jumlah prob ≈ 1, hasil identik dengan referensi, input RGBA/PNG/EXIF-rotated tidak error, dan waktu ≤ 1 detik per gambar di lokal.

### T3.3 Database SQLite
- **Depends:** T3.1
- **File:** `app/database.py`, `app/schema.sql`
- **Skema:**
  ```sql
  CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,               -- uuid4 hex
    created_at TEXT NOT NULL,          -- ISO8601 UTC
    image_file TEXT NOT NULL,          -- nama file di uploads/
    thumb_file TEXT NOT NULL,
    label_key TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities TEXT NOT NULL,       -- JSON
    low_confidence INTEGER NOT NULL,
    inference_ms INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    saved INTEGER NOT NULL DEFAULT 0,
    saved_at TEXT
  );
  CREATE INDEX IF NOT EXISTS idx_pred_saved_created ON predictions(saved, created_at DESC);
  CREATE INDEX IF NOT EXISTS idx_pred_label ON predictions(label_key);
  ```
- **Fungsi:** `get_db()` (per-request via `g`, `row_factory=sqlite3.Row`), `close_db`, `init_db()` + CLI `flask init-db`, `insert_prediction`, `get_prediction(id)`, `mark_saved(id)`, `delete_prediction(id)` (sekaligus hapus file), `list_saved(label_key=None, limit, offset)`, `count_saved(label_key=None)`, `purge_unsaved(older_than_hours)`.
- **Acceptance:** semua query memakai parameter binding (bukan f-string).
- **Verifikasi:** `pytest tests/test_database.py` dengan DB temp.

### T3.4 Penyimpanan & validasi upload
- **Depends:** T3.1
- **File:** `app/storage.py`, `app/utils.py`
- **Langkah:**
  1. `validate_upload(file_storage)`: file harus ada, ekstensi di whitelist, lalu **verifikasi isi** dengan Pillow (`Image.open` + `verify`; format ∈ JPEG/PNG/WEBP), dan dimensi minimal 32×32. Jika gagal, raise `UploadError(message_id)` dengan pesan Indonesia:
     - `no_file`: "Pilih atau ambil foto terlebih dahulu."
     - `bad_type`: "Format tidak didukung. Gunakan JPG, PNG, atau WEBP."
     - `corrupt`: "File gambar rusak atau tidak dapat dibaca."
     - `too_small`: "Resolusi gambar terlalu kecil."
     - `too_large` (dari 413): "Ukuran file maksimal 5 MB."
  2. `save_upload(bytes) -> (image_file, thumb_file)`: nama `uuid4().hex`. Simpan gambar setelah `exif_transpose`, dikonversi RGB, sisi terpanjang maks 1024 px, JPEG kualitas 85. Thumbnail 112×112 (crop tengah, untuk 56px @2x).
  3. Nama file asli dari user **tidak pernah** dipakai sebagai path.
  4. `utils.py`: `format_percent(0.924) -> "92,4%"`, `format_datetime_wib(iso) -> "5 Nov 2026, 09.14"` (nama bulan pendek Indonesia: Jan Feb Mar Apr Mei Jun Jul Agu Sep Okt Nov Des, memakai `zoneinfo`; tambahkan `tzdata` ke requirements untuk Windows).
- **Verifikasi:** unit test untuk setiap pesan error & formatter.

### T3.5 Routes halaman
- **Depends:** T3.2, T3.3, T3.4
- **File:** `app/routes.py` (blueprint `main`)
| Method | Route | Perilaku |
| :--- | :--- | :--- |
| GET | `/` | Render `scan.html` (tab=scan) |
| POST | `/predict` | Fallback tanpa JS (form multipart field `image`): validasi, simpan, prediksi, insert (saved=0), lalu `redirect /hasil/<id>`. Error ditampilkan lewat `flash` + redirect `/` |
| GET | `/hasil/<id>` | Render `hasil.html`. 404 jika id tidak ada/format salah |
| POST | `/hasil/<id>/simpan` | `mark_saved`, lalu flash "Hasil disimpan ke riwayat" dan redirect `/hasil/<id>` |
| POST | `/hasil/<id>/hapus` | `delete_prediction`, lalu flash "Hasil dihapus" dan redirect `/riwayat` |
| GET | `/riwayat?kelas=<key>&page=<n>` | `kelas` divalidasi terhadap `CLASSES` (selain itu diperlakukan sebagai "semua"). Render list + pagination |
| GET | `/panduan` | Render panduan + data `labels.json`, `model_card.json`, `TEAM` |
| GET | `/media/<kind>/<filename>` | Sajikan gambar dari `uploads/` (`kind` ∈ image/thumb) dengan `send_from_directory`. Validasi nama `^[0-9a-f]{32}\.jpg$` |
- **CSRF:** untuk form POST, buat token sederhana di session (atau pakai Flask-WTF `CSRFProtect`; jika dipakai, tambahkan ke requirements). API JSON memakai header `X-CSRF-Token`.
- **Acceptance:** semua route sesuai tabel, dan path traversal pada `/media` ditolak (404).
- **Verifikasi:** `pytest tests/test_routes.py`.

### T3.6 API JSON
- **Depends:** T3.5
- **File:** `app/api.py` (blueprint prefix `/api`)
- `POST /api/predict` (multipart `image`):
  - 200 → `{"id","result_url":"/hasil/<id>","label":{"key","name","mutu"},"confidence","confidence_text":"92,4%","probabilities":[...],"low_confidence","inference_ms"}`
  - 400 → `{"error":{"code":"bad_type","message":"..."}}`, 413 → `too_large`, 500 → `{"error":{"code":"server_error","message":"Terjadi kesalahan, coba lagi."}}`
- `GET /api/health` → `{"status":"ok","model_loaded":bool,"model_version","backend"}`
- **Verifikasi:** `pytest tests/test_api.py` (termasuk file 6 MB → 413 berformat JSON).

### T3.7 Error handler & logging
- **Depends:** T3.5
- **Langkah:** handler 404/413/500 merender `error.html` untuk halaman dan JSON untuk path `/api/*`. Logging: level INFO ke stdout (agar terbaca di log PythonAnywhere), dicatat per prediksi: id, label, conf, ms. **Gambar dan data pengguna tidak di-log.**
- **Verifikasi:** test 404 halaman & API.

### T3.8 CLI pembersihan
- **Depends:** T3.3
- **File:** `app/cli.py`
- **Perintah:** `flask purge-unsaved` (menghapus record saved=0 lebih tua dari 24 jam beserta filenya, lalu mencetak jumlah) dan `flask purge-orphans` (menghapus file di uploads tanpa record).
- **Verifikasi:** test dengan record yang `created_at`-nya dimundurkan.

---

## FASE 4: Frontend (PIC: A3)

### T4.1 Aset, font, dan token
- **Depends:** T3.1
- **Langkah:**
  1. Salin aset ke `app/static/img/` **tanpa mengubah isi file**:
     | Sumber `design/assets/` | Tujuan | Dipakai di |
     | :--- | :--- | :--- |
     | `bean.svg` | `bean.svg` | Placeholder viewfinder, foto hasil, thumbnail fallback, empty state |
     | `viewfinder-frame.svg` | `viewfinder-frame.svg` | Overlay sudut viewfinder |
     | `shutter.svg` | `shutter.svg` | Tombol shutter |
     | `icon-back.svg` | `icon-back.svg` | Tombol kembali Hasil |
     | `tab-scan-active.svg` / `tab-scan-inactive.svg` | sama | Tab Scan |
     | `tab-riwayat-active.svg` / `tab-riwayat-inactive.svg` | sama | Tab Riwayat |
     | `tab-panduan-inactive.svg` | sama | Tab Panduan non-aktif |
     | *(tidak ada di Figma)* | `tab-panduan-active.svg` | Buat dari salinan `tab-panduan-inactive.svg` dengan **hanya** mengganti warna stroke ke `#1f4d3a` |
     `bean-hasil.svg`, `bean-riwayat.svg`, dan `tab-panduan-inactive-2.svg` adalah varian ukuran/duplikat. Cukup pakai `bean.svg` dan `tab-panduan-inactive.svg`. Sebelum membuang, cek bahwa path SVG-nya identik (jika berbeda, pakai yang sesuai layarnya).
  2. **Jangan override atribut width/height root SVG.** Atur ukuran lewat wrapper (`.icon-22 { width:22px; height:22px }`), dan `<img>` diberi `width`/`height` eksplisit.
  3. Font: `<link>` Google Fonts Plus Jakarta Sans 400;600;700;800 dengan `display=swap` + `preconnect`.
  4. `tokens.css` berisi semua token §2.1. `base.css` berisi reset, body bg, font, container mobile (D6), dan util `.sr-only`.
- **Acceptance:** semua aset tersalin dengan ukuran file > 0 dan isi identik dengan sumber (hash sama, kecuali tab-panduan-active).
- **Verifikasi:** perbandingan `Get-FileHash` untuk sumber dan tujuan.

### T4.2 Layout dasar & komponen
- **Depends:** T4.1
- **File:** `templates/base.html`, `partials/tab_bar.html`, `partials/toast.html`, `partials/chip.html` (macro), `css/components.css`, `js/common.js`
- **Langkah:**
  1. `base.html`: `<html lang="id">`, `<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">`, `theme-color #f4f5f2`, title per halaman "<Halaman> · KopiGrade", favicon (bean.svg), blok `content`, opsi `show_tab_bar` dan `active_tab`, area flash messages (dirender sebagai toast), dan meta CSRF token.
  2. `tab_bar.html`: `<nav aria-label="Navigasi utama">` dengan 3 `<a>`, ditambah `aria-current="page"` pada tab aktif.
  3. Implementasi semua komponen §2.3 di `components.css` (BEM ringan: `.btn`, `.btn--primary`, `.chip--premium`, dan sebagainya).
  4. Macro `chip_class(key)` & `chip_filter(key, active)`.
  5. `common.js`: `showToast(msg)`, `formatPercent(x)` (koma desimal), dan helper `fetchJSON` dengan header CSRF.
  6. Kontainer utama: `min-height: 100dvh`, flex kolom (agar spacer Figma bekerja), `padding-bottom` = tinggi tab bar + safe-area jika tab bar tampil.
- **Acceptance:** halaman kosong dengan tab bar tampil identik dengan bagian bawah screenshot Scan/Riwayat.

### T4.3 Layar Scan: markup & style
- **Depends:** T4.2
- **File:** `templates/scan.html`, `css/pages.css` (bagian `.page-scan`)
- **Langkah:** implementasi §2.4 Layar 1 secara persis (jarak, ukuran, radius, warna). Gunakan `<form id="scan-form" action="/predict" method="post" enctype="multipart/form-data">` berisi `<input type="file" name="image" accept="image/jpeg,image/png,image/webp" hidden>` sebagai fallback tanpa JS. Tombol Galeri = `<label for>` atau tombol yang men-trigger input. `<video playsinline muted autoplay>` dan `<canvas hidden>` disiapkan di viewfinder.
- **Acceptance:** dengan JS dimatikan, screenshot di 390×844 cocok dengan `screen-1-scan.png` (placeholder bean + teks tampil), dan upload via Galeri + submit tetap berfungsi.

### T4.4 Layar Scan: kamera & alur prediksi (JS)
- **Depends:** T4.3, T3.6
- **File:** `static/js/scan.js`
- **Perilaku:**
  1. Saat load: jika `navigator.mediaDevices?.getUserMedia` tersedia **dan** konteks aman (HTTPS/localhost), minta `{video:{facingMode:{ideal:"environment"}, width:{ideal:1280}}}`. Jika berhasil, tampilkan video, sembunyikan bean, dan ubah status menjadi "Arahkan kamera ke 1 biji kopi".
  2. Jika gagal/ditolak/tidak didukung: tetap tampilkan bean, ubah status menjadi "Kamera tidak tersedia, gunakan Galeri", dan shutter berfungsi sebagai **pemicu Galeri** (dengan atribut `capture="environment"` di mobile).
  3. **Shutter:** ambil frame video ke canvas dengan **crop persegi di tengah** (sisi = min(w,h)), lalu `canvas.toBlob(..., "image/jpeg", 0.92)` dan kirim.
  4. **Galeri:** setelah file dipilih, validasi di sisi klien (tipe & ≤ 5 MB, pesan sama dengan server), lalu kirim.
  5. **Kirim:** `FormData{image}` → `POST /api/predict` sambil menampilkan overlay loading dan men-disable semua tombol. Jika sukses, `location.href = result_url`. Jika error, sembunyikan overlay, aktifkan tombol, dan tampilkan `showToast(error.message)`. Timeout 30 detik menampilkan "Server lambat merespons, coba lagi."
  6. Hentikan stream kamera (`track.stop()`) saat `pagehide`/navigasi dan saat tab disembunyikan (`visibilitychange`), lalu nyalakan lagi saat kembali.
  7. Cegah double submit.
- **Acceptance:** di localhost Chrome, kamera laptop menyala, shutter menghasilkan halaman Hasil, dan izin yang ditolak memicu fallback galeri. Di HP lewat HTTPS (setelah deploy), kamera belakang terpakai.

### T4.5 Sheet Tips
- **Depends:** T4.3
- **File:** `partials/tips_sheet.html`, CSS, JS (di `scan.js`)
- **Spesifikasi:** §2.5. Animasi slide-up 200 ms (`prefers-reduced-motion` dimatikan), dan fokus dikembalikan ke tombol Tips saat ditutup.
- **Acceptance:** bisa dibuka/ditutup dengan klik, backdrop, maupun Esc, dan bisa dinavigasi dengan keyboard.

### T4.6 Layar Hasil
- **Depends:** T4.2, T3.5
- **File:** `templates/hasil.html`, CSS `.page-hasil`
- **Langkah:**
  1. Implementasi §2.4 Layar 2 + tambahan F-04/F-05.
  2. Data dari server (Jinja), tanpa JS wajib. Lebar isi bar: `style="width: {{ (p.prob*100)|round(1) }}%"`, min-width 2px agar tetap terlihat (Figma memakai 2px untuk 0,6%).
  3. Nama kelas besar memakai warna primary (sesuai Figma) dan chip keyakinan berwarna tetap `#ddebe3` (sesuai Figma).
  4. Back button dan "Scan ulang" mengarah ke `/`. Jika `?from=riwayat`, back mengarah ke `/riwayat`.
  5. Simpan dan Hapus memakai `<form method="post">` + CSRF. Hapus meminta `confirm("Hapus hasil ini dari riwayat?")`.
  6. Foto memakai `/media/image/<file>` dengan `alt="Foto biji kopi yang dianalisis"`.
  7. Caption model memakai input size dari `model_card.json`.
- **Acceptance:** dengan data prediksi contoh (Premium 92,4 / Longberry 5,1 / Peaberry 1,9 / Defect 0,6), screenshot 390 px cocok dengan `screen-2-hasil.png` (kecuali label kelas, foto asli, dan kartu tambahan). Keadaan low confidence dan sudah tersimpan juga tampil benar.

### T4.7 Layar Riwayat
- **Depends:** T4.2, T3.5
- **File:** `templates/riwayat.html`, CSS `.page-riwayat`
- **Langkah:** implementasi §2.4 Layar 3. Filter adalah `<a href="?kelas=...">` (chip aktif sesuai query) yang menjaga posisi scroll horizontal chip aktif tetap terlihat (`scrollIntoView({inline:"center"})` di JS kecil). Item berupa `<a href="/hasil/<id>?from=riwayat">` dengan thumbnail `/media/thumb/<file>` (`loading="lazy"`, fallback bean via `onerror`). Ada empty state per filter ("Belum ada hasil Peaberry") dan tombol "Muat lebih banyak" (link `?page=n+1`, tampil jika masih ada data).
- **Acceptance:** dengan 6 data contoh seperti Figma, tampilan cocok dengan `screen-3-riwayat.png` (label kelas diganti nama asli), filter bekerja, dan empty state tampil saat DB kosong.

### T4.8 Layar Panduan
- **Depends:** T4.2, T2.7
- **File:** `templates/panduan.html`, CSS `.page-panduan`
- **Spesifikasi:** §2.5 Layar 4. Gambar confusion matrix bisa diklik untuk dibuka di `<dialog>` layar penuh. Angka metrik diformat koma ("Akurasi 91,3%").
- **Acceptance:** semua data diambil dari file (tidak hardcode metrik), dan tampilan konsisten dengan design system.

### T4.9 Halaman error & flash
- **Depends:** T4.2, T3.7
- **Acceptance:** 404 (`/hasil/xyz`), 413, dan 500 tampil dengan layout aplikasi dan tombol kembali. Flash messages muncul sebagai toast.

### T4.10 Responsif, aksesibilitas, & polish
- **Depends:** T4.3 s.d. T4.9
- **Checklist:**
  - [ ] Lebar 320, 360, 390, 430 px: tidak ada overflow horizontal (kecuali baris filter yang memang bisa di-scroll).
  - [ ] Desktop 1280 px: kontainer di tengah max 430 px dan tab bar ikut lebar kontainer (bukan selebar layar).
  - [ ] Semua target sentuh ≥ 44×44 px.
  - [ ] `focus-visible` terlihat di semua elemen interaktif.
  - [ ] Kontras teks muted `#5a615c` di atas `#f4f5f2` ≥ 4.5:1 (cek).
  - [ ] Semua `<img>` punya `alt` (ikon dekoratif `alt=""`), tombol ikon punya `aria-label`.
  - [ ] Overlay loading memakai `aria-live="polite"` / `aria-busy`.
  - [ ] Lighthouse mobile: Accessibility ≥ 90, Best Practices ≥ 90.
- **Verifikasi:** tempel skor Lighthouse ke PROGRESS.

### T4.11 Visual QA terhadap Figma
- **Depends:** T4.10
- **Langkah:** ambil screenshot ketiga layar di viewport **390×844** (DevTools device mode), lalu taruh berdampingan dengan `design/screen-*.png` di `reports/visual_qa/`. Periksa: posisi/ukuran viewfinder, tombol, shutter, kartu, bar, chip, tab bar, warna, font, jarak 24px tepi, serta keberadaan & posisi **setiap aset SVG**.
- **Acceptance:** tidak ada selisih > 2 px pada elemen utama, dan semua aset tampil di posisi yang benar. Penyimpangan yang disengaja (D1, D5, kartu tambahan) dicatat.

---

## FASE 5: Testing (PIC: A3, dibantu A1/A2)

### T5.1 Unit & integration test (pytest)
- **Depends:** Fase 3 selesai
- **Cakupan minimal:**
  | File | Yang diuji |
  | :--- | :--- |
  | `test_preprocess.py` | Output shape (1,128,128,3), dtype float32, rentang [0,1], RGBA→RGB, grayscale→RGB, EXIF rotation, hasil deterministik |
  | `test_model.py` | Lihat T2.2 + larangan import pretrained (scan teks seluruh `src/` & `app/`) |
  | `test_predictor.py` | Lihat T3.2 |
  | `test_database.py` | CRUD, filter, pagination, purge |
  | `test_routes.py` | Semua route, redirect, 404, path traversal `/media/../`, simpan/hapus, CSRF ditolak tanpa token |
  | `test_api.py` | 200/400/413/500 berformat JSON, health |
- Fixtures: 4 gambar kecil per kelas di `tests/fixtures/` (dari test set), 1 file `.pdf`, 1 file korup, dan 1 gambar 6 MB (dibuat runtime).
- **Acceptance:** `pytest --cov=app --cov=src` lulus semua, coverage `app/` ≥ 80%.

### T5.2 Black-box testing (PRD §6.2)
- **Depends:** T4.11
- **File:** `docs/TESTING.md`
- **Langkah:** eksekusi manual TC-01 s.d. TC-10 dari PRD **ditambah**:
  | ID | Skenario | Expected |
  | :--- | :--- | :--- |
  | TC-11 | Ambil foto via kamera (shutter) | Halaman Hasil tampil |
  | TC-12 | Izin kamera ditolak | Fallback Galeri + pesan status |
  | TC-13 | Simpan ke riwayat | Tombol berubah "Tersimpan ✓", item muncul di Riwayat |
  | TC-14 | Filter Riwayat per kelas | Hanya kelas terpilih yang tampil |
  | TC-15 | Hapus dari riwayat | Item hilang, file terhapus |
  | TC-16 | Hasil tidak disimpan > 24 jam + purge | Record & file terhapus |
  | TC-17 | Buka `/hasil/<id-acak>` | Halaman 404 |
  | TC-18 | Sheet Tips | Buka/tutup normal, bisa dengan keyboard |
  | TC-19 | Double-click shutter | Hanya 1 request |
  | TC-20 | Desktop 1280 px | Layout di tengah, rapi |
- Format tabel: ID, Skenario, Langkah, Input, Expected, Actual, Status (Valid/Tidak Valid), Screenshot. Uji di **lokal** dan **online** (setelah T6.4).
- **Acceptance:** semua TC berstatus Valid atau ada bug tercatat & diperbaiki.

### T5.3 Uji performa
- **Depends:** T6.4
- **Langkah:** ukur waktu respons `/api/predict` (10 kali, gambar 1–3 MB) di lokal & online, lalu catat min/rata-rata/maks di `docs/TESTING.md`. Target ≤ 3 detik (PRD §8).

### T5.4 Uji citra dunia nyata (TC-10)
- **Depends:** T6.4
- **Langkah:**
  1. **Data primer (jika memungkinkan):** foto ±20 biji per kelas sendiri, lalu prediksi lewat aplikasi online.
  2. Opsional: 50 gambar acak dari `Dataset/` (17 kelas cacat) seharusnya diprediksi `defect`, lalu catat persentasenya.
  3. Buat confusion matrix kecil + akurasi di `reports/realworld_test.md` dan bahas penyebab salah prediksi (domain shift, pencahayaan, latar).
- **Acceptance:** hasil terdokumentasi apa adanya (tidak dimanipulasi).

---

## FASE 6: Deploy PythonAnywhere (PIC: A2)

> [!IMPORTANT]
> **T6.1 adalah spike dan sebaiknya dikerjakan sedini mungkin** (paralel dengan Fase 2, cukup memakai model dummy dari T2.3 1 epoch). Hasilnya menentukan runtime inferensi (D8).

### T6.1 Spike: runtime inferensi di PythonAnywhere
- **Depends:** T2.3 (model dummy), akun PythonAnywhere (dibuat oleh user)
- **Langkah:**
  1. Buka Bash console PA, cek versi Python yang tersedia (pilih 3.10/3.11), lalu `python3.10 -c "import tensorflow"`, dan cek apakah TF sudah preinstalled.
  2. Buat virtualenv **dengan `--system-site-packages`** (`mkvirtualenv --python=python3.10 --system-site-packages kopigrade`) agar TF bawaan bisa dipakai tanpa makan kuota.
  3. Uji berurutan dan catat hasilnya (berhasil/gagal, waktu load, waktu inferensi, pemakaian disk `du -sh ~/.virtualenvs`):
     a. `pip install ai-edge-litert` → interpreter TFLite
     b. `pip install tflite-runtime`
     c. `tf.lite.Interpreter` dari TF preinstalled
     d. Keras `load_model` dari TF preinstalled
  4. Pilih opsi pertama yang berhasil dan muat dalam kuota disk. Tambahkan paketnya ke `requirements.txt` dan set `MODEL_BACKEND` default.
- **Acceptance:** `docs/DEPLOY.md` berisi hasil spike + keputusan, dan model dummy berhasil memprediksi di console PA.

### T6.2 Push ke GitHub
- **Depends:** T5.1
- **Langkah:** buat repo (private/public sesuai kesepakatan tim) dan push. Pastikan `model/*.tflite`, `model/*.json`, dan `app/static/reports/*.png` ikut ter-commit (ukurannya kecil), sedangkan `data/`, `uploads/`, `instance/` **tidak**. Tambahkan ketiga anggota sebagai collaborator.
- **Verifikasi:** clone ulang ke folder temp, `pip install -r requirements-dev.txt`, lalu `pytest` lulus.

### T6.3 Konfigurasi web app PythonAnywhere
- **Depends:** T6.1, T6.2
- **Langkah (dokumentasikan setiap langkah + screenshot di `docs/DEPLOY.md`):**
  1. `git clone` ke `~/kopigrade`, aktifkan virtualenv dari T6.1, lalu `pip install -r requirements.txt`.
  2. Tab **Web** → *Add a new web app* → **Manual configuration** → Python versi sama → set path virtualenv.
  3. Edit file WSGI PA: tambahkan `~/kopigrade` ke `sys.path`, set env var (`SECRET_KEY` acak, `MODEL_BACKEND`), lalu `from wsgi import application`.
  4. Static files mapping: URL `/static/` → `/home/<user>/kopigrade/app/static/`.
  5. **Force HTTPS: ON** (wajib agar kamera browser berfungsi).
  6. `flask --app wsgi init-db`, lalu buat folder `uploads/` & `instance/`.
  7. Reload web app.
- **Acceptance:** `https://<user>.pythonanywhere.com/api/health` mengembalikan `model_loaded: true`.

### T6.4 Smoke test online
- **Depends:** T6.3
- **Checklist:** buka 4 layar, upload 1 gambar per kelas, kamera HP (Android Chrome + iOS Safari jika ada), simpan, filter, hapus, dan halaman 404. Cek *error log* & *server log* PA bebas error.
- **Acceptance:** semua lulus, dan screenshot dari HP disimpan di `reports/deploy_screenshots/`.

### T6.5 Scheduled task pembersihan
- **Depends:** T6.3
- **Langkah:** tab **Tasks** PA → daily task: `cd ~/kopigrade && ~/.virtualenvs/kopigrade/bin/flask --app wsgi purge-unsaved && ... purge-orphans`. Pantau kuota disk.
- **Acceptance:** run pertama sukses (cek log task).

### T6.6 Prosedur update & catatan operasional
- **Depends:** T6.3
- **Isi `docs/DEPLOY.md`:** langkah update (`git pull` → `pip install` → reload), cara mengganti model (ganti file di `model/` + `labels.json` + `model_card.json` → reload), catatan bahwa akun free PA harus di-*extend* setiap 3 bulan (tombol "Run until 3 months from today"), batas CPU harian, dan troubleshooting umum (ImportError, 502, static tidak muncul).

---

## FASE 7: Dokumentasi Aplikasi & Trello (PIC: semua)

### T7.1 README
- **Depends:** T6.4
- **Isi:** deskripsi singkat, URL online, screenshot 4 layar, fitur, tech stack, arsitektur CNN (tabel + diagram), hasil metrik (dari `test_metrics.json`), cara menjalankan lokal (install, `flask init-db`, `flask run`), cara training ulang (urutan perintah Fase 1–2), struktur folder, tim & kontribusi, sumber dataset + sitasi, dan pernyataan "model dibangun dari nol tanpa pretrained weights".

### T7.2 Rekap kontribusi anggota
- **Depends:** T6.4
- **File:** `docs/CONTRIBUTION.md`, berisi tabel anggota → task ID → file utama → link commit. Bisa dibuat dari `git shortlog -sn` + `git log --author`.

### T7.3 Bahan Trello
- **Depends:** bertahap
- **Langkah:** untuk setiap fase, siapkan kartu Trello (judul = ID task, checklist = acceptance criteria, label sesuai PRD §13.1, lampiran = gambar reports/screenshot). Ekspor/screenshot board di akhir setiap sprint ke `docs/trello/`.
- **Pemetaan sprint (PRD §13.2):**
  | Sprint | Task |
  | :--- | :--- |
  | 1 | T0.1–T0.3, T1.1–T1.4, T2.1–T2.3, **T6.1** |
  | 2 | T2.4–T2.8 |
  | 3 | T3.1–T3.8, T4.1–T4.11 |
  | 4 | T5.1–T5.4, T6.2–T6.6 |
  | 5 | T7.1–T7.3 (+ jurnal, di luar dokumen ini) |

---

## 4. Definition of Done (Aplikasi)

- [ ] Dataset USK-Coffee teraudit, ter-split stratified, dan bebas kebocoran (T1.2–T1.3)
- [ ] CNN kustom tanpa pretrained, 3 skenario terdokumentasi (T2.4)
- [ ] Test accuracy ≥ 85%, macro F1 ≥ 0,85, F1 per kelas ≥ 0,80 (T2.6), atau sudah dilaporkan ke user jika tidak tercapai
- [ ] Confusion matrix, classification report, kurva, dan misclassified grid tersedia (T2.5–T2.6)
- [ ] TFLite lulus uji paritas (T2.7)
- [ ] Layar Scan, Hasil, Riwayat sesuai Figma; Panduan & Tips konsisten (T4.11)
- [ ] Kamera berfungsi via HTTPS, fallback galeri berfungsi (T4.4)
- [ ] Simpan, filter, dan hapus riwayat berfungsi (T5.2)
- [ ] `pytest` lulus, coverage app ≥ 80% (T5.1)
- [ ] Black-box TC-01 s.d. TC-20 Valid (T5.2)
- [ ] Online di PythonAnywhere, respons ≤ 3 detik (T6.4, T5.3)
- [ ] README, DEPLOY, TESTING, dan CONTRIBUTION lengkap (Fase 7)
