# PRD Fitur Tambahan KopiGrade v1.1

> **Dokumen induk:** `docs/PRD.md` (v1.0) dan `docs/TASKS.md` (T0.1 s.d. T7.3)
> **Aplikasi:** KopiGrade, Klasifikasi Mutu Biji Kopi Arabika (Premium, Longberry, Peaberry, Defect) dengan CNN Kustom Berbasis Web
> **Lingkup dokumen:** 5 fitur tambahan untuk **aplikasi** (bukan jurnal)
> **Status:** Draft untuk disetujui user sebelum dieksekusi (lihat §12 Pertanyaan Terbuka)

---

## 0. Ringkasan

| ID | Fitur | Prioritas | Nilai untuk Tugas Besar |
| :--- | :--- | :--- | :--- |
| **F-12** | **Area Fokus AI (Grad-CAM)** di layar Hasil | Must | Bukti visual bahwa CNN kustom melihat ciri biji, jadi bahan pembahasan jurnal dan presentasi |
| **F-13** | **Mode Lot (Batch Grading)**: banyak foto sekaligus + estimasi komposisi lot | Must | Memenuhi PRD F-10 dan membuat kegunaan aplikasi lebih nyata |
| **F-14** | **Ekspor CSV + Laporan Cetak/PDF** | Should | Mempermudah dokumentasi pengujian (instruksi #10) dan laporan (#13) |
| **F-15** | **Coba Sampel Cepat + Panduan Interaktif** (toggle confusion matrix, tabel eksperimen, kurva) | Should | Memudahkan demo online di PythonAnywhere (#8) dan presentasi (#12) |
| **F-16** | **Analisis Bentuk & Warna Pendukung** (pengolahan citra klasik) | Could | Memperkaya analisis fitur citra di laporan/jurnal tanpa model pihak ketiga |

---

## 1. Kepatuhan terhadap Instruksi Tugas Besar

| # | Instruksi Dosen | Dampak 5 Fitur | Status |
| :--- | :--- | :--- | :--- |
| 2 | Aplikasi berbasis AI (CNN) | Keputusan kelas **tetap 100% dari CNN kustom S2**. F-12 menjelaskan CNN, F-13 memakai CNN per biji, F-16 hanya informasi pendukung | Patuh |
| 3 | Data berupa citra | Semua input tetap citra | Patuh |
| 7 | **Tidak boleh memakai model AI yang sudah ada** | Grad-CAM dihitung dari bobot model sendiri (tanpa library XAI pihak ketiga). F-16 memakai NumPy murni (tanpa OpenCV DNN, SAM, rembg, atau model segmentasi). **Tidak ada dependensi baru** | Patuh |
| 8 | Online di PythonAnywhere | Tanpa paket baru. Tambahan disk ±2,5 MB (model XAI) + ±0,3 MB (sampel & gambar laporan) | Patuh |
| 9 | Kontribusi setiap anggota | Task T8.x dibagi ke A1/A2/A3 (§11) | Patuh |
| 10 | Aplikasi diuji + matriks pengujian | TC-21 s.d. TC-42 + unit test baru (§10); F-14 mempermudah rekap uji | Patuh |
| 13 | Dokumentasi/artefak | README, TESTING, DEPLOY, CONTRIBUTION, Trello diperbarui (T8.15) | Patuh |
| 14 | Scrum | Masuk sebagai **Sprint 6** di Trello | Patuh |

> [!IMPORTANT]
> **Larangan yang tetap berlaku untuk semua task fitur tambahan:** tidak boleh `import` `tf-keras-vis`, `pytorch-grad-cam`, `captum`, `shap`, `lime`, `opencv-contrib` (DNN), `rembg`, `segment-anything`, `ultralytics`, `keras.applications`, atau API AI eksternal. Unit test larangan di `tests/test_model.py` diperluas untuk pola-pola ini (T8.14).

---

## 2. Prinsip Desain & Batasan Teknis

1. **Elemen Figma tidak diubah.** Semua elemen di 3 frame Figma (Scan, Hasil, Riwayat) tetap memiliki posisi, ukuran, warna, dan teks yang sama. Fitur baru hanya **disisipkan** di zona yang ditentukan (§3.4) dan setiap sisipan dicatat sebagai deviasi D10 s.d. D16.
2. **Hanya memakai token yang sudah ada** (`tokens.css` §2.1 TASKS). Token baru hanya untuk colormap heatmap (§3.1).
3. **Komponen yang sudah ada dipakai ulang**: `card`, `btn--primary`, `btn--secondary`, `chip-class`, `chip-filter`, `chip-confidence`, `prob-row`, `history-item`, `back-btn`, `metric-box`, `banner-low-confidence`, `empty-state`, `sheet-dialog`, `zoom-dialog`, `toast`.
4. **Bahasa Indonesia, desimal koma, waktu WIB.** Contoh: `41,7%`, `1,42`, `9 Nov 2026, 09.44`.
5. **Progressive enhancement:** fungsi inti tetap jalan tanpa JS (kecuali upload lot berurutan, yang punya fallback form).
6. **Tanpa dependensi Python/JS baru.** PDF dibuat lewat `window.print()` + stylesheet `@media print`, bukan lewat library PDF.
7. **Aksesibilitas tetap:** target sentuh ≥ 44×44 px, `focus-visible`, `alt`/`aria-label`, kontras teks ≥ 4,5:1.
8. **Keamanan tetap:** semua POST memakai CSRF, query SQL memakai parameter binding, dan nama file pengguna tidak pernah dipakai sebagai path.

---

## 3. Ekstensi Design System

### 3.1 Token Baru (ditambahkan ke `tokens.css`)

| Token | Nilai | Pemakaian |
| :--- | :--- | :--- |
| `--heat-0` | `rgba(31, 77, 58, 0)` | Aktivasi 0 (transparan) |
| `--heat-1` | `rgba(31, 77, 58, 0.35)` | Aktivasi rendah (primary transparan) |
| `--heat-2` | `#d9a441` | Aktivasi sedang (amber, turunan `--chip-peaberry-fg`) |
| `--heat-3` | `#c2571f` | Aktivasi tinggi |
| `--heat-4` | `#8a2c16` | Aktivasi maksimum (= `--chip-defect-fg`) |
| `--status-good-bg` / `-fg` | `#ddebe3` / `#1f4d3a` | Status lot baik (= chip premium) |
| `--status-warn-bg` / `-fg` | `#f6e8cf` / `#7a4b0b` | Status lot perlu sortasi ringan (= chip peaberry) |
| `--status-bad-bg` / `-fg` | `#f4dad3` / `#8a2c16` | Status lot perlu sortasi ulang (= chip defect) |

Colormap server-side (Python, `app/xai.py`) **wajib identik** dengan token di atas, dengan stop: `0,00 → heat-0`, `0,40 → heat-1`, `0,65 → heat-2 (alpha 150/255)`, `0,85 → heat-3 (alpha 175/255)`, `1,00 → heat-4 (alpha 190/255)`.

### 3.2 Komponen Baru

| Komponen | Spesifikasi |
| :--- | :--- |
| `link-action` | Tombol teks: min-h 44, padding 0 12, 14/600, warna `--color-primary`, radius 12, hover underline, `focus-visible` sama dengan `.btn`. Varian `--danger` = gaya `btn-link-danger` yang sudah ada |
| `link-row` | Baris flex `justify-content:center`, gap 4, berisi beberapa `link-action` dipisah titik tengah `·` (12px, muted, `aria-hidden`) |
| `view-toggle` | Baris flex gap 8 berisi 2 `chip-filter` (h 44) sebagai `<a>` dengan `aria-current="true"` pada yang aktif |
| `heat-legend` | Flex gap 8, align center: caption "Rendah" (12/400 muted) · bar h 8, flex 1, radius 4, `linear-gradient(90deg, var(--heat-1), var(--heat-2), var(--heat-3), var(--heat-4))` · caption "Tinggi" |
| `info-banner` | Sama dengan `banner-low-confidence` (13/600, radius 14, padding 12) dengan varian warna `--good`, `--warn`, `--bad` memakai token status |
| `status-chip` | Dimensi `chip-confidence` (padding 8/12, radius 20, 14/700) dengan warna token status |
| `status-chip--sm` | Dimensi `chip-class` (padding 6/10, radius 14, 13/700) dengan warna token status, untuk item Riwayat |
| `chip-sample` | Dimensi `chip-filter` (h 44, padding 0 14, radius 22, 13/600) dengan warna `chip-class--<key>`; berupa `<button type="submit">` |
| `kv-list` | Daftar baris `display:flex; justify-content:space-between; gap:12; padding:10px 0; border-bottom:1px solid var(--color-border)`, baris terakhir tanpa border. Label 13/400 muted, nilai 14/700 rata kanan |
| `color-swatch` | 16×16, radius 4, border 1px `--color-border`, inline di sebelah nilai |
| `thumb-grid` | Grid 4 kolom, gap 8; tile `aspect-ratio:1`, radius 12, bg `--color-dark`, `object-fit:cover`. Tombol hapus tile: area klik 44×44 di pojok kanan atas, lingkaran visual 24×24 `rgba(27,31,28,.75)` dengan `×` putih 14/700, `aria-label="Hapus foto <n>"` |
| `dropzone` | `card` + `border:1.5px dashed var(--color-border)`, isi rata tengah gap 10. State `--dragover`: border `--color-primary`, bg `#f4f5f2` |
| `progress` | Track = `prob-row__track` (h 10, radius 5, `--color-track`), isi `--color-primary`, transisi width 200 ms (dimatikan saat `prefers-reduced-motion`). Atribut `role="progressbar"`, `aria-valuenow/min/max` |
| `data-table` | Lebar 100%, `border-collapse:collapse`, 13/400. Header 12/600 muted, rata kiri, padding 8 6. Sel padding 10 6, border-bottom `--color-border`. Baris model terpilih: bg `--chip-premium-bg`, teks 13/700 |

### 3.3 Tipografi

Tidak ada gaya baru. Semua teks memakai tabel §2.2 TASKS (Page title, Header title, Subtitle, Label kecil, Body, Body bold, Item title, Caption, Button, Chip).

### 3.4 Zona Sisipan & Deviasi Figma yang Diizinkan

| # | Layar | Zona sisipan | Isi baru |
| :--- | :--- | :--- | :--- |
| D10 | Scan | Area spacer di antara kontrol kamera dan tab bar | `link-action` "Periksa banyak biji sekaligus (mode lot) ›" |
| D11 | Hasil | Di antara kotak foto dan kartu hasil | `view-toggle` Foto / Area fokus AI + `heat-legend` (F-12), `info-banner` sampel (F-15) |
| D12 | Hasil | Di bawah kartu keterangan kelas (F-04) | Kartu "Analisis bentuk & warna" (F-16) |
| D13 | Hasil | Di bawah tombol "Scan ulang" | `link-row` "Cetak laporan" (F-14) |
| D14 | Riwayat | Baris judul (kanan) | `link-action` "Unduh CSV" (F-14) |
| D15 | Riwayat | Ujung kanan baris filter | Chip filter tambahan **"Lot"** (F-13) |
| D16 | Tips sheet & Panduan | Di bawah daftar tips / kartu baru | Bagian "Coba dengan sampel" (F-15) dan kartu interaktif (F-15) |

---

## 4. F-12: Area Fokus AI (Grad-CAM)

### 4.1 User Story
Sebagai pengguna/dosen penguji, saya ingin melihat bagian foto biji yang paling memengaruhi keputusan model, supaya saya yakin model menilai **biji kopi** (retakan, belahan tengah, bentuk, bercak) dan bukan latar atau bayangan.

### 4.2 Dasar Matematis (Wajib Diikuti Persis)

Model `kopigrade_cnn_S2` (`src/model.py`) memiliki ekor: `b4_pool` (8×8×256) → `gap` → `fc1` (Dense 128, ReLU) → `fc1_drop` (Dropout, nonaktif saat inferensi) → `probs` (Dense 4, softmax).

**Layer target Grad-CAM = output `b4_pool`** (layer spasial terakhir, input langsung ke GAP). Notasi: $A \in \mathbb{R}^{8\times8\times256}$, $g = \frac{1}{64}\sum_{i,j} A_{ij}$, $h = W_1^\top g + b_1$, $z = W_2^\top \mathrm{ReLU}(h) + b_2$ (logit sebelum softmax), $c$ = kelas prediksi.

Karena jalur dari $A$ ke $z_c$ hanya GAP + Dense, gradiennya bisa dihitung **tepat secara analitik** dengan NumPy:

$$\frac{\partial z_c}{\partial g} = W_1 \left( W_2[:,c] \odot \mathbb{1}[h > 0] \right) \in \mathbb{R}^{256}, \qquad \alpha_k = \frac{1}{64}\sum_{i,j}\frac{\partial z_c}{\partial A_{ijk}} = \frac{1}{64}\frac{\partial z_c}{\partial g_k}$$

$$L^{c}_{\text{Grad-CAM}} = \mathrm{ReLU}\left(\sum_k \alpha_k A_k\right) \in \mathbb{R}^{8\times8}$$

Normalisasi: `cam = cam / cam.max()` jika `cam.max() > 1e-8`, selain itu `cam` = nol (status "tidak ada area dominan").

> [!NOTE]
> Dengan cara ini **server produksi tidak memerlukan TensorFlow/gradien**, cukup interpreter TFLite + NumPy. Ini selaras dengan keputusan D8 (TFLite di PythonAnywhere).

### 4.3 Kebutuhan Fungsional

| ID | Kebutuhan |
| :--- | :--- |
| FR-12.1 | Script `src/export_xai.py` membuat `keras.Model(inputs, [model.get_layer("b4_pool").output, model.output])` dari `model/coffee_cnn.keras`, lalu mengonversinya ke `model/coffee_cnn_xai.tflite` (float32, tanpa kuantisasi, metode konversi sama dengan `src/export.py`: `model.export()` + `from_saved_model`) |
| FR-12.2 | Script yang sama menyimpan `model/head_weights.npz` berisi `fc1_kernel (256,128)`, `fc1_bias (128,)`, `probs_kernel (128,4)`, `probs_bias (4,)` (float32) dari layer `fc1` dan `probs` |
| FR-12.3 | **Verifikasi `--verify`** (seluruh 1.200 citra test) dengan syarat: (a) argmax `probs` model XAI = argmax `coffee_cnn.tflite` **100%** dan selisih maksimum < 1e-5; (b) `softmax(head(GAP(A)))` dari NumPy vs output `probs` XAI, selisih maksimum < 1e-4; (c) pada 50 citra test pertama, CAM NumPy vs CAM `tf.GradientTape` (logit, Keras) setelah normalisasi memiliki selisih absolut maksimum < 1e-3. Hasil disimpan di `reports/xai_parity.json` |
| FR-12.4 | `Predictor` memakai **satu** interpreter: jika `XAI_ENABLED=True` dan `coffee_cnn_xai.tflite` ada, model XAI dipakai untuk probabilitas **dan** feature map dalam satu `invoke()`. Jika tidak ada, kembali ke `coffee_cnn.tflite` tanpa CAM (`cam=None`). Identifikasi tensor output **berdasarkan shape** (`(1,8,8,256)` vs `(1,4)`), bukan urutan index |
| FR-12.5 | Modul `app/xai.py`: `compute_gradcam(feature_map, head, class_index) -> np.ndarray (8,8) float32 [0,1]` dan `render_overlay(display_img: PIL.Image, cam) -> PIL.Image` |
| FR-12.6 | CAM dihitung **saat prediksi** dari input yang sama persis dengan prediksi (byte asli), lalu disimpan di kolom `predictions.cam` sebagai JSON 8×8 (4 desimal, ±0,6 KB). Tidak ada file gambar tambahan di disk |
| FR-12.7 | Route `GET /hasil/<id>/fokus.jpg` me-render overlay on-demand: buka `uploads/<image_file>`, resize CAM 8×8 ke `(W,H)` gambar display memakai `Image.BICUBIC` lalu clip [0,1], terapkan colormap §3.1, `alpha_composite`, lalu kirim JPEG kualitas 85 dengan `Cache-Control: max-age=86400`. Hasilnya 404 jika id tidak valid/tidak ada atau `cam` NULL |
| FR-12.8 | Pemetaan spasial: `preprocess()` me-resize seluruh gambar ke 128×128 (tanpa crop), sehingga resize CAM ke ukuran penuh gambar display adalah kebalikan yang benar. **Dilarang** crop/pad di langkah ini |
| FR-12.9 | Prediksi lama (sebelum fitur ada, `cam` NULL) → `view-toggle` tidak ditampilkan |
| FR-12.10 | Logging tetap: CAM tidak di-log |

### 4.4 Spesifikasi UI (Layar Hasil)

Urutan elemen setelah sisipan (perubahan ditandai **[BARU]**):

1. Header (Figma)
2. Kotak foto h 170 (Figma). Saat tampilan "Area fokus AI", `src` = `/hasil/<id>/fokus.jpg`, `alt="Peta area fokus model CNN untuk kelas <Nama>"`
3. **[BARU] `view-toggle`** (padding 12 24 0): `Foto` · `Area fokus AI`. Berupa link `?tampilan=foto|fokus` (tetap jalan tanpa JS). `hasil.js` mencegat klik, mengganti `src` tanpa reload, memperbarui `aria-current`, lalu `history.replaceState`
4. **[BARU] `heat-legend` + caption** (padding 8 24 0, hanya saat tampilan fokus): legend "Rendah → Tinggi". Caption 12/400 muted, 1,4: *"Warna merah menunjukkan bagian foto yang paling memengaruhi keputusan model untuk kelas **Premium**. Resolusi peta 8×8, jadi area bersifat perkiraan."* Jika CAM nol: *"Model tidak menyoroti area tertentu pada foto ini."*
5. (F-15) `info-banner` sampel, jika ada
6. Banner low confidence (sudah ada)
7. Kartu hasil (Figma, pt 16)
8. Kartu keterangan kelas (F-04, pt 12)
9. (F-16) Kartu analisis bentuk & warna (pt 12)
10. Caption model (sudah ada)
11. Spacer → Aksi (Figma) → (F-14) `link-row`

### 4.5 Kasus Tepi
- Gambar display hilang dari disk → `fokus.jpg` 404, dan `<img onerror>` menampilkan bean placeholder (perilaku sama seperti foto).
- `?tampilan=` dengan nilai selain `foto`/`fokus` → diperlakukan sebagai `foto`.
- Hasil dibuka dari Riwayat/Lot → parameter `from` dipertahankan pada link toggle.

### 4.6 Acceptance Criteria
- `python -m src.export_xai --verify` mencetak PASS untuk (a), (b), dan (c) di FR-12.3.
- `coffee_cnn_xai.tflite` ≤ 3 MB.
- Waktu `predict()` naik ≤ 15 ms dibanding sebelum fitur (median 20 citra, lokal).
- `GET /hasil/<id>/fokus.jpg` ≤ 150 ms untuk gambar 1024 px (lokal).
- Visual QA: overlay sejajar dengan foto pada `object-fit: contain` (dimensi overlay = dimensi foto).
- Tidak ada import terlarang (§1).

---

## 5. F-13: Mode Lot (Batch Grading)

### 5.1 User Story
Sebagai petani/pengepul, saya ingin memotret beberapa biji dari satu karung/lot sekaligus dan mendapat ringkasan komposisi mutu, supaya saya bisa menaksir apakah lot perlu disortir.

### 5.2 Alur

```mermaid
sequenceDiagram
    participant U as "Pengguna"
    participant B as "Browser (lot.js)"
    participant S as "Flask"
    U->>B: Pilih 2-20 foto
    B->>B: Validasi klien (tipe, 5 MB, jumlah)
    B->>S: POST /api/lot (CSRF)
    S-->>B: batch_id
    loop Setiap foto (berurutan)
        B->>S: POST /api/predict (image + batch_id)
        S-->>B: 200 hasil / 4xx error (dicatat, lanjut)
    end
    B->>S: POST /api/lot/<batch_id>/selesai (daftar file gagal)
    S-->>B: result_url
    B->>U: Buka /lot/<batch_id>
```

### 5.3 Kebutuhan Fungsional

| ID | Kebutuhan |
| :--- | :--- |
| FR-13.1 | Konfigurasi: `LOT_MIN_IMAGES=2`, `LOT_MAX_IMAGES=20`, maks. 5 MB per foto (sama dengan upload tunggal) |
| FR-13.2 | `POST /api/lot` membuat record `batches` (saved=0) dan mengembalikan `{"id","upload_url":"/api/predict"}` |
| FR-13.3 | `POST /api/predict` menerima field opsional `batch_id`. Jika ada, wajib: format hex32, batch ada, belum `finalized`, dan jumlah item < `LOT_MAX_IMAGES`. Jika tidak valid → 400 `{"error":{"code":"bad_batch","message":"Sesi lot tidak valid, mulai ulang."}}` |
| FR-13.4 | `POST /api/lot/<id>/selesai` menerima JSON `{"failed":[{"name","code"}]}`, menghitung ringkasan (FR-13.6), mengisi `finalized_at`, lalu mengembalikan `{"result_url":"/lot/<id>"}`. Jika item sukses < `LOT_MIN_IMAGES` → 400 `lot_too_small` "Minimal 2 foto berhasil dianalisis untuk membuat ringkasan lot." Batch dan itemnya tetap dihapus oleh purge |
| FR-13.5 | Nama file gagal disimpan hanya untuk ditampilkan: dipotong maks. 40 karakter, di-escape Jinja, dan **tidak pernah** dipakai sebagai path |
| FR-13.6 | Ringkasan disimpan di `batches.summary` (JSON): `n_ok`, `n_failed`, `counts{key:int}`, `pct{key:float}` (= count/n_ok), `mean_confidence`, `n_low_conf`, `dominant_key`, `defect_pct`, `status` ∈ {`good`,`warn`,`bad`}, `failed[]` |
| FR-13.7 | **Aturan status (indikatif, dapat dikonfigurasi):** `defect_pct ≤ LOT_DEFECT_GOOD_MAX (5,0)` → `good` "Lot baik"; `≤ LOT_DEFECT_WARN_MAX (15,0)` → `warn` "Perlu sortasi ringan"; selain itu → `bad` "Perlu sortasi ulang". Jika `n_low_conf / n_ok > LOT_LOWCONF_WARN_RATIO (0,30)` → tambahkan catatan keandalan |
| FR-13.8 | **Disclaimer wajib** di halaman lot dan laporan: *"Estimasi indikatif berdasarkan jumlah biji pada foto. Bukan pengganti uji mutu resmi SNI 01-2907-2008 yang memakai sistem nilai cacat berbasis berat sampel."* |
| FR-13.9 | `POST /lot/<id>/simpan` (CSRF) → `batches.saved=1` dan semua item `saved=1`. `POST /lot/<id>/hapus` (CSRF, konfirmasi) → hapus batch, semua item, dan file-filenya |
| FR-13.10 | **Fallback tanpa JS:** `POST /lot` (form `multipart`, `<input type="file" name="images" multiple>`) dengan `request.max_content_length = LOT_FORM_MAX_BYTES (20 MB)` khusus route ini (Flask 3.1). Diproses berurutan di server dengan aturan yang sama, lalu redirect ke `/lot/<id>`. Teks bantuan: "Tanpa JavaScript, total ukuran semua foto maks. 20 MB." |
| FR-13.11 | `purge_unsaved` juga menghapus batch `saved=0` yang lebih tua dari `UNSAVED_TTL_HOURS` beserta item & filenya. Item ber-`batch_id` tidak dihapus sendiri-sendiri kecuali batch-nya ikut terhapus |
| FR-13.12 | **Riwayat:** filter `Semua` dan per-kelas hanya menampilkan scan tunggal (`batch_id IS NULL`). Filter baru `?kelas=lot` menampilkan lot tersimpan. Hasil per biji dari lot dibuka lewat halaman lot |
| FR-13.13 | Hasil per biji dari lot: `/hasil/<id>?from=lot&lot=<batch_id>`, dengan back-btn kembali ke `/lot/<batch_id>`. Tombol "Simpan ke riwayat" pada item lot **disembunyikan** (penyimpanan dilakukan per lot), digantikan caption "Bagian dari lot · 12 biji" |
| FR-13.14 | Double submit dicegah: tombol "Analisis lot" disabled selama proses, dan request berjalan berurutan (bukan paralel) agar kuota CPU PythonAnywhere aman |

### 5.4 Spesifikasi UI

**A. Entri dari layar Scan (D10).** Di bawah kontrol kamera: wrapper padding 4 24 0, `link-action` rata tengah 14/600 "Periksa banyak biji sekaligus (mode lot) ›" → `/lot`. Elemen Figma di atasnya tidak berubah.

**B. Layar Lot — Unggah (`/lot`).** Tanpa tab bar (konsisten dengan Hasil).
1. Header: back-btn (→ `/`) + "Periksa lot" (20/700), padding 28 24 12.
2. Subtitle (padding 0 24) 14/400/1,5 muted: "Unggah 2–20 foto, masing-masing berisi 1 biji kopi. Aplikasi menghitung komposisi mutu lot."
3. `dropzone` (padding 12 24 0): lingkaran dark 80 px dengan bean (sama dengan empty state) · "Pilih foto biji kopi" 15/700 · caption "JPG, PNG, WEBP · maks. 5 MB per foto" · `btn--secondary` "Pilih foto" (lebar penuh). Di desktop mendukung drag & drop.
4. Jika ada foto terpilih (padding 12 24 0): caption "8 foto dipilih" 13/400 muted + `thumb-grid`. Foto ke-21 dan seterusnya ditolak dengan toast "Maksimal 20 foto per lot."
5. Saat proses: `card` berisi "Menganalisis 3 dari 8…" 14/600 + `progress`; jika ada foto gagal, tampil daftar caption "nama.pdf: Format tidak didukung." Wrapper diberi `aria-live="polite"`.
6. Spacer → Aksi (padding 8 24 28, gap 10): `btn--primary` "Analisis lot (8 foto)" (disabled jika < 2 foto) · `btn--secondary` "Batal" (→ `/`).

**C. Layar Hasil Lot (`/lot/<id>`).** Tanpa tab bar.
1. Header: back-btn (→ `/riwayat?kelas=lot` jika `?from=riwayat`, selain itu → `/lot`) + "Hasil lot".
2. Kartu ringkasan (padding 4 24 0, `card`):
   - "Komposisi lot" 13/400 muted
   - Baris `hasil-main-row`: "12 biji" 40/800 primary · `status-chip` ("Lot baik" / "Perlu sortasi ringan" / "Perlu sortasi ulang")
   - Caption: "Rata-rata keyakinan 91,2% · 1 foto kurang yakin"
   - "Proporsi tiap kelas" 13/400 muted
   - 4 `prob-row` dengan **urutan tetap Mutu 1→4** (Premium, Longberry, Peaberry, Defect). Label lebar tetap 112 px berformat "Premium (5)". Isi bar memakai warna `--chip-<key>-fg`, dan persen "41,7%"
3. `info-banner--<status>` (padding 12 24 0): judul status 13/700 + 1 kalimat penjelasan (contoh warn: "Persentase biji cacat 8,3%. Sortir biji cacat sebelum dijual sebagai grade utama.") + catatan keandalan (FR-13.7) jika ada.
4. Caption disclaimer FR-13.8 (padding 8 24 0, 12/400/1,4 muted).
5. "Rincian per biji" 13/400 muted (padding 16 24 8) + daftar `history-item` (gap 10, padding 0 24). Caption baris 1: "Biji #3", baris 2: "Yakin 92,4%". Chip memakai kelas.
6. Jika ada foto gagal: caption "2 foto dilewati" + daftar alasan.
7. Aksi (padding 16 24 28, gap 10): `btn--primary` "Simpan lot ke riwayat" / "Tersimpan ✓" (disabled) · `btn--secondary` "Periksa lot baru" (→ `/lot`) · `link-row`: "Unduh CSV" · "Cetak laporan" · (jika tersimpan) `link-action--danger` "Hapus lot" dengan `confirm("Hapus lot ini beserta semua fotonya?")`.

**D. Riwayat, filter "Lot" (D15).** Chip "Lot" ditambahkan setelah "Defect". Item lot memakai `history-item`: thumbnail = thumbnail item pertama · judul "Lot · 12 biji" · caption baris 1 waktu WIB, baris 2 "Defect 8,3%" · `status-chip--sm` ("Baik" / "Sortasi ringan" / "Sortasi ulang"). Empty state: "Belum ada lot tersimpan" + `btn--primary` "Periksa lot" (→ `/lot`). Pagination sama (20 per halaman).

### 5.5 Acceptance Criteria
- Lot 20 foto (masing-masing ±1 MB) selesai ≤ 30 detik di lokal, dengan progress akurat.
- 1 foto `.pdf` di antara 5 foto valid → lot jadi dengan 5 item dan 1 catatan gagal.
- Hanya 1 foto valid → error `lot_too_small`.
- Persentase per kelas berjumlah 100,0% (±0,1 karena pembulatan tampilan).
- Status sesuai ambang FR-13.7, termasuk uji batas tepat 5,0% dan 15,0%.
- Fallback tanpa JS berhasil untuk 3 foto kecil.
- Purge menghapus lot `saved=0` > 24 jam beserta semua file.

---

## 6. F-14: Ekspor CSV & Laporan Cetak/PDF

### 6.1 Kebutuhan Fungsional

| ID | Kebutuhan |
| :--- | :--- |
| FR-14.1 | `GET /riwayat/unduh.csv?kelas=<key>` mengunduh **semua** scan tunggal tersimpan (tanpa pagination) sesuai filter. `kelas=lot` → satu baris per lot (kolom ringkasan) |
| FR-14.2 | `GET /lot/<id>/unduh.csv` mengunduh satu baris per biji dalam lot |
| FR-14.3 | **Format CSV untuk Excel Indonesia:** encoding UTF-8 dengan BOM, pemisah `;`, desimal koma, baris CRLF. Nama file `kopigrade-riwayat-YYYYMMDD-HHMM.csv` / `kopigrade-lot-<8 hex pertama>-YYYYMMDD-HHMM.csv` (waktu WIB). Header `Content-Disposition: attachment` |
| FR-14.4 | Kolom riwayat: `id;waktu_wib;kelas;mutu;keyakinan_persen;prob_premium_persen;prob_longberry_persen;prob_peaberry_persen;prob_defect_persen;keyakinan_rendah;sumber;kelas_asli;waktu_inferensi_ms;versi_model`. Contoh nilai: `92,4`, `Ya/Tidak`, `upload/sampel` |
| FR-14.5 | Kolom lot (per lot): `id;waktu_wib;jumlah_biji;premium;longberry;peaberry;defect;persen_defect;rata_keyakinan_persen;status;versi_model` |
| FR-14.6 | Proteksi CSV injection: nilai teks yang diawali `= + - @` diberi prefiks `'` |
| FR-14.7 | `GET /hasil/<id>/laporan` dan `GET /lot/<id>/laporan` merender halaman laporan siap cetak (template `laporan_hasil.html` / `laporan_lot.html`). Tombol `btn--primary` "Cetak / simpan PDF" (`window.print()`) dan `btn--secondary` "Kembali" disembunyikan saat print |
| FR-14.8 | Isi laporan hasil: kop (bean.svg 24 px + "KopiGrade" 16/800 + "Laporan Pemeriksaan Mutu Biji Kopi" 20/700), ID, waktu WIB, foto + (jika ada) foto area fokus berdampingan, kelas + keyakinan, tabel probabilitas (`data-table`), deskripsi & rekomendasi, analisis bentuk & warna (jika ada), info model (versi, akurasi test & macro F1 dari `model_card.json`, "CNN kustom dilatih dari nol"), disclaimer, dan footer "Dicetak <waktu WIB>" |
| FR-14.9 | Isi laporan lot: kop, ID, waktu, ringkasan komposisi (`data-table` kelas × jumlah × persen), status + disclaimer FR-13.8, tabel per biji (no, kelas, keyakinan) beserta thumbnail 40 px, dan info model |
| FR-14.10 | `@media print`: ukuran A4 portrait, `@page { margin: 16mm }`, latar putih, sembunyikan `.tab-bar`, `.toast-container`, dan tombol, cegah elemen terpotong (`break-inside: avoid` pada kartu & baris tabel), warna dipertahankan (`print-color-adjust: exact`) |

### 6.2 Spesifikasi UI
- **Hasil (D13):** di bawah "Scan ulang": `link-row` "Cetak laporan" (→ `/hasil/<id>/laporan`). Jika tersimpan, `link-action--danger` "Hapus dari riwayat" yang sudah ada tetap di bawahnya.
- **Riwayat (D14):** baris judul menjadi flex `space-between`: "Riwayat" (24/800) · `link-action` "Unduh CSV" (hanya jika `total_items > 0`). Subtitle tetap di bawahnya.
- **Lot:** lihat §5.4 C.7.
- **Halaman laporan di layar:** kontainer 430 px yang sama, tanpa tab bar, memakai `card` dan token yang sama.

### 6.3 Acceptance Criteria
- File CSV terbuka benar di Excel (locale Indonesia): kolom terpisah dan angka desimal terbaca sebagai angka.
- Jumlah baris CSV = `count_saved(filter)`.
- Print preview Chrome: 1 halaman A4 untuk laporan hasil, tanpa tombol/tab bar, dan warna chip tampil.
- Unit test memverifikasi BOM, pemisah, desimal koma, header, dan proteksi injection.

---

## 7. F-15: Coba Sampel Cepat & Panduan Interaktif

### 7.1 Coba Sampel Cepat

| ID | Kebutuhan |
| :--- | :--- |
| FR-15.1 | Script `src/export_app_assets.py --samples` memilih **2 citra per kelas dari split `test`** di `split.csv` secara deterministik (`random.Random(42)`), **tanpa melihat hasil prediksi** (tidak cherry-pick). Hasil disalin ke `app/static/samples/<key>_<n>.png` (128×128 hasil `data/processed`), manifest `app/static/samples/samples.json`: `[{id:"premium-1", key, file, split:"test", sha1}]` |
| FR-15.2 | `POST /sampel/<sample_id>` (form CSRF) dan `POST /api/sample/<sample_id>` (header CSRF): membaca file sampel dari manifest (id divalidasi terhadap manifest, path dibangun dari manifest, bukan dari input), lalu menjalankan pipeline yang sama dengan upload (simpan, prediksi, CAM, morfologi) dengan `source='sample'` dan `true_label=<key>`. Redirect/JSON ke `/hasil/<id>` |
| FR-15.3 | Hasil dari sampel menampilkan `info-banner` (D11): jika benar → `--good` "Sampel test set · kelas asli **Premium** · prediksi sesuai ✓"; jika salah → `--bad` "Sampel test set · kelas asli **Peaberry** · prediksi tidak sesuai ✗". Prediksi yang salah tetap ditampilkan apa adanya |
| FR-15.4 | Kredit dataset ditampilkan di bawah grid sampel: "Sampel dari USK-Coffee Dataset (Febriana dkk., 2022), split uji, tidak dipakai saat pelatihan." |

**UI Sheet Tips (D16):** setelah daftar 4 tips dan sebelum tombol "Mengerti": garis pemisah 1 px `--color-border`, "Belum punya biji kopi?" 15/700, caption "Coba prediksi dengan foto sampel dari data uji." 13/400 muted, lalu baris wrap gap 8 berisi 4 `chip-sample` (Premium, Longberry, Peaberry, Defect, memakai `<n>=1`). Setiap chip adalah `<form method="post" action="/sampel/<key>-1">` + CSRF. Saat dikirim: sheet ditutup dan overlay "Menganalisis…" tampil.

**UI Panduan:** kartu baru **"5. Coba dengan sampel"** (setelah "Kelas mutu biji kopi"): grid 4 kolom gap 8, tiap sel adalah `<button>` (dalam form) berisi thumbnail 128 px yang di-scale `aspect-ratio:1` radius 12 + `chip-class` di bawahnya (8 sampel, 2 baris) + kredit FR-15.4. `aria-label="Coba sampel Premium 1"`.

### 7.2 Panduan Interaktif

| ID | Kebutuhan |
| :--- | :--- |
| FR-15.5 | `src/export_app_assets.py --reports` menyalin `reports/confusion_matrix_normalized.png`, `reports/curves_comparison.png`, dan `reports/curves_S2.png` ke `app/static/reports/`, lalu membuat `model/experiments.json` dari `reports/experiments_summary.csv` |
| FR-15.6 | Kartu "Tentang model": di atas gambar confusion matrix ada `view-toggle` "Jumlah" · "Persentase" (`?cm=jumlah|persen`, dicegat JS tanpa reload). Gambar yang aktif tetap bisa diklik untuk membuka `zoom-dialog` |
| FR-15.7 | Kartu baru **"Perbandingan eksperimen"** dengan `data-table` (kolom: Skenario, Parameter, Augmentasi, Epoch terbaik, Val acc, Val loss) dari `model/experiments.json`. Baris `S2` ditandai sebagai model terpilih dengan caption "Model terpilih berdasarkan akurasi & loss validasi". Nilai harus sama persis dengan CSV: S1 `4.288.196 · Tidak · 16 · 84,92% · 0,4336`, S2 `617.700 · Tidak · 44 · 95,08% · 0,1345`, S3 `617.700 · Ya · 33 · 86,75% · 0,3756` |
| FR-15.8 | Di bawah tabel: `view-toggle` "Perbandingan" · "Kurva S2" untuk gambar kurva (dapat di-zoom) |
| FR-15.9 | Metrik per kelas: `data-table` precision/recall/F1/support dari `model_card.json.test_metrics.per_class` (bukan hardcode) |

**Urutan kartu Panduan baru:** 1 Cara mengambil foto · 2 Kelas mutu · 3 Tentang model (+ toggle CM, metrik per kelas) · 4 Perbandingan eksperimen · 5 Coba dengan sampel · 6 Tim · footer versi.

### 7.3 Acceptance Criteria
- Klik chip sampel di Tips → halaman Hasil ≤ 2 detik dan banner sampel benar.
- Sampel yang dipakai 100% berasal dari split test (dicek dengan `sha1` terhadap `split.csv` di unit test).
- Angka tabel eksperimen & metrik identik dengan file sumber (dicek unit test).
- Semua toggle tetap berfungsi tanpa JS (lewat query string).

---

## 8. F-16: Analisis Bentuk & Warna Pendukung

### 8.1 Prinsip
Fitur ini adalah **pengolahan citra klasik (NumPy murni)** sebagai informasi pendukung. Fitur ini **tidak memengaruhi** kelas, keyakinan, maupun status lot. Teks UI wajib menyatakannya.

### 8.2 Algoritma (Input = Citra 128×128 dari `to_model_image`, Sama dengan Input CNN)

1. `lum = 0.299R + 0.587G + 0.114B` (float, 0–255).
2. Estimasi latar: `bg = median(lum)` pada bingkai tepi 4 px.
3. `diff = bg − lum` (biji lebih gelap dari latar terang).
4. Ambang **Otsu** (NumPy, histogram 256 bin) pada `diff`, dengan `mask = diff > max(t_otsu, 12)`.
5. **Peredam bayangan:** piksel dengan kroma `max(R,G,B) − min(R,G,B) < 18` **dan** `diff < 2 × t` dianggap bayangan (keabuan/kebiruan) lalu dikeluarkan dari mask.
6. Ambil **komponen terhubung terbesar** (BFS 4-neighbour), lalu isi lubang (flood fill latar dari tepi).
7. Metrik:
   - `area_pct` = piksel mask / 16.384 × 100
   - `aspect_ratio` = √(λ₁/λ₂) dari eigenvalue kovarians koordinat piksel mask (PCA)
   - `roundness` = 4π·A / P², dengan P = jumlah piksel tepi mask (perkiraan kasar, dibatasi ≤ 1)
   - `mean_rgb` (rata-rata piksel mask) → hex
   - `brightness` = mean lum mask / 255 × 100
   - `uniformity` = 100 − min(100, std lum mask / 0,64) (makin tinggi makin seragam)
   - `dark_pct` = % piksel mask dengan lum < 60
8. **Keandalan:** `reliable=False` jika `area_pct < 3`, `area_pct > 85`, atau > 25% piksel tepi mask menyentuh batas gambar (biji terpotong).

### 8.3 Kebutuhan Fungsional

| ID | Kebutuhan |
| :--- | :--- |
| FR-16.1 | Modul `app/morphology.py`: `analyze(model_img: PIL.Image) -> dict`. Waktu proses ≤ 20 ms per citra |
| FR-16.2 | Hasil disimpan di `predictions.morph` (JSON) saat prediksi |
| FR-16.3 | Script `src/morph_reference.py` menghitung **median & IQR per kelas hanya dari split train** (data val/test tidak dipakai) untuk `aspect_ratio`, `roundness`, `brightness`, `dark_pct`, lalu menyimpannya ke `model/morph_reference.json` beserta `reliable_rate` per kelas |
| FR-16.4 | Script yang sama membuat `reports/morph_audit.png` (grid 4 kelas × 6 contoh: citra + kontur mask + nilai) untuk audit visual |
| FR-16.5 | **Gerbang kualitas:** jika `reliable_rate` di train < 90% untuk kelas mana pun, atau audit visual oleh tim menilai > 10% mask salah, maka `MORPH_ENABLED=False` dan kartu tidak ditampilkan. Kondisi ini dilaporkan ke user (tidak dipaksakan) |
| FR-16.6 | Deskriptor bentuk berbasis data referensi (bukan angka karangan): label "membulat" jika `aspect_ratio` ≤ median Peaberry, "lonjong" jika ≥ median Longberry, selain itu "oval" |

### 8.4 Spesifikasi UI (Hasil, D12)
Kartu `card` (padding 12 24 0):
- Judul "Analisis bentuk & warna" 15/700 + caption "Pendukung, bukan bagian dari keputusan CNN." 12/400 muted
- `kv-list`:
  - "Rasio panjang : lebar" → "1,42 · oval"
  - "Kebulatan" → "0,81"
  - "Luas biji di foto" → "38,5%"
  - "Warna rata-rata" → `color-swatch` + "#8A7B55"
  - "Kecerahan" → "47,2 / 100"
  - "Area gelap" → "3,1%"
- Caption pembanding (12/400/1,4 muted): "Median rasio di data latih: Premium 1,31 · Longberry 1,58 · Peaberry 1,17 · Defect 1,27" (angka dari `morph_reference.json`; contoh di sini hanya ilustrasi format)
- Jika `reliable=False`: `kv-list` diganti caption "Bentuk tidak dapat diukur dengan andal (biji terpotong atau latar tidak polos)."

### 8.5 Acceptance Criteria
- Unit test: elips sintetis 60×30 px pada latar putih → `aspect_ratio` 2,0 ± 0,1; lingkaran → `aspect_ratio` 1,0 ± 0,05 dan `roundness` ≥ 0,85; gambar polos → `reliable=False`.
- `morph_reference.json` dan `morph_audit.png` terbentuk dari split train saja.
- Gerbang kualitas FR-16.5 dievaluasi dan hasilnya dicatat di PROGRESS.

---

## 9. Perubahan Data, Konfigurasi, Route, dan Struktur File

### 9.1 Skema & Migrasi SQLite

```sql
-- Tabel baru
CREATE TABLE IF NOT EXISTS batches (
  id TEXT PRIMARY KEY,            -- uuid4 hex
  created_at TEXT NOT NULL,       -- ISO8601 UTC
  finalized_at TEXT,
  summary TEXT,                   -- JSON (FR-13.6)
  saved INTEGER NOT NULL DEFAULT 0,
  saved_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_batch_saved_created ON batches(saved, created_at DESC);

-- Kolom baru pada predictions (via migrasi, lihat bawah)
--   batch_id TEXT NULL, cam TEXT NULL, morph TEXT NULL,
--   source TEXT NOT NULL DEFAULT 'upload', true_label TEXT NULL
CREATE INDEX IF NOT EXISTS idx_pred_batch ON predictions(batch_id);
```

> [!WARNING]
> `CREATE TABLE IF NOT EXISTS` **tidak** menambah kolom ke tabel lama. `ensure_db_initialized()` wajib menjalankan migrasi idempoten: baca `PRAGMA table_info(predictions)`, lalu `ALTER TABLE predictions ADD COLUMN ...` hanya untuk kolom yang belum ada. Index `idx_pred_batch` dibuat **setelah** migrasi. Diuji pada DB lama (skema v1.0) dan DB baru.

Perubahan query: `list_saved`/`count_saved` diberi syarat `batch_id IS NULL`. Fungsi baru: `create_batch`, `get_batch`, `count_batch_items`, `list_batch_items`, `finalize_batch`, `mark_batch_saved`, `delete_batch`, `list_saved_batches`, `count_saved_batches`, `list_saved_for_export`. `purge_unsaved` diperluas (FR-13.11). `purge_orphan_files` tetap.

### 9.2 Konfigurasi Baru (`app/config.py`)

| Kunci | Default |
| :--- | :--- |
| `XAI_ENABLED` | `True` |
| `MODEL_XAI_TFLITE_PATH` | `model/coffee_cnn_xai.tflite` |
| `HEAD_WEIGHTS_PATH` | `model/head_weights.npz` |
| `LOT_MIN_IMAGES` / `LOT_MAX_IMAGES` | `2` / `20` |
| `LOT_FORM_MAX_BYTES` | `20 * 1024 * 1024` |
| `LOT_DEFECT_GOOD_MAX` / `LOT_DEFECT_WARN_MAX` | `5.0` / `15.0` |
| `LOT_LOWCONF_WARN_RATIO` | `0.30` |
| `MORPH_ENABLED` | `True` (bisa diubah oleh gerbang FR-16.5) |
| `MORPH_REFERENCE_PATH` | `model/morph_reference.json` |
| `SAMPLES_MANIFEST_PATH` | `app/static/samples/samples.json` |
| `EXPERIMENTS_PATH` | `model/experiments.json` |

### 9.3 Route Baru

| Method | Route | Fitur | Keterangan |
| :--- | :--- | :--- | :--- |
| GET | `/hasil/<id>?tampilan=foto\|fokus` | F-12 | Parameter baru pada route lama |
| GET | `/hasil/<id>/fokus.jpg` | F-12 | Overlay on-demand |
| GET | `/hasil/<id>/laporan` | F-14 | Laporan cetak |
| GET | `/lot` | F-13 | Form unggah |
| POST | `/lot` | F-13 | Fallback tanpa JS (maks. 20 MB) |
| GET | `/lot/<id>` | F-13 | Hasil lot (404 jika belum finalized/tidak ada) |
| POST | `/lot/<id>/simpan` · `/lot/<id>/hapus` | F-13 | CSRF |
| GET | `/lot/<id>/unduh.csv` · `/lot/<id>/laporan` | F-14 | |
| GET | `/riwayat?kelas=lot` · `/riwayat/unduh.csv` | F-13/F-14 | |
| POST | `/sampel/<sample_id>` | F-15 | CSRF |
| GET | `/panduan?cm=jumlah\|persen&kurva=banding\|s2` | F-15 | |
| POST | `/api/lot` · `/api/lot/<id>/selesai` | F-13 | Header CSRF, JSON |
| POST | `/api/predict` (+`batch_id`) · `/api/sample/<sample_id>` | F-13/F-15 | |

Semua `<id>` divalidasi `^[0-9a-f]{32}$`, `<sample_id>` divalidasi terhadap manifest. Respons API error tetap berformat `{"error":{"code","message"}}`. Kode baru: `bad_batch`, `lot_too_small`, `lot_full`, `bad_sample`.

### 9.4 Struktur File Baru/Berubah

```
src/export_xai.py            # FR-12.1–12.3
src/morph_reference.py       # FR-16.3–16.4
src/export_app_assets.py     # FR-15.1, FR-15.5
app/xai.py                   # FR-12.5
app/morphology.py            # FR-16.1
app/lot.py                   # blueprint lot (routes + API lot)
app/export.py                # CSV writer (FR-14.3–14.6)
app/templates/lot.html, lot_hasil.html, laporan_hasil.html, laporan_lot.html
app/templates/partials/sample_chips.html, view_toggle.html
app/static/css/print.css     # @media print
app/static/js/lot.js, panduan.js (+ perubahan hasil.js, scan.js)
app/static/samples/*.png, samples.json
app/static/reports/confusion_matrix_normalized.png, curves_comparison.png, curves_S2.png
model/coffee_cnn_xai.tflite, head_weights.npz, morph_reference.json, experiments.json
reports/xai_parity.json, morph_audit.png
tests/test_xai.py, test_morphology.py, test_lot.py, test_export_csv.py, test_samples.py, test_migration.py
```

---

## 10. Rencana Pengujian

### 10.1 Unit/Integration (pytest) — Target Coverage `app/` Tetap ≥ 80%

| File | Cakupan |
| :--- | :--- |
| `test_xai.py` | CAM analitik vs `tf.GradientTape` (5 citra, toleransi 1e-3), CAM nol → status kosong, shape/rentang, overlay berdimensi sama dengan foto, `fokus.jpg` 200/404 |
| `test_morphology.py` | Elips, lingkaran, gambar polos, biji terpotong, waktu ≤ 20 ms |
| `test_lot.py` | Buat → predict ×N → selesai; `bad_batch`; `lot_full` (item ke-21); `lot_too_small`; status di batas 5,0/15,0; simpan/hapus menghapus file; purge lot; fallback form tanpa JS; Riwayat `kelas=lot`; scan tunggal tidak tercampur item lot |
| `test_export_csv.py` | BOM, `;`, desimal koma, CRLF, jumlah baris, injection, filter |
| `test_samples.py` | Manifest valid, semua sampel dari split test (sha1), `bad_sample` 404, banner benar/salah, CSRF |
| `test_migration.py` | DB skema v1.0 → migrasi idempoten (dijalankan 2×) tanpa kehilangan data |
| `test_model.py` (diperluas) | Pola larangan import baru (§1) |

### 10.2 Black-Box (Lanjutan dari TC-20)

| ID | Skenario | Expected |
| :--- | :--- | :--- |
| TC-21 | Toggle "Area fokus AI" di Hasil | Overlay tampil sejajar foto, legend & caption muncul |
| TC-22 | Toggle tanpa JS (`?tampilan=fokus`) | Overlay tampil lewat reload |
| TC-23 | Hasil lama tanpa CAM | Toggle tidak tampil |
| TC-24 | Lot 5 foto valid | Halaman Hasil lot, komposisi & status benar |
| TC-25 | Lot berisi 1 file `.pdf` | Dilewati dengan alasan, lot tetap jadi |
| TC-26 | Lot hanya 1 foto valid | Pesan "Minimal 2 foto…" |
| TC-27 | Pilih 21 foto | Toast "Maksimal 20 foto per lot." |
| TC-28 | Double-click "Analisis lot" | Hanya satu sesi lot dibuat |
| TC-29 | Simpan lot → Riwayat filter Lot | Lot tampil dengan status chip |
| TC-30 | Hapus lot | Lot & semua file hilang |
| TC-31 | Buka item dari lot | Back kembali ke lot, tombol simpan per item tidak tampil |
| TC-32 | Unduh CSV Riwayat, buka di Excel | Kolom & angka benar |
| TC-33 | Unduh CSV lot | Satu baris per biji |
| TC-34 | Cetak laporan hasil (Chrome → PDF) | 1 halaman A4 rapi, tanpa tombol |
| TC-35 | Cetak laporan lot | Ringkasan + tabel per biji |
| TC-36 | Chip sampel di Sheet Tips | Hasil + banner kelas asli |
| TC-37 | Grid sampel di Panduan (8 sampel) | Semua bisa diprediksi |
| TC-38 | Toggle confusion matrix Jumlah/Persentase | Gambar berganti, zoom tetap jalan |
| TC-39 | Tabel eksperimen | Angka sama dengan `experiments_summary.csv` |
| TC-40 | Kartu analisis bentuk pada foto biji valid | Nilai tampil dengan desimal koma |
| TC-41 | Analisis bentuk pada foto biji terpotong | Pesan "tidak dapat diukur dengan andal" |
| TC-42 | Responsif 320–430 & desktop 1280 untuk layar baru | Tanpa overflow, target ≥ 44 px |

### 10.3 Visual QA
Screenshot 390×844 untuk: Scan (dengan link lot), Hasil (foto & fokus), Hasil sampel, Lot unggah, Lot proses, Hasil lot (3 status), Riwayat filter Lot, Panduan (semua kartu), laporan (print preview), lalu disimpan ke `reports/visual_qa/v1_1/`. **Bandingkan ulang 3 layar Figma untuk memastikan elemen asli tidak bergeser** (selisih ≤ 2 px).

---

## 11. Breakdown Task (Sprint 6)

> Aturan §0 TASKS tetap berlaku: berurutan, verifikasi, log di PROGRESS, satu commit per task `T8.x: ...`.

| ID | Task | PIC | Depends | Verifikasi |
| :--- | :--- | :---: | :--- | :--- |
| T8.0 | Migrasi DB + konfigurasi baru | A2 | – | `pytest tests/test_migration.py` |
| T8.1 | `src/export_xai.py` + `--verify` | A1 | – | `xai_parity.json` PASS |
| T8.2 | `app/xai.py` (CAM + overlay) | A1 | T8.1 | `pytest tests/test_xai.py` |
| T8.3 | Integrasi Predictor + route `fokus.jpg` + `view-toggle` Hasil | A2/A3 | T8.0, T8.2 | TC-21–23 |
| T8.4 | `app/morphology.py` + `src/morph_reference.py` + audit & gerbang | A1 | T8.0 | `pytest tests/test_morphology.py`, `morph_audit.png` |
| T8.5 | Kartu analisis bentuk di Hasil | A3 | T8.4 | TC-40–41 |
| T8.6 | `export_app_assets.py --samples` + route sampel + banner | A2 | T8.0 | `pytest tests/test_samples.py` |
| T8.7 | UI sampel di Tips & Panduan | A3 | T8.6 | TC-36–37 |
| T8.8 | Panduan interaktif (toggle CM, tabel eksperimen, metrik per kelas, kurva) | A3 | T8.6 (assets) | TC-38–39 |
| T8.9 | Blueprint lot: DB, API, route, fallback, purge | A2 | T8.0, T8.3 | `pytest tests/test_lot.py` |
| T8.10 | UI Lot unggah + `lot.js` + link di Scan | A3 | T8.9 | TC-24–28 |
| T8.11 | UI Hasil lot + filter Riwayat "Lot" | A3 | T8.9 | TC-29–31 |
| T8.12 | Ekspor CSV riwayat & lot | A2 | T8.9 | `pytest tests/test_export_csv.py`, TC-32–33 |
| T8.13 | Laporan cetak hasil & lot + `print.css` | A3 | T8.3, T8.5, T8.11 | TC-34–35 |
| T8.14 | Full pytest + coverage, black-box TC-21–42, visual QA v1.1, perluasan test larangan | A3 | T8.1–T8.13 | Coverage `app/` ≥ 80%, semua TC Valid |
| T8.15 | Update README, TESTING, DEPLOY (file model baru), CONTRIBUTION, Trello Sprint 6, PROGRESS | Semua | T8.14 | Review dokumen |

---

## 12. Risiko & Pertanyaan Terbuka

### 12.1 Risiko

| Risiko | Mitigasi |
| :--- | :--- |
| Peta CAM 8×8 terlalu kasar | Resize bicubic + caption kejujuran resolusi. Opsi lanjutan (bukan scope): CAM dari `b4_1_relu` 16×16 |
| Bayangan biji ikut tersegmentasi (F-16) | Peredam kroma + gerbang kualitas FR-16.5; fitur bisa dimatikan |
| Ambang status lot dianggap "standar resmi" | Disclaimer wajib FR-13.8 dan ambang dapat dikonfigurasi |
| Kuota CPU PythonAnywhere untuk lot 20 foto | Upload berurutan, inferensi ±5–15 ms per foto (TFLite) |
| Halaman Hasil makin panjang | Kartu tambahan di bawah elemen Figma; spacer Figma tetap mendorong aksi ke bawah |
| Lisensi sampel USK-Coffee (akademik) | Kredit + sitasi FR-15.4, dan hanya 8 citra test |

### 12.2 Pertanyaan untuk User (Perlu Dijawab Sebelum Eksekusi)
1. **Ambang status lot** 5% / 15% Defect: setuju, atau ada acuan dari dosen/literatur yang ingin dipakai?
2. **Riwayat:** setuju item lot **tidak** ikut muncul di filter Semua/kelas (hanya di filter "Lot")?
3. **Sampel:** setuju dipilih acak dari test set **tanpa cherry-pick**, sehingga ada kemungkinan sampel diprediksi salah saat demo (dan ditampilkan jujur)?
4. **Deviasi Figma D10–D16:** setuju dengan zona sisipan di §3.4, atau perlu didesain dulu di file Figma?
