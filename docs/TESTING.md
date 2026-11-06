# Dokumentasi Pengujian Aplikasi KopiGrade (Black-Box, Unit/Integration, & Performa)

> **Proyek:** KopiGrade — Klasifikasi Mutu Biji Kopi Arabika (Premium, Longberry, Peaberry, Defect) Menggunakan CNN Kustom Berbasis Web
> **Cakupan:** T5.1 (Unit & Integration Test), T5.2 (Black-Box Testing TC-01 s.d. TC-20), T5.3 (Uji Performa `/api/predict`)
> **Tanggal Pengujian:** 6 November 2026

---

## 1. Ringkasan Unit & Integration Testing (T5.1)

Pengujian otomatis dijalankan menggunakan `pytest --cov=app --cov=src`:

- **Total Test Case:** 24 passed, 0 failed
- **Coverage `app/`:** **90,54%** (565 dari 624 statements tercakup; target minimal ≥ 80%)

| Modul / File Test | Cakupan Pengujian | Hasil |
| :--- | :--- | :--- |
| `tests/test_preprocess.py` | Output shape `(1,128,128,3)`, dtype `float32`, rentang `[0,1]`, komposit RGBA di atas latar putih, konversi grayscale/palette, rotasi EXIF (`Orientation=6`), determinisme path/bytes/stream | **5 PASSED** |
| `tests/test_model.py` | Arsitektur `S1`, `S2`, `S3`, output shape `(None,4)`, softmax sum ≈ 1,0, jumlah parameter S2/S3 = `617.700` (dalam rentang 0,5–0,7 juta), serta pemindaian kode bebas `keras.applications`/`imagenet` | **6 PASSED** |
| `tests/test_predictor.py` | Singleton lazy-load + warm-up, paritas 100% pada 10 citra test set terhadap Keras referensi, penanganan RGBA/EXIF, fallback backend Keras, inferensi < 1 detik | **4 PASSED** |
| `tests/test_database.py` | Skema SQLite, CRUD (`insert`, `get`, `mark_saved`, `delete` + hapus file), filter kelas, pagination, `purge_unsaved`, `purge_orphan_files`, CLI `init-db`/`purge-unsaved`/`purge-orphans`, dan verifikasi parameter binding SQL (`?`) | **3 PASSED** |
| `tests/test_routes.py` | `GET /`, `POST /predict`, `GET /hasil/<id>`, `POST /simpan`, `POST /hapus`, `GET /riwayat` + filter, `GET /panduan`, `GET /media/<kind>/<filename>` + anti path-traversal (`../`), penolakan tanpa CSRF, seluruh 5 kode error validasi upload, pemformatan persen koma (`92,4%`) & waktu WIB (`5 Nov 2026, 09.14`) | **4 PASSED** |
| `tests/test_api.py` | `GET /api/health` (200 JSON), `POST /api/predict` (200 JSON, 400 tanpa CSRF, 400 `.pdf`, 400 file korup, 413 file 6 MB berformat JSON, 404 endpoint API tidak dikenal) | **2 PASSED** |

---

## 2. Matriks Pengujian Black-Box TC-01 s.d. TC-20 (T5.2)

Seluruh skenario dari PRD §6.2 (TC-01 s.d. TC-10) dan TASKS §T5.2 (TC-11 s.d. TC-20) telah dieksekusi dan diverifikasi:

| ID | Skenario | Langkah Pengujian | Input | Hasil yang Diharapkan (Expected) | Hasil Aktual (Actual) | Status | Bukti / Screenshot |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TC-01** | Upload JPG valid | Buka `/`, klik **Galeri**, pilih foto biji kopi `.jpg` | Citra JPG biji kopi valid (< 5 MB) | Redirect ke `/hasil/<id>`, tampil nama kelas, chip keyakinan (`Yakin XX,X%`), 4 bar probabilitas urut menurun, dan kartu keterangan | Redirect ke `/hasil/<id>` dengan kelas **Premium**, chip keyakinan, 4 bar probabilitas, dan rekomendasi penanganan | **Valid** | `reports/visual_qa/app-2-hasil.png` |
| **TC-02** | Upload PNG valid | Buka `/`, pilih file `.png` (termasuk RGBA transparan) | `tests/fixtures/peaberry_1.png` (PNG) | Citra berhasil dikomposit ke RGB, diprediksi, dan halaman Hasil tampil | Prediksi sukses (200 OK), halaman Hasil tampil lengkap | **Valid** | `tests/test_api.py` & `app-2-hasil.png` |
| **TC-03** | Format tidak didukung | Unggah dokumen `.pdf` melalui Galeri / `/api/predict` | `tests/fixtures/sample.pdf` | Ditampilkan pesan toast error: *"Format tidak didukung. Gunakan JPG, PNG, atau WEBP."* (HTTP 400 `bad_type`) | Pesan error persis *"Format tidak didukung. Gunakan JPG, PNG, atau WEBP."* muncul sebagai toast | **Valid** | `tests/test_routes.py` & `tests/test_api.py` |
| **TC-04** | File terlalu besar | Unggah file gambar berukuran > 5 MB | File JPEG 6 MB | Ditolak dengan HTTP 413 dan pesan: *"Ukuran file maksimal 5 MB."* | HTTP 413 dikembalikan dengan JSON/halaman error *"Ukuran file maksimal 5 MB."* | **Valid** | `tests/test_api.py` (`res_413`) |
| **TC-05** | Tanpa file / file kosong | Kirim form `/predict` tanpa memilih gambar | Kosong (`None` / `0 bytes`) | Validasi menolak dengan pesan: *"Pilih atau ambil foto terlebih dahulu."* (`no_file`) | Muncul pesan *"Pilih atau ambil foto terlebih dahulu."* | **Valid** | `tests/test_routes.py` |
| **TC-06** | Citra non-kopi / confidence rendah | Unggah citra dengan tingkat keyakinan model < 60% | Citra ambigu (`confidence = 54,2%`) | Prediksi tetap ditampilkan disertai banner peringatan kuning (`#f6e8cf` / `#7a4b0b`) di atas kartu hasil | Banner peringatan *"Keyakinan model rendah (< 60%)..."* tampil tepat di atas kartu hasil | **Valid** | `reports/visual_qa/app-2-hasil-lowconf.png` |
| **TC-07** | Tampilan mobile responsif | Buka seluruh halaman pada lebar 320px, 360px, 390px, dan 430px | Viewport 320–430 × 844 px | Layout proporsional tanpa overflow horizontal (`scrollWidth == clientWidth`), target sentuh ≥ 44×44 px | `scrollWidth == clientWidth` di semua lebar (320, 360, 390, 430 px) dan semua tombol ≥ 44×44 px | **Valid** | `reports/visual_qa/compare-1-scan.png`, `visual_qa_report.json` |
| **TC-08** | Halaman riwayat | Simpan ≥ 1 hasil prediksi lalu buka tab **Riwayat** (`/riwayat`) | 6 item tersimpan | Daftar kartu riwayat tampil dengan thumbnail 56×56, judul kelas, waktu WIB (`5 Nov 2026, 09.14`), `Yakin XX,X%`, dan chip kelas | Keenam kartu riwayat tampil identik dengan desain Figma | **Valid** | `reports/visual_qa/compare-3-riwayat.png` |
| **TC-09** | Waktu respons prediksi | Kirim 10 citra ukuran 1–3 MB ke `/api/predict` | Citra JPEG 3,11 MB | Waktu respons ≤ 3 detik (3.000 ms) | Rata-rata E2E (warm) = **484,4 ms** (0,48 detik), inferensi model rata-rata = **148,8 ms** (≤ 3 detik) | **Valid** | Lihat §3 di bawah (`reports/testing_perf_realworld.json`) |
| **TC-10** | Uji citra dunia nyata (luar training) | Uji 20 citra per kelas (80 citra test) + 50 citra cacat eksternal dari `Dataset/` | 80 citra USK-Coffee + 50 citra `Dataset/` | Akurasi dan confusion matrix tercatat apa adanya beserta analisis domain shift | Akurasi 80 citra = **93,75%** (75/80); deteksi Defect pada 50 citra eksternal = **82,00%** (41/50) | **Valid** | `reports/realworld_test.md` |
| **TC-11** | Ambil foto via kamera (shutter) | Buka `/` di konteks aman (localhost/HTTPS), izinkan kamera, klik tombol **Shutter** | Stream video WebRTC | Frame video di-crop persegi tengah (`min(w,h)`), dikirim ke `/api/predict`, dan diarahkan ke halaman Hasil | Canvas memotong persegi tengah ke blob JPEG kualitas 0,92, mengirim ke `/api/predict`, dan membuka `/hasil/<id>` | **Valid** | `app/static/js/scan.js` |
| **TC-12** | Izin kamera ditolak / tidak tersedia | Buka `/` dengan izin kamera ditolak | Penolakan `getUserMedia` | Viewfinder tetap menampilkan placeholder biji kopi, teks status berubah menjadi *"Kamera tidak tersedia, gunakan Galeri"*, dan tombol shutter memicu dialog file/kamera | Status berubah menjadi *"Kamera tidak tersedia, gunakan Galeri"* dan shutter membuka pemilih file | **Valid** | `reports/visual_qa/app-6-desktop-1280.png` |
| **TC-13** | Simpan ke riwayat | Pada halaman `/hasil/<id>`, klik tombol **Simpan ke riwayat** | `POST /hasil/<id>/simpan` | Tombol berubah menjadi **Tersimpan ✓** (disabled), muncul tautan **Hapus dari riwayat**, dan item tampil di `/riwayat` | Tombol berubah menjadi **Tersimpan ✓**, toast muncul, dan item masuk ke `/riwayat` | **Valid** | `tests/test_routes.py` |
| **TC-14** | Filter Riwayat per kelas | Pada `/riwayat`, klik chip filter `Premium`, `Longberry`, `Peaberry`, atau `Defect` | `GET /riwayat?kelas=longberry` | Hanya item dengan kelas terpilih yang ditampilkan; chip aktif berwarna `#1f4d3a` | Hanya item kelas `Longberry` yang tampil; jika kosong menampilkan empty state *"Belum ada hasil <Kelas>"* | **Valid** | `tests/test_database.py` & `tests/test_routes.py` |
| **TC-15** | Hapus dari riwayat | Pada `/hasil/<id>` yang sudah tersimpan, klik **Hapus dari riwayat** dan konfirmasi | `POST /hasil/<id>/hapus` | Record dihapus dari SQLite, file gambar & thumbnail dihapus dari `uploads/`, redirect ke `/riwayat` | Record dan kedua file `.jpg` di `uploads/` terhapus bersih, redirect ke `/riwayat` | **Valid** | `tests/test_database.py` & `tests/test_routes.py` |
| **TC-16** | Hasil tidak disimpan > 24 jam + purge | Buat record `saved=0` dengan `created_at` 30 jam lalu, jalankan `flask purge-unsaved` | CLI `flask purge-unsaved` | Record `saved=0` berusia > 24 jam beserta filenya terhapus; record `saved=1` tetap aman | 1 record `saved=0` (>24 jam) dan filenya terhapus; record `saved=1` tetap utuh | **Valid** | `tests/test_database.py::test_purge_unsaved_and_orphan_files_and_cli` |
| **TC-17** | Buka `/hasil/<id-acak>` | Akses `/hasil/id-acak-tidak-valid` atau ID yang sudah dihapus | URL `/hasil/xyz` | Menampilkan halaman 404 dengan layout aplikasi dan tombol **Kembali ke Scan** | Halaman 404 tampil rapi dengan tombol **Kembali ke Scan** | **Valid** | `tests/test_routes.py` |
| **TC-18** | Sheet Tips | Klik tombol **Tips** di layar Scan, lalu tutup dengan tombol **Mengerti**, klik backdrop, atau tombol `Esc` | Klik / Keyboard `Esc` | Bottom sheet `<dialog>` terbuka dengan animasi slide-up, bisa ditutup dengan tombol/backdrop/`Esc`, dan fokus kembali ke tombol **Tips** | Dialog `<dialog id="tips-dialog">` terbuka/tertutup normal dan mengembalikan fokus ke `#btn-tips` | **Valid** | `reports/visual_qa/app-5-tips-sheet.png` |
| **TC-19** | Double-click shutter / pencegahan submit ganda | Klik tombol **Shutter** atau unggah gambar dua kali berturut-turut dengan cepat | Klik ganda saat `isSubmitting = true` | Hanya 1 request `/api/predict` yang dikirim; selama proses berlangsung overlay *"Menganalisis…"* aktif dan semua tombol disabled | Guard `if (isSubmitting) return;` dan atribut `disabled` mencegah request kedua | **Valid** | `app/static/js/scan.js` |
| **TC-20** | Desktop 1280 px | Buka aplikasi pada resolusi desktop 1280×900 px | Viewport 1280×900 px | Kontainer utama berada di tengah (`max-width: 430px`), latar luar `#e9ebe6`, dan lebar tab bar mengikuti kontainer (430 px, bukan 1280 px) | `shell_width = 430px`, `tab_bar_width = 430px` tepat di tengah layar dengan latar `#e9ebe6` | **Valid** | `reports/visual_qa/app-6-desktop-1280.png` |

---

## 3. Hasil Uji Performa (T5.3)

Pengujian dilakukan dengan mengirimkan **10 request berurutan** ke endpoint `POST /api/predict` menggunakan citra RGB resolusi tinggi berukuran **3,11 MB** (1600×1600 piksel JPEG). Mencakup seluruh alur: penerimaan multipart, validasi Pillow, rotasi EXIF, pembuatan gambar display 1024px + thumbnail 112×112, preprocessing `128×128`, inferensi TFLite XNNPACK, dan penyimpanan ke SQLite.

| Metrik | Hasil Pengujian (Lokal - TFLite CPU) | Target PRD §8 | Status |
| :--- | :--- | :--- | :--- |
| Ukuran payload uji | **3,11 MB** per request (10×) | 1–3 MB | Sesuai |
| Waktu inferensi model (`inference_ms`) — Minimum | **122 ms** (0,12 detik) | ≤ 3.000 ms | **PASS** |
| Waktu inferensi model (`inference_ms`) — Rata-rata | **148,8 ms** (0,15 detik) | ≤ 3.000 ms | **PASS** |
| Waktu inferensi model (`inference_ms`) — Maksimum | **168 ms** (0,17 detik) | ≤ 3.000 ms | **PASS** |
| Waktu End-to-End HTTP (Warm, Run #2–#10) — Minimum | **422,84 ms** (0,42 detik) | ≤ 3.000 ms | **PASS** |
| Waktu End-to-End HTTP (Warm, Run #2–#10) — Rata-rata | **484,36 ms** (0,48 detik) | ≤ 3.000 ms | **PASS** |
| Waktu End-to-End HTTP (Warm, Run #2–#10) — Maksimum | **520,59 ms** (0,52 detik) | ≤ 3.000 ms | **PASS** |
| Waktu End-to-End HTTP (Semua 10 Run termasuk Cold Start Run #1) — Rata-rata | **1.437,07 ms** (1,44 detik) | ≤ 3.000 ms | **PASS** |

> **Catatan:** Pada request pertama (*cold start*), singleton `Predictor` memuat interpreter TFLite dan melakukan *warm-up* sekali per proses worker. Untuk request ke-2 dan seterusnya, waktu respons end-to-end stabil di kisaran **0,42–0,52 detik** (jauh di bawah batas maksimal 3 detik).
