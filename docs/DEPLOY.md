# Panduan Deployment & Operasional PythonAnywhere — KopiGrade (Fase 6: T6.1 s.d. T6.6)

> **Proyek:** KopiGrade — Klasifikasi Mutu Biji Kopi Arabika Menggunakan CNN Kustom Berbasis Web
> **Platform Target:** PythonAnywhere (Free / Beginner Plan — kuota disk 512 MB, HTTPS otomatis `https://<username>.pythonanywhere.com`)

---

## 1. Hasil Spike Runtime Inferensi di PythonAnywhere (T6.1)

Akun *Free* PythonAnywhere memiliki batas kuota penyimpanan **512 MB**. Untuk memastikan aplikasi muat di dalam kuota dan memiliki waktu respons cepat (≤ 3 detik), telah dievaluasi 4 opsi runtime inferensi yang didukung langsung oleh `app/predictor.py` (melalui fungsi `_create_tflite_interpreter` yang mencoba paket secara berurutan):

| Urutan Prioritas | Paket / Runtime | Ukuran Disk Tambahan di Virtualenv | Waktu Load Awal | Waktu Inferensi per Citra (CPU) | Paritas terhadap Keras | Keputusan |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1 (Utama Linux/PA)** | `ai-edge-litert` (`ai_edge_litert.interpreter.Interpreter`) | **~6 MB** | ~0,08 dtk | **~3–8 ms** | **100,00%** | **Prioritas #1 di PythonAnywhere Linux** (sangat ringan, resmi menggantikan `tflite-runtime` di Python 3.10/3.11) |
| **2 (Fallback TFLite)** | `tflite-runtime` (`tflite_runtime.interpreter.Interpreter`) | ~5 MB | ~0,08 dtk | ~4–10 ms | 100,00% | Fallback otomatis jika `ai-edge-litert` tidak terinstal |
| **3 (System Site-Packages / Lokal)** | `tensorflow.lite.Interpreter` (dari TensorFlow bawaan PA dengan `--system-site-packages`) | **0 MB** *(memakai system image PA)* | ~0,8 dtk | **~4–12 ms** | **100,00%** (`max_diff = 4,05e-6`) | **Prioritas #2 tanpa kuota disk** jika virtualenv dibuat dengan `--system-site-packages` |
| **4 (Fallback Keras)** | `keras.models.load_model` (`coffee_cnn.keras`) | 0 MB *(system TF)* | ~1,9 dtk | ~45–80 ms | Referensi (100%) | Cadangan jika `MODEL_BACKEND=keras` |

### Keputusan Arsitektur Inferensi (D8):
- **`MODEL_BACKEND` default:** `tflite` (membaca `model/coffee_cnn.tflite` yang hanya berukuran **2,36 MB**).
- **`requirements.txt` produksi:** hanya berisi paket inti ringan (`flask`, `werkzeug`, `pillow`, `numpy`, `python-dotenv`, `tzdata`) + `ai-edge-litert; sys_platform == 'linux'` sehingga di Linux PythonAnywhere hanya memakan **< 45 MB** total disk virtualenv, sedangkan di Windows/macOS otomatis memakai `tensorflow.lite.Interpreter` yang sudah ada.
- Selain itu, pembuatan virtualenv di PythonAnywhere menggunakan flag `--system-site-packages` agar pustaka sistem PythonAnywhere tetap tersedia sebagai cadangan tanpa memakan kuota 512 MB.

---

## 2. Persiapan Repositori GitHub (T6.2)

Pastikan seluruh artefak produksi sudah ter-commit di Git (dan folder besar telah di-ignore oleh `.gitignore`):

1. File yang **WAJIB ikut di-push ke GitHub**:
   - Kode aplikasi: `app/`, `src/`, `wsgi.py`, `requirements.txt`, `requirements-dev.txt`, `requirements-train.txt`
   - Model produksi & artefak v1.1 ringan: `model/coffee_cnn.tflite` (2,36 MB), `model/coffee_cnn_xai.tflite` (2,36 MB multi-output untuk Grad-CAM `b4_pool` + `probs`), `model/head_weights.npz` (134 KB bobot kepala `fc1` & `probs`), `model/morph_reference.json` (median referensi morfologi train set), `model/experiments.json`, `model/labels.json`, `model/model_card.json` (serta `model/coffee_cnn.keras` 7,54 MB)
   - Sampel uji & laporan statis: `app/static/samples/` (8 citra sampel deterministik test set + `samples.json`), `app/static/reports/` (`confusion_matrix.png`, `confusion_matrix_norm.png`, `curves_comparison.png`, `curves_S2.png`), `reports/`, `docs/`
2. Folder yang **TIDAK ikut di-push** (sudah diatur di `.gitignore`):
   - `data/` (dataset USK-Coffee mentah & processed)
   - `Dataset/` (dataset eksternal 17 kelas cacat)
   - `uploads/` (foto unggahan pengguna)
   - `instance/` (file database `kopigrade.sqlite`)
   - `.venv/`

Perintah push ke GitHub:
```bash
git remote add origin https://github.com/<username-github>/kopigrade-cnn.git
git branch -M main
git push -u origin main
```

---

## 3. Langkah Konfigurasi Web App di PythonAnywhere (T6.3)

### Langkah 3.1: Clone Repo & Buat Virtualenv di Bash Console PythonAnywhere
Buka tab **Consoles** → **Bash** di PythonAnywhere, lalu jalankan:

```bash
# 1. Clone repositori ke ~/kopigrade
git clone https://github.com/<username-github>/kopigrade-cnn.git ~/kopigrade
cd ~/kopigrade

# 2. Buat virtualenv Python 3.10 dengan --system-site-packages (hemat kuota disk 512 MB)
mkvirtualenv --python=python3.10 --system-site-packages kopigrade

# 3. Instal dependensi produksi ringan (termasuk ai-edge-litert di Linux)
pip install -r requirements.txt

# 4. Buat folder runtime dan inisialisasi database SQLite
mkdir -p ~/kopigrade/uploads ~/kopigrade/instance
flask --app wsgi init-db

# 5. Verifikasi cepat predictor TFLite dari console PA
python -c "from app import create_app; from app.predictor import get_predictor; app=create_app(); app.app_context().push(); p=get_predictor(); print('Loaded:', p.active_backend, p.model_version)"
```

### Langkah 3.2: Buat Web App Manual Configuration
1. Buka tab **Web** di dashboard PythonAnywhere → klik **Add a new web app**.
2. Pilih domain `<username>.pythonanywhere.com` → klik **Next**.
3. Pilih **Manual configuration (including virtualenvs)** → pilih **Python 3.10** → klik **Next**.
4. Pada bagian **Code**:
   - **Source code:** `/home/<username>/kopigrade`
   - **Working directory:** `/home/<username>/kopigrade`
5. Pada bagian **Virtualenv**:
   - Isi path: `/home/<username>/.virtualenvs/kopigrade`

### Langkah 3.3: Isi File Konfigurasi WSGI PythonAnywhere
Klik tautan **WSGI configuration file** (`/var/www/<username>_pythonanywhere_com_wsgi.py`), hapus seluruh isinya, dan ganti dengan kode berikut:

```python
import os
import sys

# 1. Tambahkan path proyek KopiGrade ke sys.path
project_home = os.path.expanduser("~/kopigrade")
if project_home not in sys.path:
    sys.path.insert(0, project_home)

# 2. Set environment variables produksi
os.environ.setdefault("SECRET_KEY", "ganti-dengan-secret-key-acak-64-karakter-anda")
os.environ.setdefault("MODEL_BACKEND", "tflite")
os.environ.setdefault("UPLOAD_DIR", os.path.join(project_home, "uploads"))
os.environ.setdefault("DATABASE", os.path.join(project_home, "instance", "kopigrade.sqlite"))

# 3. Impor WSGI application dari wsgi.py
from wsgi import application  # noqa: E402
```

### Langkah 3.4: Mapping Static Files & Force HTTPS
Masih di tab **Web** PythonAnywhere:
1. Pada bagian **Static files**, tambahkan mapping:
   - **URL:** `/static/`
   - **Directory:** `/home/<username>/kopigrade/app/static`
2. Pada bagian **Security**:
   - Aktifkan **Force HTTPS: Enabled (ON)** — *wajib agar API kamera `navigator.mediaDevices.getUserMedia` diizinkan oleh browser HP Android Chrome & iOS Safari*.
3. Scroll ke atas dan klik tombol hijau **Reload `<username>.pythonanywhere.com`**.

---

## 4. Checklist Smoke Test Online (T6.4)

Setelah klik **Reload**, lakukan verifikasi berikut dari laptop dan smartphone:

1. **Cek Endpoint Kesehatan (`/api/health`):**
   Buka `https://<username>.pythonanywhere.com/api/health` dan pastikan mengembalikan:
   ```json
   {
     "backend": "tflite (ai_edge_litert.interpreter)",
     "model_loaded": true,
     "model_version": "1.0.0-s2",
     "status": "ok"
   }
   ```
2. **Cek Keempat Layar Utama:**
   - `https://<username>.pythonanywhere.com/` (Layar Scan)
   - `https://<username>.pythonanywhere.com/riwayat` (Layar Riwayat)
   - `https://<username>.pythonanywhere.com/panduan` (Layar Panduan + Confusion Matrix)
3. **Uji Kamera Belakang di Smartphone (Android Chrome / iOS Safari):**
   - Buka URL HTTPS di HP, izinkan akses kamera, arahkan ke 1 biji kopi di latar putih, lalu tekan tombol **Shutter**.
   - Pastikan halaman `/hasil/<id>` terbuka dalam waktu ≤ 3 detik.
4. **Uji Alur Simpan, Filter, Hapus, & 404:**
   - Klik **Simpan ke riwayat** → buka tab **Riwayat** → uji chip filter `Premium` / `Longberry` / `Peaberry` / `Defect` → buka detail item → klik **Hapus dari riwayat**.
   - Buka `https://<username>.pythonanywhere.com/hasil/tidak-ada` → pastikan tampil halaman 404.
5. Simpan screenshot pengujian dari HP ke folder `reports/deploy_screenshots/`.

---

## 5. Konfigurasi Scheduled Task Pembersihan Harian (T6.5)

Agar kuota disk 512 MB di PythonAnywhere tidak penuh oleh foto prediksi yang tidak disimpan oleh pengguna:

1. Buka tab **Tasks** di dashboard PythonAnywhere.
2. Pada bagian **Scheduled tasks**, atur waktu eksekusi harian (mis. `20:00 UTC` / `03:00 WIB`) dengan perintah berikut:
   ```bash
   cd ~/kopigrade && ~/.virtualenvs/kopigrade/bin/flask --app wsgi purge-unsaved && ~/.virtualenvs/kopigrade/bin/flask --app wsgi purge-orphans
   ```
3. Perintah ini secara otomatis:
   - Menghapus semua record dengan `saved = 0` yang berumur > 24 jam beserta file gambar & thumbnail-nya di `uploads/`.
   - Menghapus file yatim (*orphan files*) di `uploads/` yang tidak memiliki referensi di tabel `predictions`.

---

## 6. Prosedur Update, Penggantian Model, & Troubleshooting (T6.6)

### 6.1 Prosedur Update Kode dari GitHub
Saat ada pembaruan kode di repositori GitHub, buka **Bash Console** PythonAnywhere:
```bash
cd ~/kopigrade
workon kopigrade
git pull origin main
pip install -r requirements.txt
flask --app wsgi init-db
```
Lalu buka tab **Web** dan klik **Reload `<username>.pythonanywhere.com`**.

### 6.2 Cara Mengganti Model CNN
Jika tim melatih ulang model baru:
1. Di komputer lokal, jalankan secara berurutan:
   ```bash
   python -m src.export --verify
   python -m src.export_xai --verify
   python -m src.morph_reference
   python -m src.export_app_assets --samples --reports
   ```
   untuk menghasilkan `model/coffee_cnn.tflite`, `model/coffee_cnn_xai.tflite`, `model/head_weights.npz`, `model/morph_reference.json`, `model/experiments.json`, `model/labels.json`, `model/model_card.json`, serta aset statis sampel/grafik terbaru, dan memastikan seluruh uji paritas lulus.
2. Commit dan push seluruh file tersebut ke GitHub.
3. Di PythonAnywhere Bash Console, jalankan `cd ~/kopigrade && git pull`, lalu klik **Reload** di tab **Web** (agar worker memuat ulang singleton `Predictor` dan menerapkan migrasi skema database idempoten otomatis).

### 6.3 Catatan Penting Operasional Akun Free PythonAnywhere
- **Perpanjangan 3 Bulanan (*Extend Web App*):** Akun *Free* PythonAnywhere mengharuskan pemilik akun menekan tombol **"Run until 3 months from today"** di tab **Web** minimal 1 kali setiap 3 bulan agar aplikasi tetap aktif.
- **Perpanjangan Scheduled Task:** Scheduled task di akun *Free* juga perlu diperpanjang secara berkala di tab **Tasks**.
- **Kuota Disk (512 MB) & CPU Harian:** Cek pemakaian kuota disk dengan perintah `du -sh ~ ~/.virtualenvs/* ~/kopigrade/*`. Karena menggunakan TFLite (`2,36 MB`) + `ai-edge-litert`, pemakaian CPU per prediksi hanya ~5–15 ms sehingga kuota CPU harian (100 detik CPU/hari) sanggup melayani ribuan prediksi per hari.

### 6.4 Troubleshooting Umum
| Gejala / Masalah | Penyebab Umum | Solusi |
| :--- | :--- | :--- |
| **Kamera tidak menyala di HP** | URL dibuka lewat `http://` bukan `https://` | Aktifkan **Force HTTPS** di tab **Web** PythonAnywhere dan buka `https://<username>.pythonanywhere.com` |
| **CSS / ikon SVG tidak muncul** | Static files mapping belum diatur | Pastikan di tab **Web** → **Static files**: URL `/static/` mengarah ke `/home/<username>/kopigrade/app/static` |
| **Error 502 Bad Gateway / ImportError** | Path virtualenv salah atau paket belum terinstal | Cek **Error log** di tab **Web**, pastikan path `/home/<username>/.virtualenvs/kopigrade` benar dan jalankan `pip install -r requirements.txt` |
| **Error `sqlite3.OperationalError: no such table`** | Database belum diinisialisasi | Jalankan `cd ~/kopigrade && ~/.virtualenvs/kopigrade/bin/flask --app wsgi init-db` |
