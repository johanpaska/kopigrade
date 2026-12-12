# Panduan Deployment PythonAnywhere — KopiGrade v2.0 (YOLO11s ONNX Runtime)

> **Platform Target:** PythonAnywhere (Free / Beginner Plan — kuota disk **512 MB**, HTTPS otomatis `https://<username>.pythonanywhere.com`)
> **Paket Siap Unggah:** `dist/kopigrade_pythonanywhere.zip` (**31,73 MB**, 83 file produksi inti — sudah mencakup `model/coffee_yolo.onnx` dan kode Flask tanpa beban PyTorch/TensorFlow)

---

## Cara Tercepat: Deploy via Upload ZIP (Rekomendasi — 5 Menit)

### Langkah 1: Unggah & Ekstrak ZIP di PythonAnywhere
1. Masuk ke akun **PythonAnywhere** (https://www.pythonanywhere.com).
2. Buka tab **Files** → klik **Upload a file** → pilih file:
   `c:\Users\Lenovo\Documents\AIT\dist\kopigrade_pythonanywhere.zip`
3. Buka tab **Consoles** → klik **Bash**, lalu jalankan perintah berikut:

```bash
# 1. Ekstrak ke ~/kopigrade dan hapus file ZIP agar hemat kuota 512 MB
cd ~
unzip -o kopigrade_pythonanywhere.zip
rm -f kopigrade_pythonanywhere.zip
cd ~/kopigrade

# 2. Buat virtualenv Python 3.10 (atau 3.11)
mkvirtualenv --python=python3.10 kopigrade

# 3. Instal dependensi produksi ringan (Flask + ONNX Runtime CPU saja)
pip install --no-cache-dir -r requirements-pythonanywhere.txt

# 4. Buat folder runtime & inisialisasi database SQLite
mkdir -p ~/kopigrade/uploads ~/kopigrade/instance
flask --app wsgi init-db

# 5. Verifikasi mesin YOLO11s ONNX berhasil termuat
python -c "from app import create_app; from app.predictor import get_predictor; app=create_app(); app.app_context().push(); p=get_predictor(); print('OK:', p.active_backend, p.model_version)"
```

---

### Langkah 2: Buat Web App (Manual Configuration)
1. Buka tab **Web** → klik **Add a new web app**.
2. Pilih domain `<username>.pythonanywhere.com` → **Next**.
3. Pilih **Manual configuration (including virtualenvs)** → pilih **Python 3.10** (samakan dengan versi `mkvirtualenv` di Langkah 1) → **Next**.
4. Pada bagian **Code**:
   - **Source code:** `/home/<username>/kopigrade`
   - **Working directory:** `/home/<username>/kopigrade`
5. Pada bagian **Virtualenv**:
   - Isi path: `/home/<username>/.virtualenvs/kopigrade`

---

### Langkah 3: Konfigurasi File WSGI
Klik tautan **WSGI configuration file** (`/var/www/<username>_pythonanywhere_com_wsgi.py`), hapus seluruh isi lama, lalu tempel kode berikut:

```python
import os
import sys

project_home = os.path.expanduser("~/kopigrade")
if project_home not in sys.path:
    sys.path.insert(0, project_home)

# Environment produksi KopiGrade v2.0 (YOLO11s ONNX)
os.environ.setdefault("SECRET_KEY", "ganti-dengan-kode-rahasia-acak-panjang-minimal-32-karakter")
os.environ.setdefault("MODEL_BACKEND", "yolo_onnx")
os.environ.setdefault("UPLOAD_DIR", os.path.join(project_home, "uploads"))
os.environ.setdefault("DATABASE", os.path.join(project_home, "instance", "kopigrade.sqlite"))

from wsgi import application  # noqa: E402
```

Klik **Save** (kanan atas editor).

---

### Langkah 4: Mapping Static Files, Force HTTPS, & Reload
Masih di tab **Web**:
1. Bagian **Static files**, tambahkan:
   - **URL:** `/static/`
   - **Directory:** `/home/<username>/kopigrade/app/static`
2. Bagian **Security**:
   - Aktifkan **Force HTTPS: Enabled (ON)** *(wajib agar kamera WebRTC di HP Android/iOS diizinkan browser)*.
3. Klik tombol hijau **Reload `<username>.pythonanywhere.com`**.

---

### Langkah 5 (Opsional): Tugas Terjadwal Pembersihan Harian
Agar kuota disk 512 MB tetap lega, buka tab **Tasks** → **Scheduled tasks** → tambahkan 1 tugas harian (misal `02:00 UTC`):

```bash
/home/<username>/.virtualenvs/kopigrade/bin/flask --app /home/<username>/kopigrade/wsgi.py purge-unsaved
```

---

## Verifikasi Online (*Smoke Test*)
1. Buka `https://<username>.pythonanywhere.com/api/health` → harus merespons JSON `{"status": "ok", ...}`.
2. Buka `https://<username>.pythonanywhere.com` → unggah foto 1 biji atau multi-biji kopi (atau coba tombol **Sampel Uji**) → hasil deteksi YOLO11s tampil dengan kotak pembatas.
3. Cek halaman `/riwayat`, mode `/lot`, laporan cetak PDF, dan `/panduan`.
