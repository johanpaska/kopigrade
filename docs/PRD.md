# PRD: Klasifikasi Mutu Biji Kopi Arabika Menggunakan CNN Kustom Berbasis Web

| Item | Keterangan |
| :--- | :--- |
| **Nama Produk** | *KopiGrade* (nama kerja, boleh diganti) |
| **Judul Penelitian** | Klasifikasi Mutu Biji Kopi Arabika (Premium, Longberry, Peaberry, Defect) Menggunakan Convolutional Neural Network Kustom Berbasis Web |
| **Mata Kuliah** | AIT, Tugas Besar |
| **Tim** | Maks. 3 orang (lihat §12) |
| **Metodologi** | Scrum (dokumentasi di Trello) |
| **Platform Deploy** | PythonAnywhere (online) |
| **Versi Dokumen** | v1.0, 6 November 2026 |

---

## 1. Ringkasan Eksekutif

Sortasi mutu biji kopi hijau (*green bean*) Arabika di tingkat petani dan UMKM masih banyak dikerjakan manual dengan mata. Cara ini lambat, subjektif, dan hasilnya tidak konsisten. Proyek ini membangun **aplikasi web** yang menerima foto biji kopi hijau lalu mengklasifikasikannya ke dalam **4 kelas mutu**, yaitu **Premium, Longberry, Peaberry, dan Defect**. Klasifikasinya dikerjakan oleh **model CNN yang dirancang dan dilatih sendiri dari nol** (tanpa *pre-trained model* atau *transfer learning*). Aplikasi di-deploy online di PythonAnywhere, diuji dengan *confusion matrix* dan metrik klasifikasi, lalu didokumentasikan dalam bentuk jurnal yang di-submit ke OJS.

---

## 2. Latar Belakang & Rumusan Masalah

### 2.1 Latar Belakang
- Indonesia termasuk produsen kopi terbesar dunia, dan Arabika (mis. Gayo, Toraja, Kintamani) adalah komoditas bernilai ekspor tinggi.
- Harga jual sangat dipengaruhi **grade/mutu biji**. Biji *peaberry* dan *longberry* punya nilai jual khusus, sedangkan biji *defect* menurunkan grade (mengacu pada SNI 01-2907-2008 tentang Biji Kopi).
- Sortasi manual butuh tenaga terlatih dan rawan kelelahan visual.
- *Computer vision* berbasis CNN terbukti efektif untuk klasifikasi citra pertanian (lihat §3).

### 2.2 Rumusan Masalah
1. Bagaimana merancang arsitektur CNN kustom yang mampu mengklasifikasikan citra biji kopi Arabika ke dalam 4 kelas mutu?
2. Seberapa baik performa model tersebut, diukur dengan *accuracy, precision, recall, F1-score,* dan *confusion matrix*?
3. Bagaimana mengimplementasikan model tersebut dalam aplikasi web yang dapat diakses online?

### 2.3 Tujuan
1. Membangun model CNN kustom dengan target akurasi uji ≥ 85% dan *macro F1-score* ≥ 0,85.
2. Membangun aplikasi web klasifikasi mutu kopi yang online di PythonAnywhere.
3. Menyajikan matriks pengujian model dan pengujian fungsional aplikasi.
4. Menulis dan men-submit artikel ilmiah ke jurnal ber-OJS.

### 2.4 Batasan Masalah
- Objek: **biji kopi hijau Arabika** (bukan *roasted*, bukan Robusta).
- Input: **1 citra = 1 biji kopi** dengan latar belakang relatif polos.
- Output: 4 kelas (Premium, Longberry, Peaberry, Defect). Sub-jenis *defect* tidak diklasifikasikan.
- Model **wajib dibangun sendiri** (tidak memakai VGG, ResNet, MobileNet, EfficientNet, YOLO, ViT, maupun API AI pihak ketiga).

---

## 3. Tinjauan Literatur (Syarat: Min. 3 Jurnal Bereputasi, ≤ 5 Tahun)

> [!IMPORTANT]
> Daftar di bawah adalah **kandidat referensi** dari hasil penelusuran awal. Setiap anggota **wajib memverifikasi** judul, penulis, tahun, DOI, dan peringkat jurnal (Scopus Q1–Q4 / SINTA 1–2) sebelum dikutip. Karena sekarang tahun 2026, batas aman tahun terbit adalah **2022–2026**.

| # | Referensi (kandidat) | Tahun | Relevansi |
| :--- | :--- | :--- | :--- |
| 1 | Febriana, A., Muchtar, K., Dawood, R., Lin, C.-Y. *USK-COFFEE Dataset: A Multi-class Green Arabica Coffee Bean Dataset for Deep Learning.* IEEE CyberneticsCom | 2022 | **Sumber dataset utama**, dengan 4 kelas yang sama persis dengan topik ini |
| 2 | Arwatchananukul, S. et al. *Implementing a deep learning model for defect classification in Thai Arabica green coffee beans.* Smart Agricultural Technology (Elsevier) | 2024 | Klasifikasi *defect* kopi Arabika dengan deep learning |
| 3 | Przybył, K. et al. *Application of Machine Learning to Assess the Quality of Food Products – Case Study: Coffee Bean.* Applied Sciences (MDPI) | 2023 | Penilaian mutu biji kopi berbasis ML/CNN |
| 4 | Studi CNN pada dataset USK-Coffee di jurnal SINTA (cari di Garuda / Google Scholar: *"USK-Coffee" CNN*) | 2023–2025 | Pembanding akurasi & arsitektur |

**Celah penelitian (*research gap*)** yang diangkat: kebanyakan studi pada dataset ini memakai *transfer learning* model besar (ResNet, MobileNet, EfficientNet) yang berat untuk di-deploy. Proyek ini menawarkan **CNN kustom yang ringan** (< 5 MB), dilatih dari nol, dan **dapat berjalan di hosting gratis berspesifikasi rendah** (PythonAnywhere).

---

## 4. Dataset

### 4.1 Sumber Data (Sekunder)
| Item | Keterangan |
| :--- | :--- |
| Nama | **USK-Coffee Dataset** (Universitas Syiah Kuala) |
| Sumber | Kaggle / comvislab-usk.org |
| Jenis | Citra RGB biji kopi hijau Arabika, 1 biji per citra |
| Kelas | `defect`, `longberry`, `peaberry`, `premium` |
| Jumlah | ± 8.000 citra (± 2.000 per kelas, seimbang) |
| Resolusi asli | 256 × 256 piksel |

> [!WARNING]
> **Ketidaksesuaian dataset lokal.** Folder `Dataset/` di workspace saat ini berisi **17 kelas jenis cacat** (Broken, Cut, Full Black, Fungus Damage, dll., ± 980 citra). Folder ini **bukan** dataset 4 kelas yang dibutuhkan topik. Opsi:
> - **(Rekomendasi)** Unduh USK-Coffee dan gunakan sebagai dataset utama.
> - Opsional: gabungkan dataset 17 kelas ke kelas `Defect` sebagai data tambahan (perlu dicek konsistensi latar & pencahayaan agar tidak menimbulkan bias).

### 4.2 Deskripsi Kelas
| Kelas | Ciri Visual | Nilai Bisnis |
| :--- | :--- | :--- |
| **Premium** | Biji pipih (*flat bean*) utuh, ukuran & warna seragam, tanpa cacat | Grade tinggi |
| **Longberry** | Bentuk memanjang/lonjong | Nilai jual khusus |
| **Peaberry** | Bulat/lonjong tanpa sisi pipih (biji tunggal dalam ceri) | Nilai jual premium khusus |
| **Defect** | Pecah, hitam, berjamur, berlubang serangga, asam, dll. | Menurunkan grade, harus disortir |

### 4.3 Pembagian Data
Split **stratified** dengan *seed* tetap (42):

| Subset | Proporsi | ± Jumlah |
| :--- | :--- | :--- |
| Train | 70% | 5.600 |
| Validation | 15% | 1.200 |
| Test | 15% | 1.200 |

> [!CAUTION]
> Data **test** hanya dipakai **sekali** di akhir untuk pelaporan. Data test tidak boleh dipakai untuk *tuning* atau augmentasi.

### 4.4 Preprocessing & Augmentasi
- **Preprocessing (semua subset):** resize ke **128 × 128**, konversi RGB, normalisasi piksel ke [0, 1].
- **Augmentasi (hanya train):** *random flip* horizontal/vertikal, rotasi ±20°, zoom ±10%, *brightness/contrast* ±10%.

---

## 5. Desain Arsitektur CNN Kustom

### 5.1 Arsitektur
```mermaid
flowchart LR
    A["Input 128x128x3"] --> B["Block 1: Conv2D 32 x2 + BN + ReLU, MaxPool"]
    B --> C["Block 2: Conv2D 64 x2 + BN + ReLU, MaxPool"]
    C --> D["Block 3: Conv2D 128 x2 + BN + ReLU, MaxPool"]
    D --> E["Block 4: Conv2D 256 + BN + ReLU, MaxPool"]
    E --> F["GlobalAveragePooling2D"]
    F --> G["Dense 128 ReLU + Dropout 0.5"]
    G --> H["Dense 4 Softmax"]
```

| Layer | Konfigurasi | Output Shape |
| :--- | :--- | :--- |
| Input | 128×128×3 | 128×128×3 |
| Conv2D ×2 + BN + ReLU | 32 filter, 3×3, padding *same* | 128×128×32 |
| MaxPooling2D + Dropout 0.25 | 2×2 | 64×64×32 |
| Conv2D ×2 + BN + ReLU | 64 filter, 3×3 | 64×64×64 |
| MaxPooling2D + Dropout 0.25 | 2×2 | 32×32×64 |
| Conv2D ×2 + BN + ReLU | 128 filter, 3×3 | 32×32×128 |
| MaxPooling2D + Dropout 0.3 | 2×2 | 16×16×128 |
| Conv2D + BN + ReLU | 256 filter, 3×3 | 16×16×256 |
| MaxPooling2D | 2×2 | 8×8×256 |
| GlobalAveragePooling2D | – | 256 |
| Dense + Dropout 0.5 | 128, ReLU | 128 |
| Dense (output) | 4, Softmax | 4 |

**Estimasi:** ± 0,6 juta parameter, ukuran file model ± 2,5 MB, sehingga ringan untuk PythonAnywhere.

**Alasan desain:**
- *GlobalAveragePooling* dipakai sebagai pengganti *Flatten* untuk menekan jumlah parameter dan *overfitting*.
- *BatchNormalization* membuat training lebih stabil dan cepat konvergen.
- 4 blok konvolusi cukup untuk menangkap fitur **bentuk** (peaberry vs. premium vs. longberry) dan **tekstur/warna** (defect).

### 5.2 Konfigurasi Training
| Hyperparameter | Nilai |
| :--- | :--- |
| Framework | TensorFlow / Keras |
| Lingkungan training | Google Colab (GPU T4) |
| Optimizer | Adam, lr = 1e-3 |
| Loss | Categorical Cross-Entropy |
| Batch size | 32 |
| Epoch | Maks. 50 |
| Callback | EarlyStopping (val_loss, patience 10, restore best), ReduceLROnPlateau (factor 0.5, patience 4), ModelCheckpoint |
| Bobot awal | **Random init (dari nol)**, tanpa `weights='imagenet'` |

### 5.3 Eksperimen (untuk Bahan Jurnal)
Minimal 3 skenario dibandingkan, lalu model terbaik dipilih untuk deploy:

| Skenario | Variasi |
| :--- | :--- |
| S1 | Baseline: 3 blok konvolusi, tanpa augmentasi |
| S2 | 4 blok + BN + Dropout, tanpa augmentasi |
| S3 | 4 blok + BN + Dropout + augmentasi (**kandidat final**) |
| S4 (opsional) | Variasi ukuran input 96 / 128 / 160 |

---

## 6. Evaluasi & Matriks Pengujian

### 6.1 Pengujian Model (pada Test Set)
| Metrik | Target |
| :--- | :--- |
| Accuracy | ≥ 85% |
| Precision / Recall / F1 per kelas | ≥ 0,80 |
| Macro F1-score | ≥ 0,85 |

Artefak yang wajib disajikan:
1. **Confusion matrix 4×4** (heatmap).
2. **Classification report** (precision, recall, F1, support per kelas).
3. **Kurva accuracy & loss** (train vs. validation) per epoch.
4. Tabel perbandingan skenario S1–S3.
5. Contoh prediksi benar & salah beserta analisisnya (mis. peaberry tertukar dengan premium).

### 6.2 Pengujian Aplikasi (Black-Box)
| ID | Skenario | Input | Hasil yang Diharapkan |
| :--- | :--- | :--- | :--- |
| TC-01 | Upload JPG valid | Foto biji kopi `.jpg` | Tampil kelas + confidence |
| TC-02 | Upload PNG valid | `.png` | Tampil kelas + confidence |
| TC-03 | Format tidak didukung | `.pdf` / `.gif` | Pesan error "format tidak didukung" |
| TC-04 | File terlalu besar | > 5 MB | Pesan error ukuran file |
| TC-05 | Tanpa file | Klik "Analisis" tanpa upload | Validasi: "pilih gambar terlebih dahulu" |
| TC-06 | Citra non-kopi | Foto kucing | Tetap ada prediksi, dan muncul peringatan jika confidence < 60% |
| TC-07 | Tampilan mobile | Akses dari HP | Layout responsif |
| TC-08 | Halaman riwayat | Setelah ≥ 1 prediksi | Riwayat tampil di tabel |
| TC-09 | Waktu respons | 1 gambar | ≤ 3 detik di PythonAnywhere |
| TC-10 | Uji 20 citra baru per kelas | 80 citra di luar dataset | Akurasi dicatat sebagai *real-world test* |

### 6.3 User Acceptance Test (Opsional, Nilai Tambah)
Kuesioner skala Likert (5–10 responden, mis. teman atau penjual kopi) untuk aspek kemudahan, kecepatan, dan kegunaan.

---

## 7. Kebutuhan Fungsional

| ID | Fitur | Prioritas | Deskripsi |
| :--- | :--- | :--- | :--- |
| F-01 | Upload citra | **Must** | Upload JPG/JPEG/PNG maks. 5 MB, dengan *drag & drop* + preview |
| F-02 | Klasifikasi | **Must** | Model CNN memprediksi 1 dari 4 kelas |
| F-03 | Hasil prediksi | **Must** | Menampilkan label kelas, *confidence* (%), dan bar probabilitas keempat kelas |
| F-04 | Deskripsi kelas | **Must** | Penjelasan ciri & rekomendasi (mis. "Defect: sebaiknya disortir") |
| F-05 | Peringatan confidence rendah | Should | Jika confidence < 60%: "Hasil kurang yakin, pastikan foto 1 biji kopi dengan latar polos" |
| F-06 | Riwayat prediksi | Should | Menyimpan waktu, thumbnail, dan hasil ke SQLite |
| F-07 | Halaman "Tentang Model" | **Must** | Arsitektur CNN, info dataset, confusion matrix, akurasi (untuk transparansi & presentasi) |
| F-08 | Panduan foto | Should | Tips mengambil foto yang baik |
| F-09 | Ambil foto dari kamera HP | Could | `<input capture="environment">` |
| F-10 | Prediksi batch | Could | Upload beberapa gambar sekaligus, lalu tampil rekap jumlah per kelas |
| F-11 | REST API | Could | `POST /api/predict` mengembalikan JSON |

## 8. Kebutuhan Non-Fungsional

| Aspek | Kebutuhan |
| :--- | :--- |
| Performa | Inferensi ≤ 3 detik per citra; model dimuat **sekali** saat server start |
| Ukuran | File model ≤ 10 MB; total proyek di bawah kuota disk PythonAnywhere free (512 MB) |
| Ketersediaan | Online 24/7 di `<username>.pythonanywhere.com` |
| Keamanan | Validasi ekstensi & MIME, `secure_filename`, batas `MAX_CONTENT_LENGTH`, file upload dihapus berkala |
| Usability | Responsif (desktop & mobile), Bahasa Indonesia |
| Maintainability | Kode modular, di GitHub, dengan README |
| Reproducibility | Seed tetap, notebook training terdokumentasi, `requirements.txt` |

---

## 9. Desain Antarmuka (Figma)

Link Figma: https://www.figma.com/design/ZdZPrPS41GvS4dwXjlUrxm/Untitled

| Halaman | Komponen Utama |
| :--- | :--- |
| **1. Beranda / Klasifikasi** | Header + logo, judul & deskripsi singkat, area *drag & drop*, preview gambar, tombol **"Analisis Mutu"**, tips foto |
| **2. Hasil** | Gambar input, **badge kelas** (warna: Premium hijau, Longberry biru, Peaberry ungu, Defect merah), confidence besar, bar chart probabilitas 4 kelas, deskripsi & rekomendasi, tombol "Analisis Lagi" |
| **3. Riwayat** | Tabel: waktu, thumbnail, kelas, confidence |
| **4. Tentang Model** | Diagram arsitektur CNN, info dataset, confusion matrix, kurva training, metrik |
| **5. Tim** | Nama, NIM, peran tiap anggota |

```mermaid
flowchart LR
    A["Beranda"] -->|"Upload + Analisis"| B["Proses CNN"]
    B --> C["Halaman Hasil"]
    C -->|"Analisis Lagi"| A
    A --> D["Riwayat"]
    A --> E["Tentang Model"]
    A --> F["Tim"]
```

---

## 10. Arsitektur Sistem & Tech Stack

```mermaid
flowchart TD
    U["Pengguna (Browser)"] -->|"HTTP POST gambar"| W["Flask App - PythonAnywhere"]
    W --> P["Preprocessing: Pillow + NumPy (resize 128, normalisasi)"]
    P --> M["Model CNN Kustom (.keras / .tflite)"]
    M --> R["Probabilitas 4 kelas"]
    R --> DB[("SQLite - Riwayat")]
    R --> W
    W -->|"HTML hasil"| U
    T["Google Colab: training"] -->|"export model"| M
```

| Layer | Teknologi |
| :--- | :--- |
| Training | Python 3.10+, TensorFlow/Keras, scikit-learn (metrik), Matplotlib/Seaborn |
| Backend | Flask |
| Inferensi | TensorFlow/Keras (opsi utama) atau TFLite (lebih ringan) |
| Frontend | HTML (Jinja2), CSS (Bootstrap 5 / Tailwind CDN), JavaScript vanilla |
| Database | SQLite |
| Hosting | PythonAnywhere |
| Versioning | Git + GitHub |
| Manajemen proyek | Trello (Scrum) |

> [!NOTE]
> Akun free PythonAnywhere punya batas disk 512 MB dan kuota CPU harian. Cek dulu apakah TensorFlow sudah tersedia di environment bawaan (`pip list | grep tensorflow`). Jika ukuran atau kecepatan bermasalah, konversi model ke **TFLite** dan pakai interpreter yang lebih ringan. Hal ini wajib diuji pada **Sprint 1** (spike deploy).

### 10.1 Struktur Folder Proyek
```
AIT/
├── Dataset/                    # dataset mentah (tidak di-upload ke PythonAnywhere)
├── notebooks/
│   └── training_cnn.ipynb      # EDA, preprocessing, training, evaluasi
├── model/
│   ├── coffee_cnn.keras        # / coffee_cnn.tflite
│   └── labels.json
├── app/
│   ├── app.py                  # Flask routes
│   ├── predictor.py            # load model + inferensi
│   ├── database.py             # SQLite riwayat
│   ├── static/ (css, js, img, uploads/)
│   └── templates/ (base, index, result, history, about, team).html
├── reports/                    # confusion matrix, kurva, classification report
├── requirements.txt
└── README.md
```

### 10.2 Endpoint
| Method | Route | Fungsi |
| :--- | :--- | :--- |
| GET | `/` | Halaman upload |
| POST | `/predict` | Proses gambar, lalu render hasil |
| GET | `/history` | Riwayat |
| GET | `/about` | Info model & metrik |
| GET | `/team` | Info tim |
| POST | `/api/predict` | (Opsional) JSON `{label, confidence, probabilities}` |

---

## 11. Pemetaan ke Instruksi Tugas Besar

| # | Instruksi Dosen | Bagaimana PRD Ini Memenuhinya |
| :--- | :--- | :--- |
| 1 | Kelompok maks. 3 orang | §12 Pembagian peran 3 anggota |
| 2 | Aplikasi berbasis AI (CNN) | §5 CNN kustom, §7 aplikasi web |
| 3 | Data berupa citra | §4 Citra RGB biji kopi |
| 4 | Topik dari min. 3 jurnal bereputasi (< 5 thn) | §3 Tinjauan literatur |
| 5 | Data primer/sekunder | §4.1 Sekunder (USK-Coffee); opsional data uji primer (TC-10) |
| 6 | Topik berbeda tiap kelompok | Klasifikasi mutu 4 kelas kopi Arabika (konfirmasi ke dosen) |
| 7 | **Tidak boleh pakai model AI yang sudah ada** | §2.4 & §5.2, arsitektur dirancang sendiri dengan bobot random init |
| 8 | Online di PythonAnywhere | §8, §10 |
| 9 | Setiap anggota berkontribusi di kode/model | §12, setiap anggota memegang 1 bagian kode + commit GitHub sebagai bukti |
| 10 | Aplikasi diuji + matriks pengujian | §6 Confusion matrix, metrik, black-box test |
| 11 | Tulis & submit jurnal (OJS) | §14 |
| 12 | Presentasi | §15 Deliverables (PPT) |
| 13 | Dokumentasi/artefak | §15 |
| 14 | Scrum | §13 Sprint plan + Trello |

---

## 12. Tim & Pembagian Peran

> Isi nama dan NIM. Setiap anggota **wajib** punya kontribusi kode yang terlihat di riwayat commit GitHub.

| Anggota | Peran Scrum | Tanggung Jawab Teknis (Kode) |
| :--- | :--- | :--- |
| Anggota 1 | Product Owner + ML Engineer | Preprocessing, augmentasi, **desain & training CNN**, eksperimen S1–S3 |
| Anggota 2 | Scrum Master + Backend Engineer | Flask, `predictor.py`, SQLite, **deploy PythonAnywhere**, evaluasi model (confusion matrix) |
| Anggota 3 | Frontend + QA + Penulis Utama | Desain Figma, template HTML/CSS/JS, black-box testing, koordinasi jurnal & PPT |

Semua anggota ikut menulis jurnal sesuai bagiannya: Metode (A1), Implementasi (A2), Pengujian & Pendahuluan (A3).

---

## 13. Rencana Scrum & Trello

### 13.1 Struktur Board Trello
**List:** `Product Backlog` → `Sprint Backlog` → `In Progress` → `Review/Testing` → `Done`
**Label:** 🟦 Dataset · 🟩 Model · 🟨 Backend · 🟪 Frontend · 🟥 Dokumentasi/Jurnal
**Kartu wajib hari ini (target 11.10):** ① Dataset yang digunakan · ② Desain arsitektur CNN · ③ Desain interface (link Figma)

### 13.2 Sprint Plan (1 sprint = 1 minggu, sesuaikan dengan deadline dosen)
| Sprint | Sprint Goal | Backlog Utama | Output |
| :--- | :--- | :--- | :--- |
| **0** (hari ini) | Perencanaan | Topik, literatur, dataset, desain CNN, desain UI, setup Trello & GitHub | 3 kartu target di Trello |
| **1** | Data & model baseline | Download & EDA dataset, split, preprocessing, training S1, **spike deploy "Hello Flask + load model" di PythonAnywhere** | Notebook + model baseline |
| **2** | Model final | Augmentasi, S2–S3, tuning, evaluasi test set, export model | Model final + confusion matrix |
| **3** | Aplikasi web | Flask + UI sesuai Figma, integrasi model, riwayat, halaman About | Aplikasi jalan lokal |
| **4** | Deploy & uji | Deploy PythonAnywhere, black-box testing, uji citra baru, perbaikan bug | Aplikasi online + laporan uji |
| **5** | Publikasi | Jurnal, laporan, PPT, submit OJS, rapikan Trello | Semua artefak lengkap |

**Ritual Scrum (dicatat di Trello sebagai komentar/checklist):** Sprint Planning (awal sprint), Daily Stand-up (bisa via WA), Sprint Review (demo ke kelompok/dosen), Retrospective.

### 13.3 Contoh User Stories (Product Backlog)
| ID | User Story | Acceptance Criteria |
| :--- | :--- | :--- |
| US-01 | Sebagai petani/penjual kopi, saya ingin meng-upload foto biji kopi agar tahu mutunya | Upload JPG/PNG ≤ 5 MB berhasil, dan muncul preview |
| US-02 | Sebagai pengguna, saya ingin melihat kelas & tingkat keyakinan | Label + confidence + bar 4 kelas tampil ≤ 3 detik |
| US-03 | Sebagai pengguna, saya ingin tahu arti kelas tersebut | Deskripsi & rekomendasi tampil di halaman hasil |
| US-04 | Sebagai pengguna, saya ingin melihat riwayat analisis | Tabel riwayat tersimpan & tampil |
| US-05 | Sebagai dosen/penguji, saya ingin melihat performa model | Halaman About menampilkan confusion matrix & metrik |
| US-06 | Sebagai tim, kami ingin model kustom akurat | Test accuracy ≥ 85%, macro F1 ≥ 0,85 |

---

## 14. Rencana Publikasi Jurnal (OJS)

- **Target:** jurnal nasional ber-OJS terakreditasi SINTA 3–5 di bidang informatika (cek scope, template, biaya APC, dan waktu review).
- **Struktur artikel:** Abstrak (ID/EN) → Pendahuluan → Tinjauan Pustaka → Metode (dataset, preprocessing, arsitektur CNN, skenario) → Hasil & Pembahasan (tabel skenario, confusion matrix, kurva, analisis kesalahan, implementasi web) → Kesimpulan → Daftar Pustaka (min. 15, mayoritas ≤ 5 tahun, sitasi dataset USK-Coffee wajib).
- **Bukti:** screenshot status submission OJS dimasukkan ke Trello & laporan.

---

## 15. Deliverables / Artefak

| Artefak | Format |
| :--- | :--- |
| Aplikasi online | URL PythonAnywhere + repo GitHub |
| Notebook training & model | `.ipynb`, `.keras`/`.tflite` |
| Jurnal acuan (min. 3) | PDF |
| Jurnal yang dibuat + bukti submit | DOCX/PDF + screenshot OJS |
| Laporan tugas besar | DOCX/PDF |
| PPT presentasi | PPTX |
| Dokumentasi Trello | Screenshot per sprint / export board |
| Hasil pengujian | Confusion matrix, classification report, tabel black-box |

---

## 16. Risiko & Mitigasi

| Risiko | Dampak | Mitigasi |
| :--- | :--- | :--- |
| Dataset lokal (17 kelas) tidak sesuai topik | Tinggi | Pakai USK-Coffee (§4.1) |
| Peaberry ↔ Premium/Longberry sulit dibedakan | Sedang | Augmentasi, resolusi 128–160, analisis confusion matrix |
| Overfitting | Sedang | Dropout, BN, augmentasi, EarlyStopping |
| TensorFlow berat/gagal di PythonAnywhere free | Tinggi | Spike deploy di Sprint 1, fallback ke TFLite |
| Topik sama dengan kelompok lain | Sedang | Konfirmasi ke dosen sejak awal |
| Kontribusi anggota tidak merata | Sedang | Pembagian modul jelas + bukti commit GitHub |
| Model dianggap "model yang sudah ada" | Tinggi | Dokumentasikan bahwa arsitektur dirancang sendiri, tanpa pretrained weights |

---

## 17. Definition of Done (Kriteria Penerimaan Proyek)

- [ ] Model CNN kustom (tanpa pretrained) mencapai test accuracy ≥ 85% & macro F1 ≥ 0,85
- [ ] Confusion matrix, classification report, dan kurva training tersaji
- [ ] Aplikasi online di PythonAnywhere dan semua fitur **Must** berfungsi
- [ ] Black-box test TC-01 s.d. TC-10 terdokumentasi
- [ ] Tiap anggota punya commit kode di GitHub
- [ ] Trello memuat seluruh sprint (backlog → done)
- [ ] Jurnal di-submit ke OJS (ada bukti)
- [ ] Laporan, PPT, dan jurnal acuan terkumpul
