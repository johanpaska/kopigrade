# Sumber Dataset: USK-Coffee

- **Nama Dataset:** USK-Coffee Dataset (Multi-class Green Arabica Coffee Bean Dataset)
- **Institusi Asal:** Computer Vision Laboratory, Universitas Syiah Kuala (USK), Banda Aceh, Indonesia
- **Sitasi Utama:**
  Febriana, A., Muchtar, K., Dawood, R., & Lin, C.-Y. (2022). *USK-COFFEE Dataset: A Multi-class Green Arabica Coffee Bean Dataset for Deep Learning*. In 2022 IEEE International Conference on Cybernetics and Computational Intelligence (CyberneticsCom). IEEE.
- **Situs Resmi:** https://coffee.comvislab-usk.org/ (README: https://bit.ly/USK-Coffee-README)
- **URL Mirror Unduhan:** https://huggingface.co/datasets/duvdar/usk-coffee/resolve/main/USK-Coffee-20240720T135058Z-001.zip
- **Versi Arsip:** `USK-Coffee-20240720T135058Z-001.zip` (70.763.471 byte)
- **Lisensi:** Academic / Research Use (wajib menyertakan sitasi publikasi USK-Coffee)
- **Tanggal Unduh:** 2026-11-06
- **Catatan Ekstraksi:**
  Arsip asli memiliki pembagian `train` (1.200/kelas), `val` (400/kelas), dan `test` (400/kelas). Sesuai spesifikasi T1.1, seluruh citra digabungkan terlebih dahulu ke dalam `data/raw/usk-coffee/{defect,longberry,peaberry,premium}/` (masing-masing 2.000 citra, total 8.000 citra) dengan penamaan `<kelas>_<split_awal>_<nomor>.jpg` untuk diaudit pada T1.2 dan di-split ulang secara *stratified* (70/15/15) pada T1.3.
