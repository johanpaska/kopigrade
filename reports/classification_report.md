# Laporan Evaluasi Test Set — Model CNN Kustom (S2)

- **Status Target PRD:** **PASS**
- **Test Accuracy:** **95.83%** (Target ≥ 85,0%)
- **Macro Precision:** **0.9587**
- **Macro Recall:** **0.9583**
- **Macro F1-Score:** **0.9581** (Target ≥ 0,85)
- **Jumlah Sampel Test:** 1200 citra

## Metrik per Kelas

| Kelas | Mutu | Precision | Recall | F1-Score | Support | Status (F1 ≥ 0,80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Premium** | Mutu 1 | 0.9500 | 0.9500 | **0.9500** | 300 | PASS |
| **Longberry** | Mutu 2 | 0.9582 | 0.9933 | **0.9755** | 300 | PASS |
| **Peaberry** | Mutu 3 | 0.9482 | 0.9767 | **0.9622** | 300 | PASS |
| **Defect** | Mutu 4 | 0.9786 | 0.9133 | **0.9448** | 300 | PASS |
| **Macro Avg** | - | 0.9587 | 0.9583 | **0.9581** | 1200 | PASS |

## Perbandingan Skenario Eksperimen (S1 vs S2 vs S3)

| Skenario | Parameter | Augmentasi | Val Accuracy | Test Accuracy | Test Macro F1 | Keterangan |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **S1** | 4,288,196 | False | 84.92% | 86.25% | 0.8624 | Pembanding |
| **S2** | 617,700 | False | 95.08% | 95.83% | 0.9581 | **Model Terpilih** |
| **S3** | 617,700 | True | 86.75% | 87.92% | 0.8797 | Pembanding |
