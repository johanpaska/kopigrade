# KopiGrade — AI Arabica Coffee Bean Quality Grading

[![CI](https://github.com/johanpaska/kopigrade/actions/workflows/ci.yml/badge.svg)](https://github.com/johanpaska/kopigrade/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/Inference-YOLO11s%20%2F%20ONNX%20Runtime-005CED)
![TensorFlow Lite](https://img.shields.io/badge/CNN%20%2B%20XAI-Keras%20%2F%20TFLite-FF6F00?logo=tensorflow&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**KopiGrade** is a mobile-first AI web application for automated quality grading of green Arabica coffee beans (*green bean*) into **4 quality grades** — **Premium (Grade 1)**, **Longberry (Grade 2)**, **Peaberry (Grade 3)**, and **Defect (Grade 4)**.

Built on the **USK-Coffee Dataset**, KopiGrade combines a production **YOLO11s multi-bean object detection engine (ONNX Runtime)** with a **from-scratch custom CNN + analytical Grad-CAM XAI engine (TFLite)**, classical morphological & color analysis, sequential **Lot / Batch Grading**, Excel-compatible CSV exports, and print-ready **A4 inspection reports**.

---

## Application Preview

| Scan Screen (`/`) | Grading Result (`/hasil/<id>`) | Inspection History (`/riwayat`) | Interactive Model Guide (`/panduan`) |
| :---: | :---: | :---: | :---: |
| ![Scan Screen](reports/visual_qa/app-1-scan.png) | ![Result Screen](reports/visual_qa/app-2-hasil.png) | ![History Screen](reports/visual_qa/app-3-riwayat.png) | ![Guide Screen](reports/visual_qa/app-4-panduan.png) |

| Grad-CAM AI Focus & Morphology | Lot / Batch Grading Mode | Interactive Guide & Quick Samples | Printable A4 Report |
| :---: | :---: | :---: | :---: |
| ![AI Focus Heatmap](reports/visual_qa/v1_1/v1_1-hasil-fokus-mobile.png) | ![Lot Grading Result](reports/visual_qa/v1_1/v1_1-lot-hasil-warn-mobile.png) | ![Interactive Guide](reports/visual_qa/v1_1/v1_1-panduan-mobile.png) | ![Printable A4 Report](reports/visual_qa/v1_1/v1_1-laporan-lot-a4.png) |

---

## Key Features

1. **Live WebRTC Camera & Gallery Upload** — Capture photos directly from a smartphone rear camera with automatic center-square framing or upload `JPG`/`PNG`/`WEBP` images (up to 5 MB) with automatic EXIF orientation handling.
2. **Dual AI Inference Backends (`yolo_onnx` & `tflite`)**:
   - **YOLO11s Multi-Bean Detection (Default, v2.0):** Detects and classifies multiple coffee beans simultaneously in a single `640×640` frame via lightweight **ONNX Runtime** (`coffee_yolo.onnx`, 36.18 MB) without requiring PyTorch in production.
   - **Custom CNN + Analytical Grad-CAM (v1.x):** From-scratch Keras CNN (`kopigrade_cnn_S2`, 617.7K params, 2.36 MB TFLite) with pure-NumPy analytical Grad-CAM heatmaps (`b4_pool` `8×8×256`) to highlight visual regions influencing the classification.
3. **4-Class Arabica Quality Grading & Post-Harvest Recommendations** — Outputs primary grade, confidence score, sorted class probability breakdown, low-confidence warnings (`< 60%`), and actionable sorting/storage guidance.
4. **Classical Morphology & Color Analysis** — Pure-NumPy feature extraction (length-to-width eigenvalue ratio, circularity, bean area, mean RGB/HEX color, brightness, and dark-spot proportion) to complement deep learning predictions.
5. **Lot / Batch Grading Mode** — Sequentially inspect 2–20 bean images with live progress tracking, grade composition breakdown, indicative quality status (`Good` ≤ 5% defect, `Light Sorting` ≤ 15%, `High Defect` > 15%), and SNI 01-2907-2008 reference disclaimer.
6. **History Management, CSV Export & A4 Reports** — Persist inspections to SQLite with class/lot filters and 24-hour auto-purge for unsaved scans (`flask purge-unsaved`), export Excel-ready CSVs (UTF-8 BOM, `;` delimiter, formula-injection safe), and print clean A4 inspection reports.
7. **Interactive Model Guide & 1-Click Test Samples** — Inspect confusion matrices, experiment comparisons (`S1`–`S3`), training curves, and test 8 deterministic held-out samples directly in the browser with ground-truth comparison banners.

---

## Model Architectures & Evaluation

### 1. Production Model (v2.0) — YOLO11s Multi-Bean Detector (`coffee_yolo.onnx`)

Trained on 4,800 synthetic multi-bean + studio detection scenes (`640×640`, 3,600 train / 600 val / 600 test) derived from USK-Coffee, exported to ONNX Runtime (`9,429,340` parameters, `36.18 MB`).

- **Multi-Bean Detection Test Set (`n = 600`):** Precision **93.41%** · Recall **91.82%** · **mAP@50: 97.08%** · **mAP@50–95: 96.14%**
- **Single-Bean Held-Out Test Set (`n = 1,200`):** Accuracy **91.42%** · Macro F1-Score **0.9147**

| Quality Grade | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Premium (Grade 1)** | 0.8498 | 0.8867 | **0.8679** | 300 |
| **Longberry (Grade 2)** | 0.9559 | 0.9400 | **0.9479** | 300 |
| **Peaberry (Grade 3)** | 0.9676 | 0.8967 | **0.9308** | 300 |
| **Defect (Grade 4)** | 0.8917 | 0.9333 | **0.9121** | 300 |
| **Macro Average** | **0.9163** | **0.9142** | **0.9147** | **1,200** |

| Confusion Matrix (YOLO11s) | Multi-Bean Dataset Preview |
| :---: | :---: |
| ![Confusion Matrix](reports/confusion_matrix.png) | ![YOLO Dataset Preview](reports/yolo_dataset_preview.png) |

---

### 2. Custom CNN Engine (v1.x) — `kopigrade_cnn_S2` (`coffee_cnn_xai.tflite`)

Built completely from scratch in Keras (`src/model.py`, `he_normal` initialization, zero pretrained weights) for lightweight single-bean inference (`2.36 MB` TFLite) and analytical Grad-CAM XAI.

```mermaid
flowchart LR
    IN["RGB Input<br/>128×128×3 [0,1]"] --> B1["Block 1<br/>2×(Conv32 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout 0.25"]
    B1 --> B2["Block 2<br/>2×(Conv64 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout 0.25"]
    B2 --> B3["Block 3<br/>2×(Conv128 3×3 + BN + ReLU)<br/>MaxPool 2×2 + Dropout 0.30"]
    B3 --> B4["Block 4<br/>1×(Conv256 3×3 + BN + ReLU)<br/>MaxPool 2×2"]
    B4 --> GAP["GlobalAveragePooling2D<br/>(256 features)"]
    GAP --> FC["Dense 128 ReLU<br/>+ Dropout 0.50"]
    FC --> OUT["Dense 4 Softmax<br/>(Premium, Longberry, Peaberry, Defect)"]
```

| Experiment | Architecture | Parameters | Best Val Acc | Test Acc (`n = 1,200`) | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **S1** | Baseline 3-block Conv + Flatten | 4,288,196 | 84.92% | — | — |
| **S2 (Selected)** | **4-block Conv + BN + Dropout + GAP** | **617,700** | **95.08%** | **95.83%** | **0.9581** |
| **S3** | 4-block Conv + BN + Dropout + GAP + Aug | 617,700 | 86.75% | — | — |

Keras vs. TFLite export parity: **100.00%** argmax agreement across all 1,200 test images (max probability delta `4.05 × 10⁻⁶`).

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **AI & Computer Vision** | Ultralytics YOLO11s, ONNX Runtime, TensorFlow / Keras 3, TFLite (`ai-edge-litert`), NumPy, scikit-learn |
| **Backend & Database** | Python 3.12, Flask 3.1, SQLite3 (idempotent migrations), Pillow |
| **Frontend** | Semantic HTML5 (Jinja2), Vanilla CSS (`tokens.css`, `print.css`), Vanilla JS (WebRTC Camera, Fetch API, Lot Queue) |
| **Testing & QA** | `pytest`, `pytest-cov`, Black-Box Testing (42 test cases), Playwright Visual QA |
| **Deployment** | WSGI (`wsgi.py`), PythonAnywhere-ready (`requirements-pythonanywhere.txt`) |

---

## Quick Start (Local Development)

### 1. Clone & Setup Virtual Environment

```bash
git clone https://github.com/johanpaska/kopigrade.git
cd kopigrade

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies & Initialize Database

```bash
pip install -r requirements-dev.txt
flask --app wsgi init-db
```

### 3. Run the Application

```bash
flask --app wsgi run
```

Open `http://127.0.0.1:5000` in your browser. Pre-exported production models (`model/coffee_yolo.onnx` and `model/coffee_cnn_xai.tflite`) are included so the web app works immediately out of the box.

> **Switching Inference Backend:** By default, KopiGrade uses `MODEL_BACKEND=yolo_onnx`. Set `MODEL_BACKEND=tflite` in your environment or `.env` file to run the lightweight Custom CNN + Grad-CAM backend.

### 4. Run Automated Tests

```bash
pytest --cov=app --cov=src -v
```

---

## Reproducing Model Training

```bash
pip install -r requirements-train.txt

# 1. Prepare USK-Coffee dataset (128x128 PNG, stratified 70/15/15 split)
python -m src.prepare_data all

# 2. Train Custom CNN scenarios (S1, S2, S3) & export TFLite + XAI
python -m src.train --variant S1 --epochs 30 --batch 32 --lr 0.0003
python -m src.train --variant S2 --epochs 50 --batch 32 --lr 0.001
python -m src.train --variant S3 --epochs 50 --batch 32 --lr 0.001 --augment
python -m src.evaluate --variant S2
python -m src.export --variant S2 --verify
python -m src.export_xai --verify

# 3. Prepare multi-bean detection dataset, train YOLO11s & export ONNX
python -m src.prepare_yolo_data
python -m src.train_yolo
python -m src.export_yolo
```

---

## Project Structure

```text
kopigrade/
├── app/                   # Flask app factory, routes, REST API, YOLO/TFLite predictors, XAI, morphology, lot, CSV export, templates & static
├── demo_samples/          # Sample test images for quick verification
├── design/                # Figma design references & SVG assets
├── docs/                  # Project documentation (PRD, testing, deployment, contribution)
├── experiments/           # Training metrics logs (S1, S2, S3, YOLO11s)
├── model/                 # Production models (coffee_yolo.onnx, coffee_cnn_xai.tflite, head_weights.npz, model_card.json, labels.json)
├── notebooks/             # Training documentation notebook (training_cnn.ipynb)
├── reports/               # EDA plots, training curves, confusion matrices, parity reports & visual QA screenshots
├── src/                   # ML pipelines (data preparation, CNN & YOLO11s training, evaluation, ONNX/TFLite export)
├── tests/                 # Automated unit & integration tests (pytest)
├── wsgi.py                # WSGI entrypoint
└── requirements*.txt      # Production, training, dev, and PythonAnywhere requirements
```

---

## Team & Contributors

| Member | Role |
| :--- | :--- |
| **Johan Paska Situngkir** | Product Owner & ML Engineer — USK-Coffee pipeline, Custom CNN (`S1`–`S3`), YOLO11s training & evaluation, ONNX/TFLite/XAI export |
| **Rafiq Kusuma Hidayat** | Scrum Master & Backend Engineer — Flask architecture, SQLite schema, REST API, ONNX Runtime integration, Lot Mode, CSV export & deployment |
| **Raden Aryo Dwiputra Permana** | UI/UX Designer, Frontend Engineer & QA — Figma design, mobile-first UI, WebRTC camera, A4 print layout, pytest & Visual QA |

---

## Dataset & References

- **Dataset:** **USK-Coffee Dataset** (*Multi-Class Green Arabica Coffee Bean Dataset* — 8,000 images across *Premium, Longberry, Peaberry, Defect*), ComVis Lab, Universitas Syiah Kuala.
- Febriana, A., Muchtar, K., Dawood, R., & Lin, C.-Y. (2022). *USK-CoffeeDataset: A Multi-Class Green Arabica Coffee Bean Dataset for Deep Learning*. IEEE CyberneticsCom.
- Huang, N.-F., Chou, D.-L., Lee, C.-A., & Wu, F.-P. (2020). *Smart agriculture: real-time classification of green coffee beans by using a convolutional neural network*. IET Smart Cities.

---

## License

This project is open source and available under the [MIT License](LICENSE).
