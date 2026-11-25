"""Export model YOLO11s ke ONNX produksi dan evaluasi lengkap pada test set & real-world Dataset/."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
from typing import Any

import matplotlib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.yolo_detector import YoloOnnxDetector
from src.config import (
    CLASSES,
    CLASS_DISPLAY,
    DATA_DIR,
    EXPERIMENTS_DIR,
    MODEL_DIR,
    RAW_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
    SPLITS_DIR,
)

YOLO_DATA_YAML: Path = DATA_DIR / "yolo_detect" / "data.yaml"
DEFAULT_BEST_PT: Path = EXPERIMENTS_DIR / "yolo11s" / "weights" / "best.pt"
PROD_PT_PATH: Path = MODEL_DIR / "coffee_yolo.pt"
PROD_ONNX_PATH: Path = MODEL_DIR / "coffee_yolo.onnx"


def _load_test_single_entries() -> list[tuple[Path, int]]:
    split_csv = SPLITS_DIR / "split.csv"
    cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
    entries: list[tuple[Path, int]] = []
    with split_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != "test":
                continue
            label = row["label"]
            stem = Path(row["filepath"]).stem
            raw_path = RAW_DIR / label / f"{stem}.jpg"
            path = raw_path if raw_path.is_file() else (ROOT_DIR / row["filepath"])
            entries.append((path, cls_to_idx[label]))
    return entries


def _plot_confusion_matrices(cm: np.ndarray, out_dir: Path, static_reports_dir: Path) -> None:
    labels = [CLASS_DISPLAY[c] for c in CLASSES]
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    for is_norm, fname, title in (
        (False, "confusion_matrix.png", "Confusion Matrix YOLO11s ONNX pada Test Set (n=1200)"),
        (True, "confusion_matrix_normalized.png", "Confusion Matrix Persentase YOLO11s ONNX (n=1200)"),
    ):
        fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=150)
        data = cm_norm * 100.0 if is_norm else cm
        im = ax.imshow(data, cmap="Greens", aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Kelas Prediksi", fontsize=10, fontweight="bold")
        ax.set_ylabel("Kelas Aktual (Ground Truth)", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

        thresh = float(data.max()) * 0.55
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = data[i, j]
                txt = f"{cm_norm[i, j] * 100.0:.1f}%\n({cm[i, j]})" if is_norm else f"{cm[i, j]}\n({cm_norm[i, j] * 100.0:.1f}%)"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="white" if val > thresh else "#1b1f1c",
                )
        fig.tight_layout()
        out_path = out_dir / fname
        fig.savefig(out_path, bbox_inches="tight")
        static_reports_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, static_reports_dir / fname)
        plt.close(fig)


def export_and_evaluate(best_pt: Path = DEFAULT_BEST_PT) -> dict[str, Any]:
    """Ekspor best.pt ke ONNX dan jalankan evaluasi multi-biji, 1.200 uji tunggal, & 50 uji eksternal."""
    if not best_pt.is_file():
        raise FileNotFoundError(f"Bobot YOLO11s tidak ditemukan: {best_pt}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, PROD_PT_PATH)

    print(f"[INFO] Mengekspor {best_pt} ke ONNX (imgsz=640, opset=17, simplify=True)...")
    yolo_model = YOLO(str(PROD_PT_PATH))
    exported_path = Path(yolo_model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False))
    if exported_path.resolve() != PROD_ONNX_PATH.resolve():
        shutil.copy2(exported_path, PROD_ONNX_PATH)
    onnx_mb = PROD_ONNX_PATH.stat().st_size / (1024 * 1024)
    print(f"[OK] ONNX produksi siap: {PROD_ONNX_PATH} ({onnx_mb:.2f} MB)")

    # 1. Evaluasi deteksi multi-biji pada held-out test set YOLO (600 citra)
    print("[INFO] Mengevaluasi deteksi multi-biji pada test split YOLO (600 citra)...")
    val_res = yolo_model.val(data=str(YOLO_DATA_YAML), split="test", imgsz=640, verbose=False)
    det_metrics = {
        "precision": round(float(val_res.results_dict.get("metrics/precision(B)", 0.0)), 4),
        "recall": round(float(val_res.results_dict.get("metrics/recall(B)", 0.0)), 4),
        "mAP50": round(float(val_res.results_dict.get("metrics/mAP50(B)", 0.0)), 4),
        "mAP50_95": round(float(val_res.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
    }
    print(
        f"[OK] Multi-Bean Test (n=600): mAP@50={det_metrics['mAP50']:.4f}, "
        f"mAP@50-95={det_metrics['mAP50_95']:.4f}, P={det_metrics['precision']:.4f}, R={det_metrics['recall']:.4f}"
    )

    # 2. Evaluasi ONNX produksi (YoloOnnxDetector) pada 1.200 citra tunggal USK-Coffee test set
    print("[INFO] Mengevaluasi YoloOnnxDetector pada 1.200 citra uji tunggal USK-Coffee...")
    detector = YoloOnnxDetector(PROD_ONNX_PATH)
    test_entries = _load_test_single_entries()
    cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y_true: list[int] = []
    y_pred: list[int] = []
    n_undetected = 0

    for img_path, true_idx in test_entries:
        with Image.open(img_path) as im:
            dets = detector.detect(im.convert("RGB"), conf_threshold=0.15)
        y_true.append(true_idx)
        if not dets:
            n_undetected += 1
            # Jika tidak terdeteksi, fallback ke threshold sangat rendah atau hitung salah (kelas lain)
            y_pred.append((true_idx + 1) % len(CLASSES))
        else:
            y_pred.append(cls_to_idx[dets[0]["label_key"]])

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cls_rep = classification_report(
        y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0
    )

    static_reports_dir = ROOT_DIR / "app" / "static" / "reports"
    _plot_confusion_matrices(cm, REPORTS_DIR, static_reports_dir)
    print(f"[OK] Single-Bean Test ONNX (n={len(y_true)}): Accuracy={acc*100:.2f}%, Macro F1={macro_f1:.4f}, Undetected={n_undetected}")

    # 3. Evaluasi 50 citra eksternal lintas-domain dari Dataset/ (semua cacat/defect)
    ext_dir = ROOT_DIR / "Dataset"
    ext_summary: dict[str, Any] = {"tested": 0, "defect_correct": 0, "defect_rate": 0.0}
    if ext_dir.is_dir():
        ext_imgs = sorted([p for p in ext_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")])
        rng = random.Random(SEED)
        sample_ext = rng.sample(ext_imgs, min(50, len(ext_imgs)))
        ext_correct = 0
        for p in sample_ext:
            try:
                with Image.open(p) as im:
                    dets = detector.detect(im.convert("RGB"), conf_threshold=0.20)
                if dets and dets[0]["label_key"] == "defect":
                    ext_correct += 1
            except Exception:
                continue
        ext_summary = {
            "tested": len(sample_ext),
            "defect_correct": ext_correct,
            "defect_rate": round(ext_correct / max(1, len(sample_ext)), 4),
        }
        print(f"[OK] External Defect Test (Dataset/, n={len(sample_ext)}): Defect={ext_correct}/{len(sample_ext)} ({ext_summary['defect_rate']*100:.1f}%)")

    # 4. Perbarui model/model_card.json & reports/yolo_test_metrics.json
    per_class_card: dict[str, Any] = {}
    for c in CLASSES:
        r = cls_rep[c]
        per_class_card[c] = {
            "precision": round(float(r["precision"]), 4),
            "recall": round(float(r["recall"]), 4),
            "f1": round(float(r["f1-score"]), 4),
            "support": int(r["support"]),
        }

    total_params = sum(p.numel() for p in yolo_model.model.parameters())
    now_iso = datetime.now(timezone.utc).isoformat()
    model_card = {
        "name": "KopiGrade Arabica Bean Quality Detector (YOLO11s)",
        "architecture_name": "yolo11s_kopigrade",
        "model_type": "object_detection",
        "framework": "Ultralytics YOLO11s -> ONNX Runtime",
        "version": "2.0.0-yolo11s",
        "trained_at": now_iso,
        "pretrained": True,
        "input_size": [640, 640, 3],
        "classes": CLASSES,
        "total_params": int(total_params),
        "onnx_size_mb": round(onnx_mb, 2),
        "dataset": {
            "name": "USK-Coffee Dataset (Multi-Bean Synthetic + Studio Detection, 640×640)",
            "splits": {"train": 3600, "val": 600, "test": 600, "total": 4800, "source_single_test": 1200},
        },
        "test_metrics": {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "per_class": per_class_card,
            "detection_multi_bean": det_metrics,
            "external_defect_50": ext_summary,
        },
    }
    (MODEL_DIR / "model_card.json").write_text(
        json.dumps(model_card, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (REPORTS_DIR / "yolo_test_metrics.json").write_text(
        json.dumps(model_card, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] model/model_card.json dan reports/yolo_test_metrics.json diperbarui.")
    return model_card


def main() -> None:
    parser = argparse.ArgumentParser(description="Export & evaluasi YOLO11s KopiGrade")
    parser.add_argument("--weights", type=Path, default=DEFAULT_BEST_PT)
    args = parser.parse_args()
    export_and_evaluate(args.weights)


if __name__ == "__main__":
    main()
